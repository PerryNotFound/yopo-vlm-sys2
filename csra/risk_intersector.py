#!/usr/bin/env python3
"""risk_intersector.py — 候选轨迹「前方剩余段」与活跃 SRA 的求交，输出 R(τ)

对应 CSRA-handoff-v3 §1.1「决策层」与 §1.5 前方段生效原则（F6/F7，写死）：

    R(τ_i) = max{ r(S) : S 与 τ_i 的前方剩余段相交 且未过期 }

- **前方段截断**：以轨迹折线上离机器人最近的点为弧长零点 s=0，
  只对 s > 0 的剩余段求交；已通过段不参与（机器人身后的 SRA 不影响 R）。
  这同时解决「驶过后过度否决」(F6) 与「撤退走廊与 SRA 冲突」(F7)。
- **R 聚合公式**（W1 暂定，与 §1.4.1 的 0.3 s 接触判据同构）：
  对每个接触小区间，通过时长 Δt = 接触弦长 / v（匀速假设），
  权重 w = min(1, Δt / T_REF)，T_REF = 0.3 s，
      R(τ) = max_i ( r_i · w_i )
  即「接触段内 r 的时间加权最大值」：接触短于 0.3 s 的按通过时长比例
  折算，与标签定义 y(τ) 中「连续重叠 ≥ 0.3 s 才算碰撞」保持一致；
  无接触 → R = 0。

纯 Python，无 ROS 依赖。SRA 以鸭子类型接收（dataclass 属性或 dict 键均可：
center_x, center_y, radius, r, t_expire），不与 sra_builder 产生 import 耦合。
"""

import math

T_REF = 0.3   # s，与 handoff §1.4.1 标签定义中的连续重叠时长判据一致


def _field(sra, name):
    if isinstance(sra, dict):
        return sra[name]
    return getattr(sra, name)


def _closest_s_on_polyline(pts, px, py):
    """机器人 (px,py) 到折线的最近点弧长 s0 与最近距离。"""
    best_s, best_d = 0.0, float("inf")
    s_acc = 0.0
    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        seg_len = math.hypot(bx - ax, by - ay)
        if seg_len < 1e-12:
            continue
        t = ((px - ax) * (bx - ax) + (py - ay) * (by - ay)) / (seg_len * seg_len)
        t = max(0.0, min(1.0, t))
        qx, qy = ax + t * (bx - ax), ay + t * (by - ay)
        d = math.hypot(px - qx, py - qy)
        if d < best_d:
            best_d = d
            best_s = s_acc + t * seg_len
        s_acc += seg_len
    return best_s, best_d


def _segment_disk_contact(ax, ay, bx, by, cx, cy, radius):
    """线段 (a→b) 与圆盘的接触弦长（线段落在圆内的部分长度）。无接触返回 0。"""
    dx, dy = bx - ax, by - ay
    seg_len = math.hypot(dx, dy)
    if seg_len < 1e-12:
        return 0.0
    # 参数方程 p = a + t(b−a), t∈[0,1]，解 |p − c|² = radius²
    fx, fy = ax - cx, ay - cy
    A = dx * dx + dy * dy
    B = 2.0 * (fx * dx + fy * dy)
    C = fx * fx + fy * fy - radius * radius
    disc = B * B - 4.0 * A * C
    if disc <= 0.0:
        # 相切或相离；但线段完全在圆内时 disc<0 不可能（除非半径退化），
        # 两端都在圆内的情形由下面的 clamp 覆盖不到，单独判：
        if C < 0.0 and (bx - cx) ** 2 + (by - cy) ** 2 < radius * radius:
            return seg_len
        return 0.0
    sq = math.sqrt(disc)
    t0 = max(0.0, (-B - sq) / (2.0 * A))
    t1 = min(1.0, (-B + sq) / (2.0 * A))
    if t1 <= t0:
        # 整段在圆内（无穿出点）的退化情形
        if C < 0.0:
            return seg_len
        return 0.0
    return (t1 - t0) * seg_len


def trajectory_risk(traj_base, sras, robot_pose=(0.0, 0.0, 0.0), v=1.0,
                    t_now=None, t_ref=T_REF):
    """候选轨迹风险 R(τ)。

    参数：
        traj_base: [(x, y), ...] base_link 系 2D 采样点列（x 前 y 左）；
        sras: 活跃 SRA 列表（world 系，鸭子类型）；
        robot_pose: (x, y, yaw) world 系，用于把轨迹变换到 world
            并以机器人位置锚定前方段零点；
        v: 匀速速度剖面假设 (m/s)，用于把接触弦长换算成通过时长；
        t_now: 若非 None，跳过 t_expire <= t_now 的 SRA（双保险，
            正常流程里上游 SRABuilder.active 已剔除）；
        t_ref: 时间加权参考时长（默认 0.3 s，对应 §1.4.1 判据）。

    返回：R ∈ [0, 1]，无接触为 0。
    """
    if len(traj_base) < 2:
        return 0.0
    rx, ry, yaw = robot_pose
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    traj_world = [
        (rx + cos_y * x - sin_y * y, ry + sin_y * x + cos_y * y)
        for x, y in traj_base
    ]

    # 前方段截断：s=0 锚在折线上离机器人最近的点
    s0, _ = _closest_s_on_polyline(traj_world, rx, ry)

    R = 0.0
    s_acc = 0.0
    for i in range(len(traj_world) - 1):
        ax, ay = traj_world[i]
        bx, by = traj_world[i + 1]
        seg_len = math.hypot(bx - ax, by - ay)
        seg_end_s = s_acc + seg_len
        if seg_end_s <= s0 or seg_len < 1e-12:
            s_acc = seg_end_s
            continue
        # 若 s0 落在本段内部，截掉已通过的开头
        if s_acc < s0:
            frac = (s0 - s_acc) / seg_len
            ax, ay = ax + frac * (bx - ax), ay + frac * (by - ay)
        for sra in sras:
            if t_now is not None and _field(sra, "t_expire") <= t_now:
                continue
            chord = _segment_disk_contact(
                ax, ay, bx, by,
                _field(sra, "center_x"), _field(sra, "center_y"),
                _field(sra, "radius"),
            )
            if chord <= 0.0:
                continue
            dt = chord / max(v, 1e-6)          # 通过时长（匀速假设）
            w = min(1.0, dt / t_ref)           # 与 0.3 s 判据同构的时间权重
            R = max(R, _field(sra, "r") * w)
        s_acc = seg_end_s
    return R
