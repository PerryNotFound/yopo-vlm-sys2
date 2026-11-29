#!/usr/bin/env python3
"""sra_builder.py — 地面圆盘 → 世界系 SRA（Semantic Risk Anchor），含有效期管理

对应 CSRA-handoff-v3 §1.1「空间锚定层」后半段与 §1.5：

    t_expire = t_now + Δ_phys + Δ_vlm_95
    Δ_phys   = ‖center_world − robot_pos‖ / max(v_robot, v_min)   (v_min = 0.5 m/s)
    Δ_vlm_95 = 实测 VLM 延迟 95 分位（默认 2.0 s，W2 实测后改；
               注意本地 AGX Orin 与 4G 网络数值差异极大，不要混用）

语义（F6）：有效期保证「机器人到达该危险区之前 SRA 不失效」；
驶过之后 SRA 虽仍存活，但由 risk_intersector 的前方段截断自然消解，
不在此处处理。

纯 Python，无 ROS 依赖；时间一律用调用方传入的 float 秒（便于离线测试）。
"""

from dataclasses import dataclass, field

DELTA_VLM_95_DEFAULT = 2.0   # s，W2 实测 95 分位后改
V_MIN = 0.5                  # m/s，Δ_phys 的速度下限（停车时也不给无限有效期）


@dataclass
class SRA:
    """世界系语义风险锚点。"""
    center_x: float      # world x (m)
    center_y: float      # world y (m)
    radius: float        # 圆盘半径 (m)，已含过覆盖膨胀
    r: float             # 原始风险分 [0,1]
    t_expire: float      # 失效时刻（s）
    t_created: float     # 创建时刻（s）


class SRABuilder:
    """维护活跃 SRA 列表，过期自动剔除。"""

    def __init__(self, delta_vlm_95=DELTA_VLM_95_DEFAULT, v_min=V_MIN):
        self.delta_vlm_95 = delta_vlm_95
        self.v_min = v_min
        self._sras: list[SRA] = []

    def add_disks(self, disks, robot_pos, v_robot, t_now):
        """把 mask_to_disk 输出的 world 系圆盘批量转为 SRA 并入库。

        参数：
            disks: [{center_x, center_y, radius, r, ...}]（world 系）；
            robot_pos: (x, y) world 系机器人位置；
            v_robot: 当前车速 (m/s)，下限取 v_min；
            t_now: 当前时刻 (s)。
        返回新建的 SRA 列表。
        """
        rx, ry = robot_pos
        v = max(v_robot, self.v_min)
        created = []
        for d in disks:
            cx, cy = d["center_x"], d["center_y"]
            dist = ((cx - rx) ** 2 + (cy - ry) ** 2) ** 0.5
            t_expire = t_now + dist / v + self.delta_vlm_95
            sra = SRA(center_x=cx, center_y=cy, radius=d["radius"],
                      r=float(d["r"]), t_expire=t_expire, t_created=t_now)
            self._sras.append(sra)
            created.append(sra)
        return created

    def active(self, t_now):
        """剔除过期 SRA 后返回活跃列表。"""
        self._sras = [s for s in self._sras if s.t_expire > t_now]
        return list(self._sras)

    def clear(self):
        self._sras.clear()

    def __len__(self):
        return len(self._sras)
