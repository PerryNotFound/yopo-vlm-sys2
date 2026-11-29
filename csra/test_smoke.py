#!/usr/bin/env python3
"""test_smoke.py — CSRA W1 骨架离线冒烟测试（不依赖 ROS，直接 python3 运行）

验证三件事：
1. mask_to_disk 投影几何：平地假设下 8×8 网格底边中央格投影出的圆盘
   应落在机器人正前方合理距离内（相机高 0.34 m、俯仰 0，底边中央格
   理论落点约 0.6–0.9 m 前方）；
2. risk_intersector 前方段截断：机器人后方的 SRA 不影响 R，
   前方 SRA 按「r × min(1, 通过时长/0.3s)」聚合；
3. sra_builder 有效期：Δ_phys + Δ_vlm_95 到期后自动剔除，v_min 下限生效。

用法：python3 csra/test_smoke.py   （或 python3 test_smoke.py）
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mask_to_disk as m2d
import sra_builder as sb
import risk_intersector as ri


def test_projection_geometry():
    """底边中央格（row=7, col=3/4）平地投影应落在正前方 ~0.7 m 处。"""
    grid = [[None] * 8 for _ in range(8)]
    grid[7][3] = 0.9   # 底边、中线左侧格
    grid[7][4] = 0.9   # 底边、中线右侧格
    disks = m2d.grid_to_disks(grid)  # body 系，平地
    assert len(disks) == 2, f"expected 2 disks, got {len(disks)}"
    left, right = disks[0], disks[1]
    # 理论值（解析手算）：圆盘中心 x≈0.72, |y|≈0.08, radius≈0.12
    for d, sign in ((left, +1), (right, -1)):
        assert 0.5 < d["center_x"] < 1.0, \
            f"center_x out of expected forward range: {d}"
        assert sign * d["center_y"] > 0.0, f"lateral side wrong: {d}"
        assert abs(d["center_y"]) < 0.2, f"lateral offset too large: {d}"
        assert 0.05 < d["radius"] < 0.25, f"radius implausible: {d}"
        assert abs(d["r"] - 0.9) < 1e-9
    # 两格关于中线对称
    assert abs(left["center_y"] + right["center_y"]) < 1e-6
    # null 与 r=0 的格不产生圆盘
    grid2 = [[None] * 8 for _ in range(8)]
    grid2[3][3] = None
    grid2[5][5] = 0.0
    assert m2d.grid_to_disks(grid2) == []
    # robot_pose 变换：yaw=90° 时正前方格应落到 world +y
    disks_w = m2d.grid_to_disks(grid, robot_pose=(1.0, 2.0, 1.5707963267948966))
    assert abs(disks_w[0]["center_x"] - 1.0 + left["center_y"]) < 1e-6
    assert abs(disks_w[0]["center_y"] - 2.0 - left["center_x"]) < 1e-6
    print("[PASS] mask_to_disk 投影几何：底边中央格落在正前方合理距离")


def test_forward_segment_truncation():
    """机器人后方的 SRA 不影响 R；前方 SRA 按时间加权最大值聚合。"""
    traj = [(-5.0, 0.0), (5.0, 0.0)]   # base 系，从身后 5 m 到前方 5 m
    pose = (0.0, 0.0, 0.0)

    # 后方 SRA（即使轨迹几何上穿过它）→ R = 0
    sra_behind = {"center_x": -3.0, "center_y": 0.0, "radius": 1.0,
                  "r": 1.0, "t_expire": 100.0}
    R = ri.trajectory_risk(traj, [sra_behind], robot_pose=pose, v=1.0, t_now=0.0)
    assert R == 0.0, f"rear SRA must not contribute, got R={R}"

    # 前方 SRA，v=10 m/s：接触弦长 1.0 m → Δt=0.1 s → w=1/3 → R=0.9/3
    sra_ahead = {"center_x": 3.0, "center_y": 0.0, "radius": 0.5,
                 "r": 0.9, "t_expire": 100.0}
    R = ri.trajectory_risk(traj, [sra_ahead], robot_pose=pose, v=10.0, t_now=0.0)
    assert abs(R - 0.3) < 1e-6, f"time-weighted R expected 0.3, got {R}"

    # 同一 SRA，v=1 m/s：Δt=1.0 s ≥ 0.3 s → w=1 → R=r=0.9
    R = ri.trajectory_risk(traj, [sra_ahead], robot_pose=pose, v=1.0, t_now=0.0)
    assert abs(R - 0.9) < 1e-6, f"full-weight R expected 0.9, got {R}"

    # 已过期的 SRA（t_now 双保险过滤）→ R = 0
    R = ri.trajectory_risk(traj, [sra_ahead], robot_pose=pose, v=1.0,
                           t_now=200.0)
    assert R == 0.0, f"expired SRA must not contribute, got R={R}"

    # 擦边不接触（中心距 > radius）→ R = 0
    sra_off = {"center_x": 3.0, "center_y": 2.0, "radius": 0.5,
               "r": 1.0, "t_expire": 100.0}
    R = ri.trajectory_risk(traj, [sra_off], robot_pose=pose, v=1.0, t_now=0.0)
    assert R == 0.0, f"non-contact SRA must give R=0, got {R}"
    print("[PASS] risk_intersector 前方段截断 + 时间加权聚合")


def test_sra_expiry():
    """t_expire = t_now + Δ_phys + Δ_vlm_95；过期剔除；v_min 下限。"""
    b = sb.SRABuilder(delta_vlm_95=2.0)
    disks = [{"center_x": 4.0, "center_y": 0.0, "radius": 1.0, "r": 0.8}]
    # v=1.0：Δ_phys = 4/1 = 4 s → t_expire = 0 + 4 + 2 = 6
    b.add_disks(disks, robot_pos=(0.0, 0.0), v_robot=1.0, t_now=0.0)
    assert len(b.active(0.0)) == 1
    assert abs(b.active(0.0)[0].t_expire - 6.0) < 1e-9
    assert len(b.active(5.9)) == 1
    assert len(b.active(6.0)) == 0, "SRA must be pruned at t_expire"

    # v=0（停车）：v_min=0.5 生效 → Δ_phys = 4/0.5 = 8 → t_expire = 10
    b.add_disks(disks, robot_pos=(0.0, 0.0), v_robot=0.0, t_now=0.0)
    assert abs(b.active(0.0)[0].t_expire - 10.0) < 1e-9
    print("[PASS] sra_builder 有效期与过期剔除")


def main():
    test_projection_geometry()
    test_forward_segment_truncation()
    test_sra_expiry()
    print("ALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
