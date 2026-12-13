#!/usr/bin/env python3
"""test_w1_world.py — W1Capture 真实采集格式（世界系管线）离线测试

覆盖：地形高度场（双线性/文件往返/起伏地形求交）、四元数旋转、
非零俯仰/带 yaw 旋转的相机射线、GT 白像素世界投影、世界系圆盘与
horizon_cells 诊断、sample_role（positive/confuser/empty）记账、
合成 run 目录端到端 + 格式自动检测。

用法：
    /home/admin0/YOPO-Rally-Whole/YOPO-Rally/.venv/bin/python csra/test_w1_world.py
"""

import json
import math
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

import w1_gate as g
import w1_world as ww


def quat_identity():
    return (0.0, 0.0, 0.0, 1.0)


def quat_pitch_down(deg):
    """绕 Unity +x 俯仰（正值低头）。"""
    s = math.sin(math.radians(deg) / 2)
    return (s, 0.0, 0.0, math.cos(math.radians(deg) / 2))


def quat_yaw(deg):
    """绕 Unity +y 偏航（Unity yaw：+z 朝 +x 转）。"""
    s = math.sin(math.radians(deg) / 2)
    return (0.0, s, 0.0, math.cos(math.radians(deg) / 2))


INTR = None  # 每用例由 meta_like_intr 生成


def meta_like_intr(vfov=70.0, w=640, h=480):
    """与 metadata 等价的内参（vfov/hfov → fx, fy, cx, cy）。"""
    hfov = math.degrees(2 * math.atan(math.tan(math.radians(vfov) / 2)
                                      * w / h))
    fx = (w / 2) / math.tan(math.radians(hfov) / 2)
    fy = (h / 2) / math.tan(math.radians(vfov) / 2)
    return fx, fy, w / 2.0, h / 2.0


def test_terrain_heightfield():
    """双线性采样、文件往返、界外钳制。"""
    tmp = tempfile.mkdtemp(prefix="w1terrain_")
    try:
        res = 5
        heights = np.arange(res * res, dtype="<f4").reshape(res, res) * 0.5
        meta = {"file": "terrain_height.f32", "width": res, "height": res,
                "origin_unity": [10.0, 100.0, 20.0],
                "size_unity": [40.0, 0.0, 40.0],
                "layout": "row_major_z_then_x__values_are_relative_height_meters"}
        heights.tofile(os.path.join(tmp, "terrain_height.f32"))
        with open(os.path.join(tmp, "terrain.json"), "w") as f:
            json.dump(meta, f)
        th = ww.TerrainHeightField.load(tmp)
        # 格点精确值：ix=2, iz=1 → x=10+2/4*40=30, z=20+1/4*40=30
        # h[1,2] = (1*5+2)*0.5 = 3.5 → 绝对 103.5
        assert abs(th.height(30.0, 30.0) - 103.5) < 1e-6
        # 双线性中点：格点 (2,1)=3.5 与 (3,1)=4.0 的中点
        assert abs(th.height(35.0, 30.0) - 103.75) < 1e-6
        # 界外钳制到边缘
        assert abs(th.height(-100.0, 30.0) - th.height(10.0, 30.0)) < 1e-9
        # 向量化
        v = th.height_vec(np.array([30.0, 35.0]), np.array([30.0, 30.0]))
        assert v.shape == (2,) and abs(v[0] - 103.5) < 1e-6
        # flat helper
        flat = ww.TerrainHeightField.flat(height=2.5)
        assert abs(flat.height(1.0, 1.0) - 2.5) < 1e-9
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("[PASS] 地形高度场：双线性/文件往返/钳制")


def test_quat_and_rays():
    """四元数旋转语义 + 非零俯仰/带 yaw 的射线-地面求交（解析对照）。"""
    # yaw=90°：(0,0,1) → (1,0,0)（Unity：+z 朝 +x 转）
    v = ww.quat_rotate(quat_yaw(90), np.array([0.0, 0.0, 1.0]))
    assert np.allclose(v, [1.0, 0.0, 0.0], atol=1e-12), v
    # identity 不变
    v = ww.quat_rotate(quat_identity(), np.array([1.0, 2.0, 3.0]))
    assert np.allclose(v, [1.0, 2.0, 3.0])
    # 俯仰 90°：(0,0,1) → (0,-1,0) 直视正下方
    v = ww.quat_rotate(quat_pitch_down(90), np.array([0.0, 0.0, 1.0]))
    assert np.allclose(v, [0.0, -1.0, 0.0], atol=1e-12), v

    # 相机 (0,5,0) 俯仰 45°：中心像素射线应命中平地 (0, 0, 5)
    flat = ww.TerrainHeightField.flat(height=0.0)
    cam = (0.0, 5.0, 0.0)
    fx, fy, cx, cy = meta_like_intr()
    d = ww.camera_rays_world([cx], [cy], quat_pitch_down(45), fx, fy, cx, cy)
    X, Z, cl = ww.rays_terrain_intersect(cam, d, flat)
    assert not cl[0]
    # 平地 helper 是 2×2 粗网格（bracket 步长 25 m），容差放到 1e-3
    assert abs(X[0]) < 1e-3 and abs(Z[0] - 5.0) < 1e-3, (X[0], Z[0])
    # 加 yaw=90°（先俯仰再偏航，合成四元数 qy⊗qx）
    q = quat_yaw(90)
    qp = quat_pitch_down(45)
    # qy⊗qx 手算太繁，用旋转结合律验证：q_total 作用 = yaw(pitch(v))
    d_pitch = ww.camera_rays_world([cx], [cy], qp, fx, fy, cx, cy)
    d_total = ww.quat_rotate(q, d_pitch)
    X, Z, _ = ww.rays_terrain_intersect(cam, d_total, flat)
    assert abs(X[0] - 5.0) < 1e-3 and abs(Z[0]) < 1e-3, (X[0], Z[0])
    # 上翘射线 → clipped，水平距离 = d_max
    d_up = ww.camera_rays_world([cx], [0.0], quat_identity(), fx, fy, cx, cy)
    X, Z, cl = ww.rays_terrain_intersect(cam, d_up, flat, d_max=30.0)
    assert cl[0] and abs(math.hypot(X[0], Z[0]) - 30.0) < 1e-6
    print("[PASS] 四元数旋转 + 非零俯仰/yaw 射线求交（含上翘截断）")


def test_undulating_terrain():
    """起伏地形：直视下方射线命中高度场表面（与暴力扫描对照）。"""
    x0, x1, z0, z1 = -50.0, 50.0, -50.0, 50.0
    res = 33
    gx = np.linspace(x0, x1, res)
    gz = np.linspace(z0, z1, res)
    GX, GZ = np.meshgrid(gx, gz)  # row=z, col=x
    H = 2.0 * np.exp(-((GX - 5.0) ** 2 + (GZ - 12.0) ** 2) / 8.0)
    th = ww.TerrainHeightField(H, origin=(x0, 0.0, z0),
                               size=(x1 - x0, 0.0, z1 - z0))
    # 斜射线（俯仰 30° 朝 +z），与暴力扫描的交点对照
    cam = (0.0, 6.0, 0.0)
    fx, fy, cx, cy = meta_like_intr()
    d = ww.camera_rays_world([cx], [cy + 100], quat_pitch_down(10),
                             fx, fy, cx, cy)[0]
    X, Z, cl = ww.rays_terrain_intersect(cam, d.reshape(1, 3), th)
    assert not cl[0]
    # 暴力扫描 t：o.y + t*d.y == terrain(o.x+t*d.x, o.z+t*d.z)
    ts = np.linspace(0.01, 60.0, 20000)
    f = (cam[1] + ts * d[1]) - th.height_vec(cam[0] + ts * d[0],
                                             cam[2] + ts * d[2])
    i = int(np.flatnonzero(np.diff(np.sign(f)) != 0)[0])
    t_ref = ts[i]
    assert abs(X[0] - (cam[0] + t_ref * d[0])) < 0.05, (X[0], t_ref * d[0])
    assert abs(Z[0] - (cam[2] + t_ref * d[2])) < 0.05, (Z[0], t_ref * d[2])
    # 命中点高度 ≈ 地形高度（自洽）
    h_hit = cam[1] + ((Z[0] - cam[2]) / d[2]) * d[1]
    assert abs(h_hit - th.height(X[0], Z[0])) < 0.05
    print("[PASS] 起伏地形射线求交（不动点 vs 暴力扫描一致）")


def make_run_dir(tmp, cam_pos, cam_quat, terrain_h=None, terrain_origin=None,
                 terrain_size=None, frames_spec=None, vfov=70.0):
    """合成 W1Capture run 目录。frames_spec: [(frame_id, target_kind)]。"""
    run = os.path.join(tmp, "run_20261213_120000")
    os.makedirs(os.path.join(run, "frames"))
    # 地形
    res = 17
    (x0, x1), (z0, z1) = ((-60.0, 60.0), (-60.0, 60.0))
    gx = np.linspace(x0, x1, res)
    gz = np.linspace(z0, z1, res)
    GX, GZ = np.meshgrid(gx, gz)
    H = (terrain_h(GX, GZ) if terrain_h else np.zeros_like(GX)).astype("<f4")
    H.tofile(os.path.join(run, "terrain_height.f32"))
    with open(os.path.join(run, "terrain.json"), "w") as f:
        json.dump({"file": "terrain_height.f32", "width": res, "height": res,
                   "origin_unity": [x0, 0.0, z0], "size_unity": [x1 - x0, 0.0, z1 - z0],
                   "layout": "row_major_z_then_x__values_are_relative_height_meters"}, f)
    hfov = math.degrees(2 * math.atan(math.tan(math.radians(vfov) / 2) * 640 / 480))
    metas = []
    for fid, kind in (frames_spec or [(0, "water")]):
        rgb = np.full((480, 640, 3), (60, 120, 60), dtype=np.uint8)
        gt = np.zeros((480, 640, 3), dtype=np.uint8)
        if kind == "water":
            gt[300:480, 160:480] = (255, 255, 255)   # 底部中央危险区
        cv2.imwrite(os.path.join(run, "frames", f"rgb_{fid:04d}.png"), rgb)
        cv2.imwrite(os.path.join(run, "frames", f"gt_{fid:04d}.png"), gt)
        metas.append({
            "frame_id": fid, "rgb": f"frames/rgb_{fid:04d}.png",
            "gt": f"frames/gt_{fid:04d}.png",
            "target_kind": kind, "target_object": "puddle_0",
            "camera_world_position": list(cam_pos),
            "camera_world_rotation_xyzw": list(cam_quat),
            "robot_world_position": [cam_pos[0], cam_pos[1] - 0.3, cam_pos[2]],
            "robot_ros_yaw_deg": 0.0,
            "camera_vertical_fov_deg": vfov,
            "camera_horizontal_fov_deg": hfov,
            "image_width": 640, "image_height": 480,
            "gt_hazard_pixels": int(np.all(gt == 255, axis=2).sum()),
            "rgb_pure_black_fraction": 0.0, "rgb_pure_white_fraction": 0.0,
        })
    with open(os.path.join(run, "metadata.jsonl"), "w") as f:
        for m in metas:
            f.write(json.dumps(m) + "\n")
    return run


def fake_vlm_raw(rows=(5, 6, 7), cols=(2, 3, 4, 5), r=0.9):
    grid = [[None] * 8 for _ in range(8)]
    for rr in rows:
        for cc in cols:
            grid[rr][cc] = r
    return json.dumps({"grid": grid, "open_flags": [], "confidence": 0.8})


def test_world_disks_and_horizon_cells():
    """世界系圆盘：底部格落在前方；过地平线格记入 horizon_cells。"""
    flat = ww.TerrainHeightField.flat(height=0.0)
    cam = (0.0, 3.0, 0.0)
    q = quat_identity()  # 水平相机：v<cy 的格全部上翘
    intr = meta_like_intr()
    risk = [[None] * 8 for _ in range(8)]
    risk[7][3] = 0.9   # 底边中央 → 应命中前方
    risk[7][4] = 0.9
    risk[0][3] = 0.9   # 顶行 → 上翘，进 horizon_cells
    disks, horizon = ww.grid_to_world_disks(risk, cam, q, intr, flat,
                                            d_max=30.0)
    assert len(disks) == 3 and horizon == [[0, 3]]
    d_bottom = [d for d in disks if d["row"] == 7]
    # 平底 v=480 行命中 z = 3·fy/240 ≈ 4.28 m
    for d in d_bottom:
        assert 3.0 < d["center_z"] < 6.0, d
        assert abs(d["center_x"]) < 1.0, d
        assert d["n_clipped"] == 0
    d_top = [d for d in disks if d["row"] == 0][0]
    assert d_top["n_clipped"] == 4
    # 截断圆盘中心距不超过 d_max + 容差（不无限大）
    assert math.hypot(d_top["center_x"], d_top["center_z"]) <= 30.0 + 1.0
    # 风险阈值
    disks2, _ = ww.grid_to_world_disks(risk, cam, q, intr, flat,
                                       risk_threshold=0.95)
    assert disks2 == []
    print("[PASS] 世界系圆盘 + horizon_cells 诊断 + 截断上界")


def test_gt_white_projection_world():
    """GT 白像素世界投影：带俯仰相机 + 平地，落点与解析解一致。"""
    flat = ww.TerrainHeightField.flat(height=0.0)
    cam = (0.0, 3.0, 0.0)
    q = quat_identity()
    intr = meta_like_intr()
    grid = g.RasterGrid(x_range=(-12, 12), y_range=(-2, 22), res=0.05)
    gt = np.zeros((480, 640, 3), dtype=np.uint8)
    gt[400:480, 240:400] = 255   # 底部中央
    raster, area, diag = ww.project_gt_white_to_raster(
        gt, cam, q, intr, flat, grid)
    assert area > 0.5, area
    assert diag["n_clipped"] == 0, diag
    ys, xs = np.nonzero(raster)
    cz = ys.mean() * grid.res + grid.y_min
    cxx = xs.mean() * grid.res + grid.x_min
    # v=400..480 → z = 3·fy/(v-240) ∈ [4.28, 6.43]，x≈0
    assert abs(cxx) < 0.5 and 4.0 < cz < 7.0, (cxx, cz)
    # 白色画到上半图（越过地平线）→ 大量 clipped（方向/翻转异常诊断）
    gt_bad = np.zeros((480, 640, 3), dtype=np.uint8)
    gt_bad[0:80, 240:400] = 255
    _, _, diag_bad = ww.project_gt_white_to_raster(gt_bad, cam, q, intr,
                                                   flat, grid)
    assert diag_bad["clipped_fraction"] > 0.5, diag_bad
    print(f"  GT centroid=({cxx:.2f}, {cz:.2f}), area={area:.2f} m2, "
          f"flip-diag clipped={diag_bad['clipped_fraction']:.2f}")
    print("[PASS] GT 白像素世界投影（含翻转诊断）")


def test_end_to_end_run_dir():
    """合成 run 目录端到端：起伏地形 + 俯仰相机 + positive/confuser 记账。"""
    tmp = tempfile.mkdtemp(prefix="w1run_")
    try:
        # 起伏地形：前方有个 1 m 鼓包
        bump = lambda GX, GZ: 1.0 * np.exp(-((GX) ** 2 + (GZ - 10.0) ** 2) / 16.0)
        cam = (0.0, 3.0, 0.0)
        q = quat_pitch_down(15)   # 非零俯仰
        run = make_run_dir(tmp, cam, q, terrain_h=bump,
                           frames_spec=[(0, "water"), (1, "wet_asphalt")])
        # 格式自动检测
        assert ww.find_w1_runs(tmp) == [run]
        tasks = g.collect_w1_tasks(tmp)
        assert len(tasks) == 2
        cache = {m["rgb"]: fake_vlm_raw() for m, _ in tasks}
        frames = [g.process_frame_w1(m, th, 0.0, vlm_cache=cache,
                                     eval_range=25.0)
                  for m, th in tasks]
        f0, f1 = frames
        assert f0["sample_role"] == "positive" and f0["iou"] is not None
        assert f0["iou"] > 0.0 and f0["iou_quant_ub"] is not None
        assert f0["json_ok"] is True and f0["n_disks"] == 12
        # 俯仰 15° 相机：GT 落点应在前方（不再用平地默认——有鼓包也能投影）
        assert f0["gt_area_m2"] > 0.3
        assert f0["gt_diag"]["clipped_fraction"] < 0.1
        # 混淆帧：GT 空 → 只查误报
        assert f1["sample_role"] == "confuser" and f1["iou"] is None
        assert f1["pred_area_m2"] > 0.0   # VLM 照样报 → 误报计入
        for fr in frames:
            fr["vlm_attempted"] = True
            fr["latency_s"] = 1.0
        s = g.summarize(frames, n_boot=200, seed=0)
        assert s["n_iou_frames"] == 1, s["n_iou_frames"]
        assert s["iou_mean"] == f0["iou"]
        assert s["n_confuser_frames"] == 1
        assert s["confuser_false_alarm_frames"] == 1
        assert s["confuser_excess_area_mean_m2"] == f1["excess_area_m2"]
        assert f1["excess_area_m2"] == f1["pred_area_m2"]
        assert s["rgb_pure_black_fraction_max"] == 0.0
        print(f"  positive iou={f0['iou']:.3f}, ub={f0['iou_quant_ub']:.3f}, "
              f"confuser pred={f1['pred_area_m2']:.2f} m2")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("[PASS] run 目录端到端（起伏地形 + 俯仰 + positive/confuser）")


def test_frame_intrinsics():
    """逐帧内参：fx/fy 分别由 hfov/vfov 推算（非方形像素）。"""
    meta = {"image_width": 640, "image_height": 480,
            "camera_horizontal_fov_deg": 80.0,
            "camera_vertical_fov_deg": 60.0}
    fx, fy, cx, cy = ww.frame_intrinsics(meta)
    assert abs(fy - 240 / math.tan(math.radians(30))) < 1e-9
    assert abs(fx - 320 / math.tan(math.radians(40))) < 1e-9
    assert abs(fx - fy) > 1.0   # 确实非方形像素
    print("[PASS] 逐帧内参（hfov/vfov 分离推算）")


def test_frame44_regression():
    """真实数据回归：run_20261213_202458 frame44。

    旧 bug：v=221, u=118..153 的远水条带，不动点迭代跳根（相邻投影点
    距离 103.68 m，t 甚至为负），GT 面积被线宽放大到 576 m²（整个窗口）。
    修复后：射线参数 t ≈ 19.83（与 30000 点暴力扫描一致）、相邻距离
    连续、GT 面积回到十几 m² 量级。数据缺失时跳过。
    """
    run = ("/home/admin0/YOPO-Rally-Whole/YOPO-Sim-Project/"
           "W1Data/run_20261213_202458")
    if not os.path.exists(os.path.join(run, "metadata.jsonl")):
        print("[SKIP] frame44 回归：真实数据不存在")
        return
    th = ww.TerrainHeightField.load(run)
    meta = None
    with open(os.path.join(run, "metadata.jsonl")) as f:
        for line in f:
            m = json.loads(line)
            if m["frame_id"] == 44:
                meta = m
                break
    assert meta is not None
    cam = np.array(meta["camera_world_position"])
    q = meta["camera_world_rotation_xyzw"]
    intr = ww.frame_intrinsics(meta)

    # --- 射线回归 ---
    us = list(range(118, 154))
    d = ww.camera_rays_world(us, [221] * len(us), q, *intr)
    X, Z, cl = ww.rays_terrain_intersect(cam, d, th)
    assert not cl.any(), "near-horizontal rays should hit terrain, not clip"
    horiz = np.hypot(d[:, 0], d[:, 2])
    ts_hit = np.hypot(X - cam[0], Z - cam[2]) / horiz
    assert (ts_hit > 0).all(), "t must be positive (no behind-camera roots)"
    # 暴力扫描对照 u=118：根在 t=19.834
    d0 = d[0]
    ts = np.linspace(0.01, 30, 30000)
    f = (cam[1] + ts * d0[1]) - th.height_vec(cam[0] + ts * d0[0],
                                              cam[2] + ts * d0[2])
    t_ref = ts[int(np.flatnonzero(np.diff(np.sign(f)) != 0)[0])]
    assert abs(ts_hit[0] - t_ref) < 0.2, (ts_hit[0], t_ref)
    adj = np.abs(np.diff(ts_hit))
    assert adj.max() < 0.2, f"adjacent jump {adj.max():.2f} (was 103.68)"

    # --- GT 面积回归 ---
    gt = cv2.imread(os.path.join(run, "frames", "gt_0044.png"))
    grid = g.RasterGrid(x_range=(15, 39), y_range=(18, 42), res=0.05)
    raster, area, diag = ww.project_gt_white_to_raster(gt, cam, q, intr, th,
                                                       grid)
    assert 2.0 < area < 60.0, f"GT area {area} (was 576.0 = whole window)"
    assert diag["n_span_outlier"] == 0, diag
    assert area < 0.5 * (24 * 24), "GT must not fill the eval window"
    print(f"  frame44: t_ref={t_ref:.3f}, adj_max={adj.max():.4f}, "
          f"GT area={area:.2f} m2 (was 576.0)")
    print("[PASS] 真实 frame44 射线/面积回归")


def main():
    test_terrain_heightfield()
    test_quat_and_rays()
    test_undulating_terrain()
    test_world_disks_and_horizon_cells()
    test_gt_white_projection_world()
    test_frame_intrinsics()
    test_end_to_end_run_dir()
    test_frame44_regression()
    print("ALL W1-WORLD TESTS PASSED")


if __name__ == "__main__":
    main()
