#!/usr/bin/env python3
"""test_w1_gate.py — W1 门禁离线测试（投影 / IoU / bootstrap / 解析 / 帧发现）

不加载 VLM 模型（vlm_common 仅在 process_frame 解析路径上惰性 import，
venv 环境有 torch，可安全跑）。不依赖 ROS。

用法（需要 venv 的 cv2/numpy）：
    /home/admin0/YOPO-Rally-Whole/YOPO-Rally/.venv/bin/python csra/test_w1_gate.py
"""

import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

import mask_to_disk as m2d
import w1_gate as g


def make_cls_map(water_rows=None, water_cols=None, shape=(480, 640)):
    """合成 GT 类别图：指定范围填水(1)，其余地面(0)。"""
    cls = np.zeros(shape, dtype=np.uint8)
    if water_rows is not None:
        cls[water_rows[0]:water_rows[1], water_cols[0]:water_cols[1]] = 1
    return cls


def test_gt_projection_geometry():
    """底部中央大块水 → 地面栅格应落在正前方且面积合理。"""
    grid = g.RasterGrid()
    cls = make_cls_map(water_rows=(300, 480), water_cols=(160, 480))
    raster, area = g.project_gt_to_raster(cls, (1,), grid)
    assert raster.any(), "GT projection empty"
    # 理论范围：x ∈ [0.64, 2.09]，y ∈ [-0.91, 0.91]
    ys, xs = np.nonzero(raster)
    cx_cells = xs.mean() * grid.res + grid.x_min
    cy_cells = ys.mean() * grid.res + grid.y_min
    assert 0.5 < cx_cells < 2.5, f"GT centroid x implausible: {cx_cells}"
    assert abs(cy_cells) < 0.3, f"GT centroid y should be near 0: {cy_cells}"
    assert 0.5 < area < 6.0, f"GT area implausible: {area}"
    print(f"  GT centroid=({cx_cells:.2f}, {cy_cells:.2f}), area={area:.2f} m2")
    print("[PASS] GT 投影几何：底部水区落在正前方合理范围")


def test_fragment_filtering():
    """< 0.5 m² 的 GT 碎片应被过滤；大块保留。"""
    grid = g.RasterGrid()
    # 小块水：底部中央 60×80 px，理论面积 ~0.03 m²
    cls_small = make_cls_map(water_rows=(440, 480), water_cols=(280, 360))
    raster, area = g.project_gt_to_raster(cls_small, (1,), grid)
    assert area == 0.0 and not raster.any(), \
        f"small fragment should be filtered, got area={area}"
    # 同样的块把阈值降到 0.01 m² 应保留
    raster2, area2 = g.project_gt_to_raster(cls_small, (1,), grid,
                                            min_area_m2=0.01)
    assert area2 > 0.0, "fragment should survive with lower threshold"
    print("[PASS] GT 碎片过滤（0.5 m² 阈值生效）")


def test_iou_and_quantized_ub():
    """IoU 基本性质 + 量化上限 ≥ 实际 IoU（同格集合圆盘⊇四边形）。"""
    grid = g.RasterGrid()
    a = grid.empty()
    b = grid.empty()
    cv2.circle(a, grid.to_cv(2.0, 0.0), 20, 1, -1)
    assert g.raster_iou(a, a) == 1.0
    assert g.raster_iou(a, b) == 0.0
    assert g.raster_iou(grid.empty(), grid.empty()) is None

    # GT 覆盖图像下部中央；VLM 网格标 rows 5-7 / cols 2-5 → 圆盘应罩住 GT
    cls = make_cls_map(water_rows=(300, 480), water_cols=(160, 480))
    gt_raster, gt_area = g.project_gt_to_raster(cls, (1,), grid)
    risk = [[None] * 8 for _ in range(8)]
    for r in (5, 6, 7):
        for c in (2, 3, 4, 5):
            risk[r][c] = 0.9
    disks = m2d.grid_to_disks(risk)
    pred = g.disks_to_raster(disks, grid)
    iou = g.raster_iou(pred, gt_raster)
    ub, n_hit = g.quantized_iou_upper_bound(gt_raster, grid)
    assert iou is not None and 0.0 < iou <= 1.0
    assert ub is not None and n_hit > 0
    assert ub >= iou - 0.05, f"quantized UB {ub} should >= disk IoU {iou}"
    print(f"  disk IoU={iou:.3f}, quantized UB={ub:.3f} (cells selected={n_hit})")
    print("[PASS] IoU 计算 + 量化 IoU 上限性质")


def test_bootstrap_ci():
    """bootstrap CI：常数列收敛、可复现、lower ≤ mean ≤ upper。"""
    mean, lo, hi = g.bootstrap_ci([0.5] * 10, n_boot=500, seed=0)
    assert mean == 0.5 and lo == 0.5 and hi == 0.5
    vals = list(np.random.default_rng(42).random(50))
    m1, l1, h1 = g.bootstrap_ci(vals, n_boot=500, seed=7)
    m2, l2, h2 = g.bootstrap_ci(vals, n_boot=500, seed=7)
    assert (l1, h1) == (l2, h2), "same seed must reproduce"
    assert l1 <= m1 <= h1
    assert g.bootstrap_ci([], n_boot=100) == (None, None, None)
    print(f"  mean={m1:.3f}, CI95=[{l1:.3f}, {h1:.3f}] (n=50)")
    print("[PASS] bootstrap CI")


def test_integrity_check():
    """RGB 中含纯类别色 → exact 占比命中；自然图 exact 应为 0。"""
    rgb = np.zeros((100, 100, 3), dtype=np.uint8)
    rgb[:, :] = (120, 130, 140)                    # 普通颜色
    out = g.render_integrity_check(rgb)
    assert all(v["exact"] == 0.0 for v in out.values())
    rgb[10:20, 10:20] = (255, 0, 0)                # BGR 纯蓝 = 水类别色
    out = g.render_integrity_check(rgb)
    assert abs(out[1]["exact"] - 0.01) < 1e-9, out[1]
    print("[PASS] RGB/GT 渲染完整性检查（类别色渗入检测）")


def test_find_pairs_and_process_frame():
    """帧发现 + process_frame 端到端（合成 png + vlm_cache 注入假 VLM 输出）。"""
    tmp = tempfile.mkdtemp(prefix="w1gate_")
    try:
        tex = os.path.join(tmp, "Scene_0", "Textures")
        os.makedirs(tex)
        rgb = np.full((480, 640, 3), (60, 120, 60), dtype=np.uint8)  # 草地绿
        seg = np.zeros((480, 640, 3), dtype=np.uint8)
        seg[300:480, 160:480] = (255, 0, 0)        # BGR 纯蓝 = 水
        cv2.imwrite(os.path.join(tex, "rgb_0.png"), rgb)
        cv2.imwrite(os.path.join(tex, "seg_0.png"), seg)
        cv2.imwrite(os.path.join(tex, "rgb_1.png"), rgb)   # 无配对 seg → 跳过
        # 扁平 exr 兼容检查（不参与配对）
        pairs = g.find_frame_pairs(tmp)
        assert len(pairs) == 1 and pairs[0]["frame"] == "0", pairs

        # 假 VLM 输出：rows 5-7 / cols 2-5 风险 0.9
        grid_risk = [[None] * 8 for _ in range(8)]
        for r in (5, 6, 7):
            for c in (2, 3, 4, 5):
                grid_risk[r][c] = 0.9
        raw = json.dumps({"grid": grid_risk, "open_flags": [],
                          "confidence": 0.8})
        cache = {pairs[0]["rgb"]: raw}
        grid = g.RasterGrid()
        rec = g.process_frame(pairs[0], grid, (1,), 0.0, None,
                              vlm_cache=cache)
        assert rec["json_ok"] is True and rec["n_disks"] == 12
        assert rec["gt_area_m2"] > 0.5 and rec["pred_area_m2"] > 0.0
        assert rec["iou"] is not None and rec["iou"] > 0.0
        assert rec["iou_quant_ub"] is not None

        # JSON 解析失败 → json_ok False、无圆盘、IoU=0（GT 非空时）
        cache2 = {pairs[0]["rgb"]: "this is not json"}
        rec2 = g.process_frame(pairs[0], grid, (1,), 0.0, None,
                               vlm_cache=cache2)
        assert rec2["json_ok"] is False and rec2["n_disks"] == 0
        assert rec2["iou"] == 0.0

        # 风险阈值：r=0.3 全部低于阈值 0.5 → 无圆盘
        low = json.dumps({"grid": [[0.3] * 8 for _ in range(8)],
                          "open_flags": [], "confidence": 0.5})
        rec3 = g.process_frame(pairs[0], grid, (1,), 0.5, None,
                               vlm_cache={pairs[0]["rgb"]: low})
        assert rec3["n_disks"] == 0 and rec3["iou"] == 0.0

        # summary 结构
        rec["latency_s"] = 1.0
        rec2["latency_s"] = 1.2
        for r in (rec, rec2):
            r["vlm_attempted"] = True
        s = g.summarize([rec, rec2], n_boot=200, seed=0)
        assert s["json_success_rate"] == 0.5
        assert s["n_iou_frames"] == 2
        assert s["latency_p95_s"] is not None
        assert "gate_iou_pass" in s and "gate_latency_pass" in s
        print(f"  iou={rec['iou']:.3f}, ub={rec['iou_quant_ub']:.3f}, "
              f"summary json_rate={s['json_success_rate']}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("[PASS] 帧发现 + process_frame 端到端（含解析失败与阈值分支）")


def main():
    test_gt_projection_geometry()
    test_fragment_filtering()
    test_iou_and_quantized_ub()
    test_bootstrap_ci()
    test_integrity_check()
    test_find_pairs_and_process_frame()
    print("ALL W1-GATE TESTS PASSED")


if __name__ == "__main__":
    main()
