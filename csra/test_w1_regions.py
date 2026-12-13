#!/usr/bin/env python3
"""w1_regions 离线测试；不加载 Qwen/SAM 权重。"""

import json
import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w1_regions as wr
import w1_world as ww


def test_prompts_and_strict_parsing():
    assert wr.PROMPT_A != wr.PROMPT_B
    assert '"bbox"' in wr.PROMPT_A and '"point"' not in wr.PROMPT_A
    assert '"point"' in wr.PROMPT_B and '"bbox"' not in wr.PROMPT_B
    assert '"risk":0.8' in wr.PROMPT_A and '"risk":0.7' in wr.PROMPT_B

    a = wr.validate_region_output(json.dumps({"regions": [
        {"class": "water", "risk": 0.0, "bbox": [0, 100, 1000, 900]},
        {"class": "mud", "risk": 0.35, "bbox": [10.5, 20, 30, 40]},
    ]}), "A")
    assert a["regions"][0]["risk"] == 0.0
    assert len([r for r in a["regions"] if r["risk"] > 0.0]) == 1
    b = wr.validate_region_output(
        '```json\n{"regions":[{"class":"sand","risk":1,"point":[500,600]}]}\n```',
        "B")
    assert b["regions"][0]["point"] == [500.0, 600.0]
    assert wr.validate_region_output('{"regions":[]}', "A") == {"regions": []}

    invalid_a = [
        "not json",
        'prose {"regions":[]}',
        '{"regions":[],"confidence":0.8}',
        '{"regions":[{"class":"water","risk":0.8,"bbox":[1,2,3]}]}',
        '{"regions":[{"class":"Water","risk":0.8,"bbox":[1,2,3,4]}]}',
        '{"regions":[{"class":"water","risk":-0.1,"bbox":[1,2,3,4]}]}',
        '{"regions":[{"class":"water","risk":0.8,"bbox":[3,2,1,4]}]}',
        '{"regions":[{"class":"water","risk":0.8,"bbox":[1,2,3,1001]}]}',
        '{"regions":[{"class":"water","risk":true,"bbox":[1,2,3,4]}]}',
        '{"regions":[{"class":"water","risk":0.8,"point":[1,2]}]}',
        '{"regions":[{"class":"water","risk":NaN,"bbox":[1,2,3,4]}]}',
    ]
    for raw in invalid_a:
        assert wr.parse_region_output(raw, "A") is None, raw
    assert wr.parse_region_output(
        '{"regions":[{"class":"mud","risk":0.5,"point":[1]}]}', "B") is None
    assert wr.parse_region_output(
        '{"regions":[{"class":"mud","risk":"0.5","point":[1,2]}]}', "B") is None
    print("[PASS] A/B prompt、严格 JSON 与 risk=0 保留")


def test_coordinate_conversion():
    regions = [{"class": "water", "risk": 0.8, "bbox": [0, 250, 1000, 750]}]
    assert wr.normalized_prompts_to_pixels(regions, "A", 640, 480) == [
        [0.0, 120.0, 640.0, 360.0]
    ]
    points = [{"class": "water", "risk": 0.8, "point": [500, 1000]}]
    converted = wr.normalized_prompts_to_pixels(points, "B", 640, 480)
    assert converted == [[320.0, 479.0]]
    print("[PASS] 0-1000 坐标到 SAM 像素坐标")


def test_enclosing_circle_and_world_projection():
    disk = wr.points_to_world_disk([(0, 0), (2, 0)], inflation=1.08)
    assert math.isclose(disk["center_x"], 1.0, abs_tol=1e-6)
    assert math.isclose(disk["center_z"], 0.0, abs_tol=1e-6)
    assert math.isclose(disk["base_radius"], 1.0, abs_tol=1e-6)
    assert math.isclose(disk["radius"], 1.08, abs_tol=1e-6)
    assert wr.points_to_world_disk([]) is None
    single = wr.points_to_world_disk([(4, 5)])
    assert single["radius"] == 0.0

    mask = np.zeros((48, 64), dtype=bool)
    mask[36:48, 20:44] = True
    terrain = ww.TerrainHeightField.flat()
    intr = (45.0, 45.0, 32.0, 24.0)
    projected, diag = wr.mask_to_world_disk(
        mask, (0.0, 3.0, 0.0), (0.0, 0.0, 0.0, 1.0), intr, terrain)
    assert projected is not None and projected["center_z"] > 0.0
    assert projected["radius"] == projected["base_radius"] * 1.08
    assert diag == {"n_mask_pixels": 288, "n_projected": 288, "n_clipped": 0}
    empty, empty_diag = wr.mask_to_world_disk(
        np.zeros_like(mask), (0.0, 3.0, 0.0), (0.0, 0.0, 0.0, 1.0),
        intr, terrain)
    assert empty is None and empty_diag["n_mask_pixels"] == 0
    print("[PASS] 掩膜世界投影、最小外接圆与 ×1.08")


def test_detection_risk_and_confuser_accounting():
    grid = wr.gate.RasterGrid(x_range=(0, 1), y_range=(0, 1), res=0.1)
    gt = grid.empty()
    gt[2:5, 2:5] = 1
    detection = gt.copy()
    detection[8, 8] = 1
    risk = grid.empty()
    metrics = wr.evaluate_rasters(detection, risk, gt, grid, "wet_asphalt")
    assert metrics["detection"]["iou"] is not None
    assert metrics["risk_aware"]["iou"] == 0.0
    assert math.isclose(metrics["detection"]["pred_outside_gt_area_m2"], 0.01)
    assert metrics["detection"]["confuser_false_alarm"] is True
    assert metrics["risk_aware"]["confuser_false_alarm"] is False

    contained = wr.evaluate_rasters(gt, grid.empty(), gt, grid, "wet_asphalt")
    assert contained["detection"]["pred_area_m2"] > 0.0
    assert contained["detection"]["pred_outside_gt_area_m2"] == 0.0
    assert contained["detection"]["confuser_false_alarm"] is False

    base = {"vlm_attempted": True, "json_ok": True, "gt_area_m2": 0.09,
            "target_kind": "wet_asphalt", "vlm_latency_s": 1.0,
            "sam_latency_s": 0.2, "model_total_latency_s": 1.2,
            "total_latency_s": 1.3, **metrics}
    summary = wr.summarize([base], n_boot=100, seed=0)
    for mode in ("detection", "risk_aware"):
        assert summary[mode]["n_gt_nonempty_frames"] == 1
        assert summary[mode]["n_iou_frames"] == 1
        assert summary[mode]["n_confuser_with_gt_in_iou"] == 1
    assert summary["detection"]["confuser_false_alarm_frames"] == 1
    assert summary["risk_aware"]["confuser_false_alarm_frames"] == 0
    print("[PASS] 双口径、GT 非空混淆帧入 IoU、混淆误报仅 pred\\GT")


def test_cache_roundtrip_and_invalidation():
    with tempfile.TemporaryDirectory(prefix="w1regions_test_") as tmp:
        wr._save_vlm_cache(tmp, "prompt-v1", "image-v1", '{"regions":[]}', 1.25)
        hit = wr._load_vlm_cache(tmp, "prompt-v1", "image-v1")
        assert hit == {"raw": '{"regions":[]}', "vlm_latency_s": 1.25}
        assert wr._load_vlm_cache(tmp, "prompt-v2", "image-v1") is None
        assert wr._load_vlm_cache(tmp, "prompt-v1", "image-v2") is None

        masks = np.ones((2, 8, 9), dtype=bool)
        scores = np.array([0.7, 0.8])
        wr._atomic_npz(os.path.join(tmp, "sam_masks.npz"), masks, scores)
        wr._atomic_json(os.path.join(tmp, "sam.json"), {
            "signature": "sam-v1", "sam_latency_s": 0.3,
        })
        hit = wr._load_sam_cache(tmp, "sam-v1", 2, (8, 9, 3))
        assert np.array_equal(hit["masks"], masks)
        assert np.array_equal(hit["scores"], scores)
        assert hit["sam_latency_s"] == 0.3
        assert wr._load_sam_cache(tmp, "sam-v2", 2, (8, 9, 3)) is None
        assert wr._load_sam_cache(tmp, "sam-v1", 1, (8, 9, 3)) is None
    print("[PASS] VLM/SAM 缓存往返及 prompt/image/region 失效")


def main():
    test_prompts_and_strict_parsing()
    test_coordinate_conversion()
    test_enclosing_circle_and_world_projection()
    test_detection_risk_and_confuser_accounting()
    test_cache_roundtrip_and_invalidation()
    print("ALL W1-REGION TESTS PASSED")


if __name__ == "__main__":
    main()
