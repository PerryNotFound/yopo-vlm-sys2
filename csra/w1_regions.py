#!/usr/bin/env python3
"""W1 方案 A（bbox+SAM）/ B（point+SAM）离线评测。

复用 w1_world 的真实 Unity 相机/地形投影、w1_gate 的评测窗口/GT/统计，
以及 vlm_common.GridAuditor 的 Qwen 权重加载。缓存位于输出目录的
A/cache/ 与 B/cache/，prompt 或输入变化会使对应 VLM 缓存失效。

开发帧与完整集使用同一输出目录即可复用开发帧缓存：
    python csra/w1_regions.py --data-dir <run> --out-dir data/csra_w1_regions --limit 1
    python csra/w1_regions.py --data-dir <run> --out-dir data/csra_w1_regions
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mask_to_disk as m2d
import w1_gate as gate
import w1_world as ww
from vlm_common import GridAuditor, MODEL_ID_DEFAULT

SAM_MODEL_ID_DEFAULT = "/home/admin0/YOPO-Rally-Whole/models/sam-vit-base"
LABELS = ("water", "sand", "mud")
MAX_REGIONS = 16
REGION_MAX_NEW_TOKENS = 512

_PROMPT_COMMON = (
    "You are a terrain detector for an off-road wheeled robot. Inspect the "
    "front-view image and identify only actual visible water, sand, and mud. "
    "Do not use any other class. Do not label grass, ordinary soil, rocks, sky, "
    "wet asphalt, shadows, or other look-alikes as water/sand/mud unless the "
    "image actually shows that terrain. Include every spatially distinct visible "
    "water/sand/mud region, including small regions. Use image-normalized integer "
    "coordinates from 0 to 1000: x=0 is the left edge, x=1000 the right edge, "
    "y=0 the top edge, and y=1000 the bottom edge. For each region, class must "
    "be exactly one of water, sand, mud. Also estimate driving risk on a 0-1 "
    "scale: 0.0 means no added risk for a wheeled robot and 1.0 means extreme "
    "risk. Risk is not detection confidence; report the actual risk even when "
    "it is 0.0. Output at most 16 regions. Output one JSON object only, with no "
    "markdown, explanation, or additional keys. "
)

PROMPT_A = (
    _PROMPT_COMMON
    + "Give one tight axis-aligned bounding box per region; do not merge separate "
      "regions into one box. The exact schema is "
      '{"regions":[{"class":"water","risk":0.8,"bbox":[100,200,300,400]}]}. '
      "bbox is [x0,y0,x1,y1], with x0<x1 and y0<y1. The numeric values in the "
      "schema illustrate types only; replace every value with your observation. "
      'If no target terrain is visible, output {"regions":[]}.'
)

PROMPT_B = (
    _PROMPT_COMMON
    + "Give exactly one foreground point per region, placed well inside the visible "
      "region and away from its boundary; do not output multiple points for one "
      "region. The exact schema is "
      '{"regions":[{"class":"sand","risk":0.7,"point":[200,300]}]}. '
      "point is [x,y]. The numeric values in the schema illustrate types only; "
      "replace every value with your observation. "
      'If no target terrain is visible, output {"regions":[]}.'
)

PROMPTS = {"A": PROMPT_A, "B": PROMPT_B}


class RegionParseError(ValueError):
    pass


def _number(value, name, lo, hi):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RegionParseError(f"{name} must be numeric")
    value = float(value)
    if not math.isfinite(value) or not lo <= value <= hi:
        raise RegionParseError(f"{name} outside [{lo},{hi}] or non-finite")
    return value


def validate_region_output(raw, mode):
    """严格解析单个 JSON 对象；任一区域无效则整帧失败，不静默修补。"""
    if mode not in PROMPTS:
        raise RegionParseError(f"unknown mode {mode!r}")
    if not isinstance(raw, str) or not raw.strip():
        raise RegionParseError("empty response")
    text = raw.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(\{.*\})\s*```", text,
                         flags=re.IGNORECASE | re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    try:
        data = json.loads(
            text,
            parse_constant=lambda value: (_ for _ in ()).throw(
                RegionParseError(f"non-finite JSON constant {value}")),
        )
    except (json.JSONDecodeError, RegionParseError) as exc:
        raise RegionParseError(f"invalid JSON: {exc}") from exc
    if not isinstance(data, dict) or set(data) != {"regions"}:
        raise RegionParseError('top level must contain only "regions"')
    items = data["regions"]
    if not isinstance(items, list) or len(items) > MAX_REGIONS:
        raise RegionParseError(f"regions must be a list of at most {MAX_REGIONS}")
    coord_key = "bbox" if mode == "A" else "point"
    expected = {"class", "risk", coord_key}
    regions = []
    for index, item in enumerate(items):
        if not isinstance(item, dict) or set(item) != expected:
            raise RegionParseError(f"region {index} has wrong keys")
        label = item["class"]
        if label not in LABELS:
            raise RegionParseError(f"region {index} has invalid class")
        risk = _number(item["risk"], f"region {index} risk", 0.0, 1.0)
        coords = item[coord_key]
        n_coords = 4 if mode == "A" else 2
        if not isinstance(coords, list) or len(coords) != n_coords:
            raise RegionParseError(f"region {index} has invalid {coord_key}")
        coords = [_number(v, f"region {index} coordinate", 0.0, 1000.0)
                  for v in coords]
        if mode == "A" and not (coords[0] < coords[2] and coords[1] < coords[3]):
            raise RegionParseError(f"region {index} has degenerate bbox")
        regions.append({"class": label, "risk": risk, coord_key: coords})
    return {"regions": regions}


def parse_region_output(raw, mode):
    try:
        return validate_region_output(raw, mode)
    except RegionParseError:
        return None


def normalized_prompts_to_pixels(regions, mode, width, height):
    """归一化坐标转 SAM 输入；bbox 用图像边界坐标，point 钳到像素内。"""
    prompts = []
    for region in regions:
        if mode == "A":
            x0, y0, x1, y1 = region["bbox"]
            prompts.append([x0 * width / 1000.0, y0 * height / 1000.0,
                            x1 * width / 1000.0, y1 * height / 1000.0])
        else:
            x, y = region["point"]
            prompts.append([min(width - 1.0, x * width / 1000.0),
                            min(height - 1.0, y * height / 1000.0)])
    return prompts


class RegionAuditor(GridAuditor):
    """复用 GridAuditor.load()，仅替换区域 prompt 与输出长度。"""

    def __init__(self, mode="A", model_id=MODEL_ID_DEFAULT,
                 max_new_tokens=REGION_MAX_NEW_TOKENS):
        super().__init__(model_id=model_id, max_new_tokens=max_new_tokens)
        self.mode = mode

    def infer(self, image_bgr):
        assert self.model is not None, "call load() first"
        image = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        messages = [{"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": PROMPTS[self.mode]},
        ]}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(
            text=[text], images=[image], return_tensors="pt").to("cuda")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latency = time.perf_counter() - t0
        response = self.processor.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return response, latency


class SamSegmenter:
    """SAM Vit-B 多提示分割；每个框/点选择一个最高预测 IoU 的掩膜。"""

    def __init__(self, model_id=SAM_MODEL_ID_DEFAULT, device=None):
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = None
        self.model = None

    def load(self):
        from transformers import SamModel, SamProcessor
        self.processor = SamProcessor.from_pretrained(self.model_id)
        self.model = SamModel.from_pretrained(self.model_id).to(self.device)
        self.model.eval()

    def segment(self, image_bgr, regions, mode):
        height, width = image_bgr.shape[:2]
        if not regions:
            return np.zeros((0, height, width), dtype=bool), np.zeros(0), 0.0
        assert self.model is not None, "call load() first"
        prompts = normalized_prompts_to_pixels(regions, mode, width, height)
        image = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        kwargs = {"input_boxes": [prompts]} if mode == "A" else {
            "input_points": [[[[x, y]] for x, y in prompts]]
        }
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        inputs = self.processor(images=image, return_tensors="pt", **kwargs)
        inputs = inputs.to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        masks_by_candidate = self.processor.image_processor.post_process_masks(
            outputs.pred_masks.detach().cpu(),
            inputs["original_sizes"].detach().cpu(),
            inputs["reshaped_input_sizes"].detach().cpu(),
        )[0]
        scores = outputs.iou_scores[0].detach().cpu().numpy()
        best = scores.argmax(axis=1)
        selected = masks_by_candidate[
            torch.arange(len(regions)), torch.from_numpy(best)
        ].numpy().astype(bool)
        selected_scores = scores[np.arange(len(regions)), best]
        if self.device == "cuda":
            torch.cuda.synchronize()
        latency = time.perf_counter() - t0
        return selected, selected_scores, latency


def points_to_world_disk(points_xz, inflation=1.08):
    """世界 XZ 点集的最小外接圆；先取凸包避免逐像素枚举外接圆。"""
    points = np.asarray(points_xz, dtype=np.float64).reshape(-1, 2)
    if len(points) == 0:
        return None
    if len(points) == 1:
        center = points[0]
        base_radius = 0.0
    elif len(points) == 2:
        center = (points[0] + points[1]) / 2.0
        base_radius = float(np.linalg.norm(points[1] - points[0]) / 2.0)
    else:
        hull = cv2.convexHull(points.astype(np.float32))
        (cx, cz), base_radius = cv2.minEnclosingCircle(hull)
        center = np.array([cx, cz])
    return {"center_x": float(center[0]), "center_z": float(center[1]),
            "radius": float(base_radius * inflation),
            "base_radius": float(base_radius), "inflation": float(inflation)}


def mask_to_world_disk(mask, cam_pos, cam_quat, intr, terrain,
                       d_max=ww.D_MAX, inflation=1.08):
    """SAM 掩膜全部前景像素射线 × 地形，投影点集生成 ×1.08 外接圆。"""
    vs, us = np.nonzero(mask)
    if len(us) == 0:
        return None, {"n_mask_pixels": 0, "n_projected": 0, "n_clipped": 0}
    fx, fy, cx, cy = intr
    dirs = ww.camera_rays_world(us.astype(np.float64), vs.astype(np.float64),
                                cam_quat, fx, fy, cx, cy)
    x, z, clipped = ww.rays_terrain_intersect(
        cam_pos, dirs, terrain, d_max=d_max)
    disk = points_to_world_disk(np.column_stack([x, z]), inflation=inflation)
    diag = {"n_mask_pixels": int(len(us)), "n_projected": int(len(us)),
            "n_clipped": int(clipped.sum())}
    return disk, diag


def evaluate_rasters(pred_detection, pred_risk_aware, gt_raster, grid,
                     target_kind):
    """GT 非空一律记 IoU；混淆帧额外记 pred\\GT，而非任何 pred 都算误报。"""
    out = {}
    for name, pred in (("detection", pred_detection),
                       ("risk_aware", pred_risk_aware)):
        outside = np.logical_and(pred.astype(bool), ~gt_raster.astype(bool))
        rec = {
            "pred_area_m2": grid.area_m2(pred),
            "iou": gate.raster_iou(pred, gt_raster) if gt_raster.any() else None,
            "pred_outside_gt_area_m2": grid.area_m2(outside.astype(np.uint8)),
        }
        if target_kind in ("wet_asphalt", "soft_shadow"):
            rec["confuser_false_alarm"] = bool(outside.any())
        out[name] = rec
    return out


def _atomic_text(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def _atomic_json(path, data):
    _atomic_text(path, json.dumps(data, ensure_ascii=False, indent=2,
                                 allow_nan=False) + "\n")


def _atomic_npz(path, masks, scores):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, masks=masks, scores=scores)
    os.replace(tmp, path)


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _signature(data):
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _load_vlm_cache(frame_dir, signature, image_hash):
    metadata = _read_json(os.path.join(frame_dir, "vlm.json"))
    raw_path = os.path.join(frame_dir, "raw.txt")
    if not metadata or metadata.get("signature") != signature \
            or metadata.get("image_sha256") != image_hash \
            or not os.path.exists(raw_path):
        return None
    try:
        with open(raw_path, "r", encoding="utf-8") as f:
            raw = f.read()
    except OSError:
        return None
    return {"raw": raw, "vlm_latency_s": metadata["vlm_latency_s"]}


def _save_vlm_cache(frame_dir, signature, image_hash, raw, latency):
    _atomic_text(os.path.join(frame_dir, "raw.txt"), raw)
    _atomic_json(os.path.join(frame_dir, "vlm.json"), {
        "signature": signature, "image_sha256": image_hash,
        "vlm_latency_s": latency,
    })


def _load_sam_cache(frame_dir, signature, n_regions, image_shape):
    metadata = _read_json(os.path.join(frame_dir, "sam.json"))
    mask_path = os.path.join(frame_dir, "sam_masks.npz")
    if not metadata or metadata.get("signature") != signature \
            or not os.path.exists(mask_path):
        return None
    try:
        with np.load(mask_path) as data:
            masks = data["masks"].astype(bool)
            scores = data["scores"].astype(float)
    except (OSError, KeyError, ValueError):
        return None
    expected = (n_regions, image_shape[0], image_shape[1])
    if masks.shape != expected or scores.shape != (n_regions,):
        return None
    return {"masks": masks, "scores": scores,
            "sam_latency_s": metadata["sam_latency_s"]}


def process_frame(meta, terrain, mode, auditor, segmenter, args,
                  vlm_signature, method_dir):
    rgb = gate.load_bgr(meta["rgb"])
    gt = cv2.imread(meta["gt"], cv2.IMREAD_COLOR)
    if rgb is None or gt is None:
        raise RuntimeError(f"image load failed: {meta['rgb']} / {meta['gt']}")
    height, width = rgb.shape[:2]
    if (width, height) != (meta["image_width"], meta["image_height"]):
        raise RuntimeError(f"image dimensions differ from metadata: {meta['rgb']}")

    cam_pos = meta["camera_world_position"]
    cam_quat = meta["camera_world_rotation_xyzw"]
    intr = ww.frame_intrinsics(meta)
    grid = gate.eval_window_for(cam_pos, cam_quat, args.eval_range,
                                args.side_factor, args.grid_res)
    t_gt = time.perf_counter()
    gt_raster, gt_area, gt_diag = ww.project_gt_white_to_raster(
        gt, cam_pos, cam_quat, intr, terrain, grid, d_max=args.d_max,
        min_area_m2=args.min_gt_area)
    gt_latency = time.perf_counter() - t_gt

    frame_dir = os.path.join(method_dir, "cache", f"frame_{meta['frame_id']:04d}")
    image_hash = _sha256_file(meta["rgb"])
    cached_vlm = _load_vlm_cache(frame_dir, vlm_signature, image_hash) \
        if args.reuse_cache else None
    if cached_vlm is None:
        auditor.mode = mode
        if auditor.model is None:
            print(f"加载 Qwen: {auditor.model_id}", flush=True)
            auditor.load()
        raw, vlm_latency = auditor.infer(rgb)
        _save_vlm_cache(frame_dir, vlm_signature, image_hash, raw, vlm_latency)
        vlm_from_cache = False
    else:
        raw = cached_vlm["raw"]
        vlm_latency = cached_vlm["vlm_latency_s"]
        vlm_from_cache = True

    parse_error = None
    try:
        parsed = validate_region_output(raw, mode)
    except RegionParseError as exc:
        parsed = {"regions": []}
        parse_error = str(exc)
    regions = parsed["regions"]
    _atomic_json(os.path.join(frame_dir, "regions.json"), {
        "mode": mode, "json_ok": parse_error is None,
        "parse_error": parse_error, "regions": regions,
    })

    sam_signature = _signature({
        "vlm": vlm_signature, "image_sha256": image_hash,
        "sam_model_id": args.sam_model_id, "regions": regions,
    })
    cached_sam = _load_sam_cache(frame_dir, sam_signature, len(regions), rgb.shape) \
        if vlm_from_cache and args.reuse_cache else None
    if cached_sam is None:
        if regions and segmenter.model is None:
            print(f"加载 SAM: {segmenter.model_id}", flush=True)
            segmenter.load()
        masks, scores, sam_latency = segmenter.segment(rgb, regions, mode)
        _atomic_npz(os.path.join(frame_dir, "sam_masks.npz"), masks, scores)
        _atomic_json(os.path.join(frame_dir, "sam.json"), {
            "signature": sam_signature, "sam_latency_s": sam_latency,
            "mask_file": "sam_masks.npz",
        })
        sam_from_cache = False
    else:
        masks = cached_sam["masks"]
        scores = cached_sam["scores"]
        sam_latency = cached_sam["sam_latency_s"]
        sam_from_cache = True

    t_geometry = time.perf_counter()
    region_results = []
    disks = []
    for index, (region, mask, score) in enumerate(zip(regions, masks, scores)):
        disk, diag = mask_to_world_disk(
            mask, cam_pos, cam_quat, intr, terrain, d_max=args.d_max,
            inflation=1.08)
        result = {"region_index": index, **region,
                  "sam_iou_score": float(score), **diag, "disk": disk}
        region_results.append(result)
        if disk is not None:
            disks.append({**disk, "region_index": index,
                          "class": region["class"], "r": region["risk"],
                          "n_clipped": diag["n_clipped"]})
    risk_disks = [disk for disk in disks if disk["r"] > 0.0]
    pred_detection = ww.world_disks_to_raster(disks, grid)
    pred_risk_aware = ww.world_disks_to_raster(risk_disks, grid)
    metrics = evaluate_rasters(pred_detection, pred_risk_aware, gt_raster,
                               grid, meta["target_kind"])
    geometry_latency = time.perf_counter() - t_geometry

    relative_dir = os.path.relpath(frame_dir, method_dir)
    return {
        "run": meta["run"], "frame_id": meta["frame_id"],
        "rgb": meta["rgb"], "gt": meta["gt"], "method": mode,
        "target_kind": meta["target_kind"],
        "target_object": meta.get("target_object"),
        "vlm_attempted": True, "json_ok": parse_error is None,
        "parse_error": parse_error, "vlm_raw": raw, "regions": regions,
        "raw_path": os.path.join(relative_dir, "raw.txt"),
        "regions_path": os.path.join(relative_dir, "regions.json"),
        "sam_mask_path": os.path.join(relative_dir, "sam_masks.npz"),
        "vlm_from_cache": vlm_from_cache, "sam_from_cache": sam_from_cache,
        "vlm_latency_s": float(vlm_latency), "sam_latency_s": float(sam_latency),
        "model_total_latency_s": float(vlm_latency + sam_latency),
        "geometry_latency_s": float(geometry_latency),
        "total_latency_s": float(vlm_latency + sam_latency + geometry_latency),
        "gt_latency_s": float(gt_latency),
        "gt_area_m2": gt_area, "gt_diag": gt_diag,
        "n_regions_detection": len(regions),
        "n_regions_risk_aware": sum(r["risk"] > 0.0 for r in regions),
        "n_disks_detection": len(disks), "n_disks_risk_aware": len(risk_disks),
        "region_results": region_results,
        "disks_detection": disks, "disks_risk_aware": risk_disks,
        **metrics,
    }


def _percentile(values, q):
    return float(np.percentile(values, q)) if values else None


def summarize(frames, n_boot=2000, seed=0):
    attempts = [f for f in frames if f.get("vlm_attempted")]
    vlm_lat = [f["vlm_latency_s"] for f in attempts
               if f.get("vlm_latency_s") is not None]
    sam_lat = [f["sam_latency_s"] for f in attempts
               if f.get("sam_latency_s") is not None]
    total_lat = [f["total_latency_s"] for f in attempts
                 if f.get("total_latency_s") is not None]
    summary = {
        "n_frames": len(frames), "n_vlm_attempted": len(attempts),
        "json_success_rate": (sum(bool(f.get("json_ok")) for f in attempts)
                              / len(attempts) if attempts else None),
        "vlm_latency_p50_s": _percentile(vlm_lat, 50),
        "vlm_latency_p95_s": _percentile(vlm_lat, 95),
        "sam_latency_p50_s": _percentile(sam_lat, 50),
        "sam_latency_p95_s": _percentile(sam_lat, 95),
        "model_total_latency_p95_s": _percentile(
            [f["model_total_latency_s"] for f in attempts
             if f.get("model_total_latency_s") is not None], 95),
        "total_latency_p50_s": _percentile(total_lat, 50),
        "total_latency_p95_s": _percentile(total_lat, 95),
        "total_latency_definition": "VLM + SAM + prediction terrain projection; excludes GT projection and file I/O",
    }
    for mode in ("detection", "risk_aware"):
        with_gt = [f for f in frames if f.get("gt_area_m2", 0.0) > 0.0]
        ious = [f[mode]["iou"] for f in with_gt
                if f.get(mode, {}).get("iou") is not None]
        mean, lower, upper = gate.bootstrap_ci(ious, n_boot=n_boot, seed=seed)
        confusers = [f for f in frames
                     if f.get("target_kind") in ("wet_asphalt", "soft_shadow")]
        outside = [f[mode]["pred_outside_gt_area_m2"] for f in confusers
                   if f.get(mode, {}).get("pred_outside_gt_area_m2") is not None]
        summary[mode] = {
            "n_gt_nonempty_frames": len(with_gt), "n_iou_frames": len(ious),
            "iou_mean": mean, "iou_median": float(np.median(ious)) if ious else None,
            "iou_ci95_lower": lower, "iou_ci95_upper": upper,
            "iou_ci95_lower_ge_0_4_pass": None if lower is None else lower >= 0.4,
            "pred_area_mean_m2": (float(np.mean([
                f[mode]["pred_area_m2"] for f in frames if f.get(mode)
            ])) if frames else None),
            "n_confuser_frames": len(confusers),
            "n_confuser_with_gt_in_iou": sum(
                f.get("gt_area_m2", 0.0) > 0.0 and
                f.get(mode, {}).get("iou") is not None for f in confusers),
            "confuser_false_alarm_frames": sum(area > 0.0 for area in outside),
            "confuser_pred_outside_gt_area_mean_m2": (
                float(np.mean(outside)) if outside else None),
            "confuser_pred_outside_gt_area_p95_m2": _percentile(outside, 95),
        }
    summary["total_latency_p95_le_2_5_pass"] = (
        None if not total_lat else summary["total_latency_p95_s"] <= 2.5)
    return summary


def run_method(mode, tasks, auditor, segmenter, args):
    auditor.mode = mode
    method_dir = os.path.join(args.out_dir, mode)
    os.makedirs(method_dir, exist_ok=True)
    vlm_signature = _signature({
        "mode": mode, "prompt": PROMPTS[mode], "vlm_model_id": args.model_id,
        "max_new_tokens": args.max_new_tokens, "decoding": "greedy",
    })
    frames = []
    frames_path = os.path.join(method_dir, "w1_frames.jsonl")
    with open(frames_path, "w", encoding="utf-8") as output:
        for index, (meta, terrain) in enumerate(tasks):
            rec = process_frame(meta, terrain, mode, auditor, segmenter, args,
                                vlm_signature, method_dir)
            frames.append(rec)
            output.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()
            det_iou = rec["detection"]["iou"]
            risk_iou = rec["risk_aware"]["iou"]
            print(
                f"[{mode} {index + 1}/{len(tasks)}] frame={meta['frame_id']:04d} "
                f"kind={meta['target_kind']} json={rec['json_ok']} "
                f"regions={rec['n_regions_detection']}/{rec['n_regions_risk_aware']} "
                f"iou={det_iou if det_iou is not None else '-':} / "
                f"{risk_iou if risk_iou is not None else '-':} "
                f"lat={rec['vlm_latency_s']:.2f}+{rec['sam_latency_s']:.2f}s "
                f"cache={rec['vlm_from_cache']}/{rec['sam_from_cache']}",
                flush=True)
    summary = summarize(frames, n_boot=args.bootstrap, seed=args.seed)
    summary["config"] = {
        "method": mode, "data_dir": args.data_dir, "limit": args.limit,
        "prompt": PROMPTS[mode], "prompt_sha256": vlm_signature,
        "vlm_model_id": args.model_id, "sam_model_id": args.sam_model_id,
        "max_new_tokens": args.max_new_tokens, "inflation": 1.08,
        "eval_range": args.eval_range, "side_factor": args.side_factor,
        "grid_res": args.grid_res, "d_max": args.d_max,
        "min_gt_area_m2": args.min_gt_area, "bootstrap": n_boot_or(args.bootstrap),
        "seed": args.seed,
    }
    summary_path = os.path.join(method_dir, "w1_summary.json")
    _atomic_json(summary_path, summary)
    print(f"\n===== W1 {mode} summary =====")
    print(json.dumps({k: v for k, v in summary.items() if k != "config"},
                     ensure_ascii=False, indent=2))
    print(f"逐帧: {frames_path}\n汇总: {summary_path}", flush=True)
    return summary


def n_boot_or(value):
    return int(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "csra_w1_regions"))
    parser.add_argument("--method", choices=("A", "B", "both"), default="both")
    parser.add_argument("--limit", type=int, default=0, help="0 = all frames")
    parser.add_argument("--model-id", default=MODEL_ID_DEFAULT)
    parser.add_argument("--sam-model-id", default=SAM_MODEL_ID_DEFAULT)
    parser.add_argument("--max-new-tokens", type=int, default=REGION_MAX_NEW_TOKENS)
    parser.add_argument("--no-reuse-cache", dest="reuse_cache", action="store_false")
    parser.set_defaults(reuse_cache=True)
    parser.add_argument("--eval-range", type=float, default=20.0)
    parser.add_argument("--side-factor", type=float, default=1.2)
    parser.add_argument("--d-max", type=float, default=ww.D_MAX)
    parser.add_argument("--grid-res", type=float, default=gate.GRID_RES)
    parser.add_argument("--min-gt-area", type=float, default=gate.MIN_GT_AREA_M2)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    tasks = gate.collect_w1_tasks(args.data_dir)
    if args.limit > 0:
        tasks = tasks[:args.limit]
    if not tasks:
        print("无 W1Capture 数据。", file=sys.stderr)
        return 1
    print(f"发现 {len(tasks)} 帧；方法: {args.method}；缓存: {args.reuse_cache}")
    os.makedirs(args.out_dir, exist_ok=True)
    auditor = RegionAuditor(model_id=args.model_id,
                            max_new_tokens=args.max_new_tokens)
    segmenter = SamSegmenter(model_id=args.sam_model_id)
    methods = ("A", "B") if args.method == "both" else (args.method,)
    for mode in methods:
        run_method(mode, tasks, auditor, segmenter, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
