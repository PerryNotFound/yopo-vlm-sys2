#!/usr/bin/env python3
"""w1_gate.py — CSRA W1 门禁：方案 C 离线批量评测（VLM 网格 → 地面圆盘 vs GT 投影 IoU）

对应 CSRA-handoff-v3 §4 W1 / W2b 门禁（F9 的 IoU 定义）：
- 离线批量跑 Qwen3-VL-4B（方案 C 两问制 prompt，与线上 vlm_auditor 共用
  vlm_common，保证离线评测与线上部署同一 prompt/解析）；
- 风险网格 → mask_to_disk 地面圆盘（r > risk_threshold，默认 >0 即全部风险格）；
- GT：语义掩膜危险类像素用**同一相机内参**做射线-地面求交，投到地面；
- 统一 XY 栅格上计算「圆盘并集 vs GT 区域并集」IoU，GT < 0.5 m² 碎片过滤（F9）；
- 同时报告 8×8 网格的 GT 引导贪心选格 IoU（历史字段 `iou_quant_ub`）：
  这是可实现参考值，不是严格数学上限，也不参与门禁判定；
- 汇总：均值/中位 IoU、按帧 bootstrap 95% CI 下界（门禁：CI 下界 ≥ 0.4）、
  VLM generate 延迟 p95（门禁：≤ 2.5 s）、JSON 成功率；
- RGB/GT 独立渲染完整性检查（handoff §1.3：类别色不得渗入 RGB）：
  render_integrity_check() 统计 RGB 中精确命中语义类别色的像素占比。

输入目录约定（兼容 ImageSampler / TrainingData 与 build_semantic_dataset 输出）：
    <data_dir>/Scene_*/Textures/rgb_<n>.png|jpg|exr   （也兼容 rgb<n>）
    <data_dir>/Scene_*/Textures/seg_<n>.png           （类别色掩膜，蓝=水/黄=沙/棕=泥）
    <data_dir>/Scene_*/Textures/cls_<n>.png           （可选：0-3 类别索引图，直接作 GT）
    <data_dir>/Scene_*/data.toml                      （可选：位姿，仅记录不进 IoU）
    也接受扁平目录（直接含 rgb_*/seg_* 文件）。
    注意：IoU 在 body 系地面计算，不需要位姿；data.toml 位姿只做记录。

环境：/home/admin0/YOPO-Rally-Whole/YOPO-Rally/.venv/bin/python
依赖：torch/transformers/bitsandbytes/cv2/numpy（无 shapely、无 SAM）。

用法：
    # 完整跑（加载 VLM，40 帧）
    python csra/w1_gate.py --data-dir <TrainingData> --out-dir data/csra_w1 --limit 40
    # 只测几何/GT 管线（不加载模型）
    python csra/w1_gate.py --data-dir <TrainingData> --no-vlm
    # 复用上一轮 VLM 原始输出（不重跑模型）
    python csra/w1_gate.py --data-dir <TrainingData> --vlm-cache data/csra_w1/w1_frames.jsonl
"""

import argparse
import glob
import json
import math
import os
import re
import sys

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")  # 须在 import cv2 前

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mask_to_disk as m2d

# ==================== GT 语义类别（与 data/build_semantic_dataset.py 一致） ====================
# 逻辑复制自 data/build_semantic_dataset.py（该文件是脚本不可 import），
# 类别色与容差改动时必须同步。
SEM_COLORS = {
    1: (0, 0, 255),      # 水面 蓝
    2: (255, 255, 0),    # 沙地 黄
    3: (140, 69, 18),    # 泥地 棕
}
SEG_TOL = 45  # 颜色容差（L1 距离，与 build_semantic_dataset 一致）

# ==================== 栅格默认配置（body 系：x 前 y 左） ====================
GRID_RES = 0.05           # m/格
X_RANGE = (0.0, 12.0)     # 前方 12 m
Y_RANGE = (-6.0, 6.0)     # 左右各 6 m
MIN_GT_AREA_M2 = 0.5      # F9：忽略 < 0.5 m² 的 GT 碎片

# 门禁阈值（handoff §4 W1/W2b；延迟门 2.5 s = 0.5·Δ_phys(5 m, 1 m/s)）
IOU_GATE = 0.4
P95_GATE_S = 2.5


class RasterGrid:
    """body 系 XY 栅格：raster[iy, ix]，y 左为正。"""

    def __init__(self, x_range=X_RANGE, y_range=Y_RANGE, res=GRID_RES):
        self.x_min, self.x_max = x_range
        self.y_min, self.y_max = y_range
        self.res = res
        self.nx = int(round((self.x_max - self.x_min) / res))
        self.ny = int(round((self.y_max - self.y_min) / res))

    def empty(self):
        return np.zeros((self.ny, self.nx), dtype=np.uint8)

    def to_cell(self, x, y):
        """body 坐标 → (ix, iy)（不裁剪，调用方判断是否在界内）。"""
        return int((x - self.x_min) / self.res), int((y - self.y_min) / self.res)

    def to_cv(self, x, y):
        """body 坐标 → cv2 绘图坐标 (col, row)。"""
        ix, iy = self.to_cell(x, y)
        return ix, iy

    def area_m2(self, raster):
        return float(raster.sum()) * self.res * self.res


# ==================== 帧发现与加载 ====================

def find_frame_pairs(data_dir):
    """扫描 data_dir，返回 [{scene, frame, rgb, seg}]，按 (scene, int(frame)) 排序。

    rgb: rgb_<n>.png/jpg/exr（或 rgb<n>）；GT: seg_<n>.png（颜色掩膜）或
    cls_<n>.png（类别索引图，优先 seg）。无配对 GT 的 rgb 跳过。
    """
    tex_dirs = sorted(glob.glob(os.path.join(data_dir, "Scene_*", "Textures")))
    if not tex_dirs and os.path.isdir(data_dir):
        tex_dirs = [data_dir]  # 扁平目录兜底
    pairs = []
    for tex in tex_dirs:
        scene = os.path.basename(os.path.dirname(tex)) \
            if os.path.basename(tex) == "Textures" else os.path.basename(tex)
        rgb_map, gt_map = {}, {}
        for p in glob.glob(os.path.join(tex, "*")):
            name = os.path.basename(p)
            m = re.match(r"rgb_?(\d+)\.(png|jpg|jpeg|exr)$", name, re.IGNORECASE)
            if m:
                rgb_map[m.group(1)] = p
                continue
            m = re.match(r"(seg|cls)_?(\d+)\.png$", name, re.IGNORECASE)
            if m and m.group(1).lower() == "seg":
                gt_map[m.group(2)] = p
            elif m and m.group(1).lower() == "cls" and m.group(2) not in gt_map:
                gt_map[m.group(2)] = p  # seg 优先，cls 兜底
        for n, rgb_p in rgb_map.items():
            if n in gt_map:
                pairs.append({"scene": scene, "frame": n,
                              "rgb": rgb_p, "seg": gt_map[n]})
    pairs.sort(key=lambda d: (d["scene"], int(d["frame"])))
    return pairs


def load_bgr(path):
    """读 png/jpg/exr 为 BGR uint8。exr 按线性 [0,1] 截断转 8bit
    （假设：Unity EncodeToEXR 输出的是未 tonemap 的线性色，仅作兼容兜底，
    正式采集建议 RGB 用 PNG）。"""
    if path.lower().endswith(".exr"):
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        img = img[:, :, :3] if img.ndim == 3 else img
        return (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
    return cv2.imread(path, cv2.IMREAD_COLOR)


def seg_to_class(seg_bgr):
    """颜色掩膜 → 类别索引图（0=地面/背景, 1=水, 2=沙, 3=泥）。
    逻辑与 data/build_semantic_dataset.py 的 seg_to_class 一致（L1≤TOL）。"""
    cls = np.zeros(seg_bgr.shape[:2], dtype=np.uint8)
    rgb = seg_bgr[:, :, ::-1].astype(int)  # cv2 读入是 BGR
    for c, ref in SEM_COLORS.items():
        dist = np.abs(rgb - np.array(ref)).sum(axis=2)
        cls[dist <= SEG_TOL] = c
    return cls


def load_gt_classmap(path):
    """seg（颜色掩膜）→ 类别图；cls_*.png（单通道索引）直接读取。"""
    if re.match(r"cls_?\d+\.png$", os.path.basename(path), re.IGNORECASE):
        return cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.uint8)
    seg = cv2.imread(path, cv2.IMREAD_COLOR)
    return seg_to_class(seg) if seg is not None else None


def parse_data_toml(toml_path):
    """简易解析 data.toml → {文件名: {"pos": (x, y), "yaw_deg": yaw}}。

    位姿只用于记录，不参与 IoU（IoU 在 body 系算）。Python 3.10 无 tomllib，
    用正则兜底；字段缺了返回空 dict，不报错。
    """
    try:
        with open(toml_path, "r", encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return {}
    out = {}
    blocks = re.split(r"\[\[dataArray\]\]", text)[1:]
    for b in blocks:
        m_files = re.search(r"imageFileNameList\s*=\s*\[(.*?)\]", b, re.DOTALL)
        m_pos = re.search(r"posStart\s*=\s*\[([^\]]*)\]", b)
        m_yaw = re.search(r"yawStart\s*=\s*([\d.eE+-]+)", b)
        if not m_files:
            continue
        files = re.findall(r'"([^"]+)"', m_files.group(1))
        pos = tuple(float(v) for v in m_pos.group(1).split(",") if v.strip()) \
            if m_pos else None
        yaw = float(m_yaw.group(1)) if m_yaw else None
        for fn in files:
            out[fn] = {"pos": pos, "yaw_deg": yaw}
    return out


# ==================== GT 地面投影与栅格化 ====================

def project_gt_to_raster(cls_map, gt_classes, grid, intrinsics=None,
                         min_area_m2=MIN_GT_AREA_M2):
    """GT 危险类像素 → body 系地面栅格并集。

    与 mask_to_disk 用**同一相机内参**做射线-平地求交（不依赖深度图）：
    逐图像行取危险像素的连续 run，投影 run 两端点到地面画粗线，
    线宽按该行地面采样间距自适应（相邻行间距 dt/dv = cam_z·fy/(v−cy)²），
    保证远处像素间距拉大时区域仍连续。最后连通域过滤 < min_area_m2 碎片（F9）。

    返回 (raster uint8, area_m2)。
    """
    fx, fy, cx, cy = intrinsics or m2d.camera_intrinsics(
        cls_map.shape[1], cls_map.shape[0])
    h, w = cls_map.shape
    mask = np.isin(cls_map, list(gt_classes))
    raster = grid.empty()
    cam_z = m2d.CAM_Z
    cam_x = m2d.CAM_X

    for v in range(int(cy) + 1, h):          # 地平线以下才有地面交点
        row = mask[v]
        if not row.any():
            continue
        t = cam_z * fy / (v - cy)            # 该行地面距离（平地解析解）
        x = cam_x + t
        if x < grid.x_min or x >= grid.x_max:
            continue
        # 相邻行地面间距（像素行 → 米），换算成栅格线宽
        spacing = cam_z * fy / ((v - cy) ** 2)
        thickness = max(1, int(math.ceil(spacing / grid.res)))
        # 连续 run 提取
        idx = np.flatnonzero(row)
        breaks = np.flatnonzero(np.diff(idx) > 1)
        starts = np.concatenate(([0], breaks + 1))
        ends = np.concatenate((breaks, [len(idx) - 1]))
        for s, e in zip(starts, ends):
            u0, u1 = idx[s], idx[e] + 1      # 右端取像素边缘
            y0 = -t * (u0 - cx) / fx
            y1 = -t * (u1 - cx) / fx
            p0 = grid.to_cv(x, y0)
            p1 = grid.to_cv(x, y1)
            if (max(p0[0], p1[0]) < 0 or min(p0[0], p1[0]) >= grid.nx
                    or p0[1] < 0 and p1[1] < 0
                    or p0[1] >= grid.ny and p1[1] >= grid.ny):
                continue
            cv2.line(raster, p0, p1, 1, thickness,
                     lineType=cv2.LINE_8, shift=0)

    if not raster.any():
        return raster, 0.0
    # 碎片过滤（F9）：连通域面积 < min_area_m2 的删掉
    n, labels, stats, _ = cv2.connectedComponentsWithStats(raster, connectivity=8)
    keep_ids = [i for i in range(1, n)
                if stats[i, cv2.CC_STAT_AREA] * grid.res ** 2 >= min_area_m2]
    if not keep_ids:
        return grid.empty(), 0.0
    raster = np.isin(labels, keep_ids).astype(np.uint8)
    return raster, grid.area_m2(raster)


def disks_to_raster(disks, grid):
    """SRA 圆盘并集栅格化（cv2 填充圆）。"""
    raster = grid.empty()
    for d in disks:
        c = grid.to_cv(d["center_x"], d["center_y"])
        rad = int(round(d["radius"] / grid.res))
        cv2.circle(raster, c, rad, 1, thickness=-1, lineType=cv2.LINE_8)
    return raster


def quads_to_raster(quads, grid):
    """地面四边形并集栅格化（cv2 填充凸多边形）。"""
    raster = grid.empty()
    for quad in quads:
        pts = np.array([grid.to_cv(x, y) for x, y in quad],
                       dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillConvexPoly(raster, pts, 1, lineType=cv2.LINE_8)
    return raster


def raster_iou(a, b):
    """栅格 IoU；并集为空返回 None（由调用方决定如何记账）。"""
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return None
    return inter / union


def quantized_iou_upper_bound(gt_raster, grid, intrinsics=None,
                              cell_quad_fn=None):
    """GT 引导的贪心选格 IoU（历史字段名保留为 upper_bound）。

    候选格 = 地面四边形与 GT 相交的格；在候选格中贪心加入边际 IoU
    最大的格，不再提升即停。结果是可实现参考值、真实最优值的下界估计，
    **不是严格上限，也不是网格表示的必然天花板**，不参与门禁判定。
    不能简单取“全部相交格”：贴地平线的截断大格会撑爆并集面积。

    cell_quad_fn(row, col) -> [(x, y)×4]：格地面四边形函数，默认
    mask_to_disk 的 body 系版本；W1Capture 世界系管线传 w1_world 的版本。

    返回 (iou_ub, n_cells_selected)；GT 为空返回 (None, 0)。
    """
    if cell_quad_fn is None:
        cell_quad_fn = lambda r, c: m2d.grid_cell_ground_quad(r, c)  # noqa: E731
    if not gt_raster.any():
        return None, 0
    candidates = []
    for row in range(m2d.GRID_ROWS):
        for col in range(m2d.GRID_COLS):
            q_raster = quads_to_raster([cell_quad_fn(row, col)], grid)
            if np.logical_and(q_raster, gt_raster).any():
                candidates.append(q_raster)
    if not candidates:
        return 0.0, 0
    current = grid.empty()
    current_iou = 0.0
    n_sel = 0
    remaining = list(candidates)
    while remaining:
        best_i, best_iou = -1, current_iou
        for i, q in enumerate(remaining):
            iou = raster_iou(np.logical_or(current, q).astype(np.uint8),
                             gt_raster)
            if iou is not None and iou > best_iou + 1e-12:
                best_i, best_iou = i, iou
        if best_i < 0:
            break
        current = np.logical_or(current, remaining.pop(best_i)).astype(np.uint8)
        current_iou = best_iou
        n_sel += 1
    return current_iou, n_sel


# ==================== RGB/GT 独立渲染完整性检查 ====================

def render_integrity_check(rgb_bgr, tol=SEG_TOL):
    """RGB 中混入语义类别色的像素占比（handoff §1.3 数据完整性检查）。

    返回 {cls_id: {"exact": frac, "tol": frac}}。类别色是纯色调制色
    （(0,0,255) 等），真实渲染的 RGB 几乎不可能出现**精确**命中；
    exact 占比显著 > 0 即提示 RGB/GT 不是两次独立 render pass（污染）。
    """
    out = {}
    rgb = rgb_bgr[:, :, ::-1].astype(int)
    total = rgb.shape[0] * rgb.shape[1]
    for c, ref in SEM_COLORS.items():
        dist = np.abs(rgb - np.array(ref)).sum(axis=2)
        out[c] = {"exact": float((dist == 0).sum()) / total,
                  "tol": float((dist <= tol).sum()) / total}
    return out


# ==================== 统计 ====================

def bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=0):
    """按帧 bootstrap：对均值做 percentile CI。返回 (mean, lower, upper)。

    门禁用的是 CI 下界（handoff §4 W2b：IoU ≥ 0.4 取 CI 下界）。
    """
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return None, None, None
    mean = float(values.mean())
    if len(values) == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    boot_means = values[idx].mean(axis=1)
    lower = float(np.percentile(boot_means, 100 * alpha))
    upper = float(np.percentile(boot_means, 100 * (1 - alpha)))
    return mean, lower, upper


def summarize(frames, n_boot=2000, seed=0,
              iou_gate=IOU_GATE, p95_gate=P95_GATE_S,
              confuser_alarm_area=0.5):
    """逐帧记录 → summary dict（含门禁判定）。

    W1Capture 格式的记账规则（handoff §2.1 S3 混淆集 / F9，修正版）：
    - 所有 GT 非空帧（target_kind=water 的正样本 + 背景有真水的 confuser）
      都进 IoU 均值/bootstrap/门禁（confuser 标 confuser_positive 区分）；
    - confuser 误报 = excess_area_m2（pred \ GT）> confuser_alarm_area
      （默认 0.5 m²）；正确检测背景 GT 水不算误报；同时报告 mean excess；
    - 空-空（water 但 GT 投影为空且 pred 也为空）不计入 IoU 均值。
    """
    ious = [f["iou"] for f in frames if f.get("iou") is not None]
    iou_ubs = [f["iou_quant_ub"] for f in frames
               if f.get("iou_quant_ub") is not None]
    lat = [f["latency_s"] for f in frames if f.get("latency_s") is not None]
    attempts = [f for f in frames if f.get("vlm_attempted")]
    json_ok = [f for f in attempts if f.get("json_ok")]

    mean_iou, lo, hi = bootstrap_ci(ious, n_boot=n_boot, seed=seed)
    p95 = float(np.percentile(lat, 95)) if lat else None
    p50 = float(np.percentile(lat, 50)) if lat else None

    max_exact = max(
        (max(v["exact"] for v in f["integrity"].values())
         for f in frames if f.get("integrity")),
        default=0.0,
    )
    # W1Capture：metadata 自带的 RGB 纯黑/纯白占比（GT pass 泄漏检测）
    black_fr = [f["rgb_pure_black_fraction"] for f in frames
                if f.get("rgb_pure_black_fraction") is not None]
    white_fr = [f["rgb_pure_white_fraction"] for f in frames
                if f.get("rgb_pure_white_fraction") is not None]

    confusers = [f for f in frames
                 if f.get("target_kind") in ("wet_asphalt", "soft_shadow")]
    conf_excess = [f.get("excess_area_m2", 0.0) for f in confusers]

    summary = {
        "n_frames": len(frames),
        "n_vlm_attempted": len(attempts),
        "json_success_rate": (len(json_ok) / len(attempts)
                              if attempts else None),
        "latency_p50_s": p50,
        "latency_p95_s": p95,
        "gate_latency_p95_le": p95_gate,
        "gate_latency_pass": (None if p95 is None else p95 <= p95_gate),
        "n_iou_frames": len(ious),
        "iou_mean": mean_iou,
        "iou_median": (float(np.median(ious)) if ious else None),
        "iou_ci95_lower": lo,
        "iou_ci95_upper": hi,
        "gate_iou_ci_lower_ge": iou_gate,
        "gate_iou_pass": (lo is not None and lo >= iou_gate),
        "iou_quant_ub_mean": (float(np.mean(iou_ubs)) if iou_ubs else None),
        "false_alarm_frames": sum(1 for f in frames
                                  if f.get("gt_area_m2", 0.0) == 0.0
                                  and f.get("pred_area_m2", 0.0) > 0.0),
        "both_empty_frames": sum(1 for f in frames
                                 if f.get("gt_area_m2", 0.0) == 0.0
                                 and f.get("pred_area_m2", 0.0) == 0.0),
        "integrity_max_exact_fraction": max_exact,
        "n_confuser_frames": len(confusers),
        "confuser_false_alarm_frames": sum(
            1 for a in conf_excess if a > confuser_alarm_area),
        "confuser_alarm_area_threshold_m2": confuser_alarm_area,
        "confuser_excess_area_mean_m2": (float(np.mean(conf_excess))
                                         if conf_excess else None),
        "n_confuser_positive_frames": sum(
            1 for f in confusers if f.get("sample_role") == "confuser_positive"),
        "frames_with_horizon_cells": sum(
            1 for f in frames if f.get("horizon_cells")),
        "total_horizon_cells": sum(
            len(f.get("horizon_cells") or []) for f in frames),
        "gt_clipped_fraction_max": max(
            (f.get("gt_diag", {}).get("clipped_fraction", 0.0)
             for f in frames), default=0.0),
        "rgb_pure_black_fraction_max": (max(black_fr) if black_fr else None),
        "rgb_pure_white_fraction_max": (max(white_fr) if white_fr else None),
    }
    # 门禁总判：有 VLM 结果才判延迟门，有 IoU 帧才判 IoU 门
    gates = []
    if lat:
        gates.append(summary["gate_latency_pass"])
    if ious:
        gates.append(summary["gate_iou_pass"])
    summary["gate_pass"] = all(gates) if gates else None
    return summary


# ==================== 主流程 ====================

def process_frame(pair, grid, gt_classes, risk_threshold, intrinsics,
                  auditor=None, vlm_cache=None, pose_map=None,
                  min_gt_area=MIN_GT_AREA_M2):
    """单帧全流程：读图 → (VLM) → 圆盘 → GT 投影 → IoU。返回逐帧记录。"""
    rec = dict(pair)
    rec["vlm_attempted"] = False
    rec["json_ok"] = None
    rec["latency_s"] = None
    rec["risk_threshold"] = risk_threshold

    if pose_map is not None:
        base = os.path.basename(pair["rgb"])
        rec["pose"] = pose_map.get(base)

    rgb = load_bgr(pair["rgb"])
    if rgb is None:
        rec["error"] = "rgb_load_failed"
        return rec
    rec["integrity"] = render_integrity_check(rgb)

    # ---------- VLM → 风险网格 → 圆盘 ----------
    grid_risk = None
    raw = None
    if vlm_cache is not None and pair["rgb"] in vlm_cache:
        entry = vlm_cache[pair["rgb"]]
        if isinstance(entry, str):
            raw = entry
        else:
            raw = entry["vlm_raw"]
            rec["latency_s"] = entry.get("latency_s")
        rec["vlm_attempted"] = True
        rec["vlm_from_cache"] = True
    elif auditor is not None:
        raw, rec["latency_s"] = auditor.infer(rgb)
        rec["vlm_attempted"] = True
        rec["vlm_from_cache"] = False
    if rec["vlm_attempted"]:
        rec["vlm_raw"] = raw
        parsed = parse_grid_output_safe(raw)
        rec["json_ok"] = parsed is not None
        if parsed is not None:
            grid_risk = parsed["grid"]
            rec["confidence"] = parsed["confidence"]
            rec["n_open_flags"] = len(parsed["open_flags"])

    disks = []
    if grid_risk is not None:
        disks = m2d.grid_to_disks(grid_risk)
        disks = [d for d in disks if d["r"] > risk_threshold]
    rec["n_disks"] = len(disks)
    rec["disks"] = disks

    # ---------- GT 投影与 IoU ----------
    cls_map = load_gt_classmap(pair["seg"])
    if cls_map is None:
        rec["error"] = "gt_load_failed"
        return rec
    gt_raster, gt_area = project_gt_to_raster(
        cls_map, gt_classes, grid, intrinsics, min_area_m2=min_gt_area)
    rec["gt_area_m2"] = gt_area
    pred_raster = disks_to_raster(disks, grid)
    rec["pred_area_m2"] = grid.area_m2(pred_raster)

    # F9 约定：GT 空（过滤后）的帧不计 IoU——pred 也空记 both_empty，
    # pred 非空记 false_alarm（在 summary 里单列，不稀释定位指标）
    if gt_area == 0.0:
        rec["iou"] = None
        rec["iou_quant_ub"] = None
    else:
        rec["iou"] = raster_iou(pred_raster, gt_raster)
        rec["iou_quant_ub"], rec["quant_cells_sel"] = \
            quantized_iou_upper_bound(gt_raster, grid, intrinsics)
    return rec


def parse_grid_output_safe(raw):
    """延迟 import vlm_common（无 torch 的环境也能用本文件的几何/统计函数）。"""
    if raw is None:
        return None
    from vlm_common import parse_grid_output
    return parse_grid_output(raw)


# ==================== W1Capture 真实采集格式（世界系管线） ====================

def process_frame_w1(meta, terrain, risk_threshold, auditor=None,
                     vlm_cache=None, min_gt_area=MIN_GT_AREA_M2,
                     eval_range=20.0, d_max=30.0, side_factor=1.2,
                     grid_res=GRID_RES):
    """W1Capture 单帧全流程（Unity world XZ 系）。

    与 legacy process_frame 的差别：用 metadata 的实际内参（逐帧 vfov/hfov）
    与外参（世界位置 + 四元数）、terrain_height.f32 双线性高度场做射线
    求交；圆盘与 GT 都在 Unity world XZ 平面生成，不再用默认 70°/平地。

    sample_role 记账：
        positive          —— target_kind=water 且 GT 非空（进 IoU 统计）；
        confuser_positive —— wet_asphalt/soft_shadow 且 GT 非空（背景有
                             真水，同样进 IoU 统计，role 标注以区分）；
        confuser          —— wet_asphalt/soft_shadow 且 GT 为空；
        empty             —— water 但 GT 投影为空（空-空不计入 IoU 均值）。
    confuser 帧另记 excess_area_m2 = pred \ GT 面积（误报定义）。
    """
    import w1_world as ww

    rec = {
        "run": meta["run"], "frame_id": meta["frame_id"],
        "rgb": meta["rgb"], "gt": meta["gt"],
        "target_kind": meta["target_kind"],
        "target_object": meta.get("target_object"),
        "camera_world_position": meta["camera_world_position"],
        "robot_world_position": meta["robot_world_position"],
        "robot_ros_yaw_deg": meta.get("robot_ros_yaw_deg"),
        "gt_hazard_pixels": meta.get("gt_hazard_pixels"),
        "rgb_pure_black_fraction": meta.get("rgb_pure_black_fraction"),
        "rgb_pure_white_fraction": meta.get("rgb_pure_white_fraction"),
        "vlm_attempted": False, "json_ok": None, "latency_s": None,
        "risk_threshold": risk_threshold, "format": "w1capture",
    }

    rgb = load_bgr(meta["rgb"])
    gt = cv2.imread(meta["gt"], cv2.IMREAD_COLOR)
    if rgb is None or gt is None:
        rec["error"] = "image_load_failed"
        return rec

    cam_pos = meta["camera_world_position"]
    cam_quat = meta["camera_world_rotation_xyzw"]
    intr = ww.frame_intrinsics(meta)
    rec["intrinsics_fxfy"] = [intr[0], intr[1]]
    grid = eval_window_for(cam_pos, cam_quat, eval_range, side_factor,
                           grid_res)

    # ---------- GT 白像素 → 世界 XZ ----------
    gt_raster, gt_area, gt_diag = ww.project_gt_white_to_raster(
        gt, cam_pos, cam_quat, intr, terrain, grid,
        d_max=d_max, min_area_m2=min_gt_area)
    rec["gt_area_m2"] = gt_area
    rec["gt_diag"] = gt_diag

    # ---------- VLM → 世界系圆盘 ----------
    raw = None
    if vlm_cache is not None and meta["rgb"] in vlm_cache:
        entry = vlm_cache[meta["rgb"]]
        if isinstance(entry, str):
            raw = entry
        else:
            raw = entry["vlm_raw"]
            rec["latency_s"] = entry.get("latency_s")
        rec["vlm_attempted"] = True
        rec["vlm_from_cache"] = True
    elif auditor is not None:
        raw, rec["latency_s"] = auditor.infer(rgb)
        rec["vlm_attempted"] = True
        rec["vlm_from_cache"] = False
    disks, horizon_cells = [], []
    if rec["vlm_attempted"]:
        rec["vlm_raw"] = raw
        parsed = parse_grid_output_safe(raw)
        rec["json_ok"] = parsed is not None
        if parsed is not None:
            rec["confidence"] = parsed["confidence"]
            rec["n_open_flags"] = len(parsed["open_flags"])
            disks, horizon_cells = ww.grid_to_world_disks(
                parsed["grid"], cam_pos, cam_quat, intr, terrain,
                img_w=meta["image_width"], img_h=meta["image_height"],
                d_max=d_max, risk_threshold=risk_threshold)
    rec["n_disks"] = len(disks)
    rec["disks"] = disks
    rec["horizon_cells"] = horizon_cells
    pred_raster = ww.world_disks_to_raster(disks, grid)
    rec["pred_area_m2"] = grid.area_m2(pred_raster)

    # ---------- sample_role、IoU 与混淆帧 excess ----------
    # 记账规则（修正版）：wet_asphalt/soft_shadow 帧背景常有 GT 真水，
    # 不能把任何 pred 都当误报——
    #   · 所有 GT 非空帧（含 confuser）都计算 IoU 并进入均值/bootstrap/门禁，
    #     sample_role 标 confuser_positive 以区分；
    #   · confuser 误报 = pred \ GT 面积（excess_area_m2，评测栅格上计算）：
    #     正确检测背景 GT 水不算误报；GT 空的 confuser 若 pred 非空则全是 excess。
    kind = meta["target_kind"]
    is_confuser = kind in ("wet_asphalt", "soft_shadow")
    if gt_area == 0.0:
        rec["sample_role"] = "confuser" if is_confuser else "empty"
        rec["iou"] = None
        rec["iou_quant_ub"] = None
    else:
        rec["sample_role"] = "confuser_positive" if is_confuser else "positive"
        rec["iou"] = raster_iou(pred_raster, gt_raster)
        quad_fn = lambda r, c: ww.world_cell_ground_quad(  # noqa: E731
            r, c, cam_pos, cam_quat, intr, terrain,
            img_w=meta["image_width"], img_h=meta["image_height"],
            d_max=d_max)
        rec["iou_quant_ub"], rec["quant_cells_sel"] = \
            quantized_iou_upper_bound(gt_raster, grid, cell_quad_fn=quad_fn)
    if is_confuser:
        excess = np.logical_and(pred_raster,
                                np.logical_not(gt_raster)).astype(np.uint8)
        rec["excess_area_m2"] = grid.area_m2(excess)
    return rec


def eval_window_for(cam_pos, cam_quat, eval_range, side_factor, grid_res):
    """w1_world.eval_window 的本地包装（隔离 RasterGrid 循环 import）。"""
    import math as _math
    import w1_world as ww

    fwd = ww.quat_rotate(cam_quat, np.array([0.0, 0.0, 1.0]))
    fx_, fz_ = float(fwd[0]), float(fwd[2])
    n = _math.hypot(fx_, fz_)
    if n < 1e-9:
        fx_, fz_, n = 0.0, 1.0, 1.0
    fx_, fz_ = fx_ / n, fz_ / n
    side = eval_range * side_factor
    cx = cam_pos[0] + fx_ * eval_range * 0.5
    cz = cam_pos[2] + fz_ * eval_range * 0.5
    return RasterGrid(x_range=(cx - side / 2, cx + side / 2),
                      y_range=(cz - side / 2, cz + side / 2), res=grid_res)


def collect_w1_tasks(data_dir):
    """W1Capture 数据集 → [(meta, terrain), ...]（terrain 按 run 共享）。"""
    import w1_world as ww

    tasks = []
    for run_dir in ww.find_w1_runs(data_dir):
        terrain = ww.TerrainHeightField.load(run_dir)
        for meta in ww.load_run_metadata(run_dir):
            tasks.append((meta, terrain))
    return tasks


def load_vlm_cache(path):
    """从上一轮 w1_frames.jsonl 复用 VLM 结果：
    {rgb_path: {"vlm_raw": raw_text, "latency_s": float|None}}。

    latency_s 一并恢复——缓存重算不该丢掉原推理延迟（否则 summary 的
    p95 门变 null）。旧缓存没有 latency_s 字段时补 None（向后兼容）。
    """
    cache = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("vlm_raw") and rec.get("rgb"):
                cache[rec["rgb"]] = {
                    "vlm_raw": rec["vlm_raw"],
                    "latency_s": rec.get("latency_s"),
                }
    return cache


def main():
    ap = argparse.ArgumentParser(description="CSRA W1 门禁（方案 C 离线批量评测）")
    ap.add_argument("--data-dir", required=True,
                    help="TrainingData 根目录 / W1Data 根目录 / 单个 run_* 目录")
    ap.add_argument("--format", choices=["auto", "w1capture", "legacy"],
                    default="auto",
                    help="auto：检测到 metadata.jsonl 即走 W1Capture 世界系管线")
    ap.add_argument("--out-dir",
                    default=os.path.expanduser(
                        "~/YOPO-Rally-Whole/yopo-vlm-sys2/data/csra_w1"))
    ap.add_argument("--limit", type=int, default=0, help="最多处理帧数（0=全部）")
    ap.add_argument("--risk-threshold", type=float, default=0.0,
                    help="风险格阈值：r > threshold 才生成圆盘（默认 0，全收）")
    ap.add_argument("--gt-classes", default="1",
                    help="[legacy] GT 危险类 id 列表（1=水 2=沙 3=泥），默认只测水")
    ap.add_argument("--eval-range", type=float, default=20.0,
                    help="[w1capture] 评测窗口前方覆盖距离 m（窗口边长=range×side-factor）")
    ap.add_argument("--side-factor", type=float, default=1.2)
    ap.add_argument("--d-max", type=float, default=30.0,
                    help="[w1capture] 上翘射线水平截断距离 m（与 mask_to_disk D_MAX 一致）")
    ap.add_argument("--grid-res", type=float, default=GRID_RES)
    ap.add_argument("--min-gt-area", type=float, default=MIN_GT_AREA_M2,
                    help="GT 碎片过滤阈值 m²（F9，默认 0.5）")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iou-gate", type=float, default=IOU_GATE)
    ap.add_argument("--p95-gate", type=float, default=P95_GATE_S)
    ap.add_argument("--confuser-alarm-area", type=float, default=0.5,
                    help="[w1capture] confuser 误报阈值：excess_area_m2 超过此值记一次误报")
    ap.add_argument("--no-vlm", action="store_true",
                    help="不加载模型，只跑 GT 投影/几何管线（json_ok/latency 为空）")
    ap.add_argument("--vlm-cache", default="",
                    help="上一轮 w1_frames.jsonl 路径，复用 vlm_raw 不重跑模型")
    ap.add_argument("--model-id", default=None)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ---------- 格式检测 ----------
    fmt = args.format
    if fmt == "auto":
        import w1_world as ww
        fmt = "w1capture" if ww.find_w1_runs(args.data_dir) else "legacy"
    print(f"输入格式: {fmt}")

    auditor = None
    vlm_cache = None
    if args.no_vlm:
        print("--no-vlm：跳过模型加载，仅验证几何/GT 管线")
    elif args.vlm_cache:
        vlm_cache = load_vlm_cache(args.vlm_cache)
        print(f"复用 VLM 缓存 {len(vlm_cache)} 条（{args.vlm_cache}）")
    else:
        from vlm_common import GridAuditor, MODEL_ID_DEFAULT
        auditor = GridAuditor(model_id=args.model_id or MODEL_ID_DEFAULT)
        print("加载 VLM ...")
        auditor.load()
        print("VLM 加载完成")

    frames_path = os.path.join(args.out_dir, "w1_frames.jsonl")
    frames = []

    if fmt == "w1capture":
        tasks = collect_w1_tasks(args.data_dir)
        if args.limit > 0:
            tasks = tasks[:args.limit]
        print(f"发现 {len(tasks)} 个 W1Capture 帧")
        if not tasks:
            print("无数据，退出。检查 --data-dir 下是否有 run_*/metadata.jsonl。")
            return 1
        with open(frames_path, "w", encoding="utf-8") as fout:
            for i, (meta, terrain) in enumerate(tasks):
                rec = process_frame_w1(
                    meta, terrain, args.risk_threshold,
                    auditor=auditor, vlm_cache=vlm_cache,
                    min_gt_area=args.min_gt_area,
                    eval_range=args.eval_range, d_max=args.d_max,
                    side_factor=args.side_factor, grid_res=args.grid_res)
                rec["min_gt_area_m2"] = args.min_gt_area
                frames.append(rec)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                iou_s = f"{rec['iou']:.3f}" if rec.get("iou") is not None else "-"
                lat_s = f"{rec['latency_s']:.2f}s" if rec.get("latency_s") else "-"
                print(f"[{i + 1}/{len(tasks)}] {rec['run']}/{rec['frame_id']:04d} "
                      f"{rec['target_kind']} role={rec.get('sample_role')} "
                      f"iou={iou_s} lat={lat_s} disks={rec.get('n_disks')} "
                      f"gt={rec.get('gt_area_m2', 0):.2f}m2 "
                      f"horizon={len(rec.get('horizon_cells') or [])}")
    else:
        pairs = find_frame_pairs(args.data_dir)
        if args.limit > 0:
            pairs = pairs[:args.limit]
        print(f"发现 {len(pairs)} 个 rgb/GT 配对帧")
        if not pairs:
            print("无数据，退出。检查 --data-dir 与文件命名约定（rgb_/seg_/cls_）。")
            return 1

        grid = RasterGrid(res=args.grid_res)
        gt_classes = tuple(int(c) for c in args.gt_classes.split(","))
        intrinsics = None  # 默认 mask_to_disk 内参（vfov 70° 方形像素推算）

        # data.toml 位姿（可选，仅记录）
        pose_maps = {}
        for p in pairs:
            toml = os.path.join(args.data_dir, p["scene"], "data.toml")
            if p["scene"] not in pose_maps:
                pose_maps[p["scene"]] = parse_data_toml(toml) \
                    if os.path.exists(toml) else None

        with open(frames_path, "w", encoding="utf-8") as fout:
            for i, pair in enumerate(pairs):
                rec = process_frame(
                    pair, grid, gt_classes, args.risk_threshold, intrinsics,
                    auditor=auditor, vlm_cache=vlm_cache,
                    pose_map=pose_maps.get(pair["scene"]),
                    min_gt_area=args.min_gt_area,
                )
                rec["min_gt_area_m2"] = args.min_gt_area
                frames.append(rec)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                iou_s = f"{rec['iou']:.3f}" if rec.get("iou") is not None else "-"
                lat_s = f"{rec['latency_s']:.2f}s" if rec.get("latency_s") else "-"
                print(f"[{i + 1}/{len(pairs)}] {pair['scene']}/{pair['frame']} "
                      f"iou={iou_s} lat={lat_s} disks={rec.get('n_disks')} "
                      f"gt={rec.get('gt_area_m2', 0):.2f}m2")

    summary = summarize(frames, n_boot=args.bootstrap, seed=args.seed,
                        iou_gate=args.iou_gate, p95_gate=args.p95_gate)
    summary["config"] = {
        "data_dir": args.data_dir, "format": fmt, "limit": args.limit,
        "risk_threshold": args.risk_threshold,
        "eval_range": args.eval_range, "d_max": args.d_max,
        "side_factor": args.side_factor,
        "grid_res": args.grid_res, "min_gt_area_m2": args.min_gt_area,
        "no_vlm": args.no_vlm, "vlm_cache": args.vlm_cache,
    }
    if fmt == "legacy":
        summary["config"]["gt_classes"] = args.gt_classes
    summary_path = os.path.join(args.out_dir, "w1_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n===== W1 summary =====")
    print(json.dumps({k: v for k, v in summary.items() if k != "config"},
                     ensure_ascii=False, indent=2))
    print(f"逐帧: {frames_path}\n汇总: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
