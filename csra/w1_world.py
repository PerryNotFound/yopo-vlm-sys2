#!/usr/bin/env python3
"""w1_world.py — W1Capture 真实采集格式的世界系几何（纯函数，无 ROS/torch）

适配 YOPO-Sim-Project/Assets/Scripts/W1Capture.cs 的输出：
    W1Data/run_*/frames/rgb_0000.png + gt_0000.png（黑底白色危险区）
    W1Data/run_*/metadata.jsonl（逐帧 Unity 相机位姿四元数 + vfov/hfov +
        target_kind + gt_hazard_pixels + rgb 纯黑/纯白像素比例）
    W1Data/run_*/terrain.json + terrain_height.f32
        （row_major_z_then_x，相对高度米；绝对 Unity 高度 = origin.y + 值）

坐标策略（按任务约定）：**全部投影与 IoU 直接在 Unity world XZ 平面进行**
（Unity：x 右, y 上, z 前），相机位姿直接用 metadata 的世界位置 + 四元数，
不经过 ROS body 系，避免左右手系变换歧义。ROS 侧字段（robot_ros_yaw_deg）
只做记录。

射线上翘（过地平线）截断规则与 mask_to_disk 一致：水平距离 cap 在
D_MAX=30 m。但 cap 产生的巨型圆盘不允许暗中吞掉 IoU：每个含被截断角射线
的格子都记入逐帧记录的 horizon_cells（诊断），圆盘只被评测窗口裁剪、
不删不改，summary 汇总含截断格的帧数。
"""

import json
import math
import os

import cv2
import numpy as np

import mask_to_disk as m2d  # 复用最小外接圆（纯函数）

GT_WHITE_THR = 128   # 与 W1Capture.cs 的 hazard 判定一致（r,g,b 全 >= 128）
D_MAX = m2d.D_MAX    # 30 m，上翘射线水平截断，与旧投影一致
GT_QUAD_SPAN_WARN_M = 3.0  # 单像素投影 quad 跨度超过此值记入诊断（横跨地形剪影）


# ==================== 地形高度场 ====================

class TerrainHeightField:
    """Unity 高度图双线性采样（world XZ → 绝对高度 y）。

    heights: (res_z, res_x) float 数组，行 = z 方向、列 = x 方向
             （row_major_z_then_x），值为相对高度（米）；
    origin/size: Unity 世界原点与尺寸（米），绝对高度 = origin.y + 值。
    界外按边缘钳制（边缘延伸）。
    """

    def __init__(self, heights, origin, size):
        self.h = np.asarray(heights, dtype=np.float64)
        self.ox, self.oy, self.oz = (float(v) for v in origin)
        self.sx, self.sy, self.sz = (float(v) for v in size)
        self.res_z, self.res_x = self.h.shape

    @classmethod
    def load(cls, run_dir):
        with open(os.path.join(run_dir, "terrain.json"), "r") as f:
            meta = json.load(f)
        data = np.fromfile(os.path.join(run_dir, meta["file"]), dtype="<f4")
        heights = data.reshape(meta["height"], meta["width"])
        return cls(heights, meta["origin_unity"], meta["size_unity"])

    @classmethod
    def flat(cls, height=0.0, extent=((-50.0, 50.0), (-50.0, 50.0))):
        """测试用平地：extent = ((x0, x1), (z0, z1))。"""
        (x0, x1), (z0, z1) = extent
        h = np.zeros((2, 2), dtype=np.float64)
        return cls(h, origin=(x0, height, z0),
                   size=(x1 - x0, 0.0, z1 - z0))

    def height_vec(self, x, z):
        """双线性采样（向量化）。x, z 为标量或 ndarray，返回绝对高度。"""
        gx = (np.asarray(x, dtype=np.float64) - self.ox) / self.sx * (self.res_x - 1)
        gz = (np.asarray(z, dtype=np.float64) - self.oz) / self.sz * (self.res_z - 1)
        gx = np.clip(gx, 0.0, self.res_x - 1.0)
        gz = np.clip(gz, 0.0, self.res_z - 1.0)
        x0 = np.minimum(gx.astype(np.int64), self.res_x - 2)
        z0 = np.minimum(gz.astype(np.int64), self.res_z - 2)
        fx = gx - x0
        fz = gz - z0
        h00 = self.h[z0, x0]
        h01 = self.h[z0, x0 + 1]
        h10 = self.h[z0 + 1, x0]
        h11 = self.h[z0 + 1, x0 + 1]
        val = (h00 * (1 - fx) * (1 - fz) + h01 * fx * (1 - fz)
               + h10 * (1 - fx) * fz + h11 * fx * fz)
        return self.oy + val

    def height(self, x, z):
        return float(self.height_vec(x, z))


# ==================== 四元数与相机射线（Unity 世界系） ====================

def quat_rotate(q_xyzw, V):
    """用 Unity 四元数 (x,y,z,w) 旋转向量。V: (3,) 或 (N,3)。

    标准 q⊗v⊗q̄ 代数（坐标系无关）：在 Unity 系内，yaw=θ 绕 +y 旋转
    (0,0,1) 得 (sinθ, 0, cosθ)，与 Quaternion.LookRotation 语义一致。
    """
    qv = np.array(q_xyzw[:3], dtype=np.float64)
    w = float(q_xyzw[3])
    V = np.asarray(V, dtype=np.float64)
    t = 2.0 * np.cross(qv, V)
    return V + w * t + np.cross(qv, t)


def camera_rays_world(u, v, cam_quat, fx, fy, cx, cy):
    """像素 (u, v)（标量或等长数组）→ Unity 世界系射线方向（未归一化）。

    相机局部系：x 右, y 上, z 前（光轴 +z）；图像 v 向下 → 局部 y 取负。
    """
    u = np.atleast_1d(np.asarray(u, dtype=np.float64))
    v = np.atleast_1d(np.asarray(v, dtype=np.float64))
    local = np.stack([(u - cx) / fx, -(v - cy) / fy,
                      np.ones_like(u)], axis=-1)
    return quat_rotate(cam_quat, local)


def rays_terrain_intersect(cam_pos, dirs, terrain, d_max=D_MAX, iters=24):
    """射线 × 地形高度场求**首个**交点（水平步进 bracket + 二分，向量化）。

    旧实现的不动点迭代对近水平射线会发散/跳到错误的根（甚至收敛到 t<0
    的相机后方），真实数据 frame44 已复现：相邻采样点投影距离跳到 100+m。
    现改为：
      1. 沿射线按水平距离 s 步进（步长 = 0.5 × 地形格距，保证不跨过
         单个地形格内的根），找 f(s) = (o.y + t·dy) − h(x,z) 的第一个
         变号区间 [s_lo, s_hi]；
      2. 区间内二分 iters 次取根。
    保证：t ∈ [0, t_cap]（不可能为负、不跳根）、取沿射线的首个交点；
    f(0) ≤ 0（相机在地形里/下）返回 t=0；d.y ≥ 0（上翘过地平线）或
    d_max 内无根 → clipped=True，按水平距离 d_max 截断（语义不变）。

    cam_pos: (3,) Unity 世界相机位置；dirs: (N,3)（无需归一化）。
    返回 (X, Z, clipped)。
    """
    o = np.asarray(cam_pos, dtype=np.float64)
    D = np.atleast_2d(np.asarray(dirs, dtype=np.float64))
    horiz = np.hypot(D[:, 0], D[:, 2])
    t_cap = np.where(horiz > 1e-9, d_max / np.maximum(horiz, 1e-12), d_max)
    down = D[:, 1] < -1e-9
    t = t_cap.copy()
    clipped = ~down

    # --- 近垂直向下射线：x,z 不动，地形高度恒定，解析解 ---
    vert = down & (horiz <= 1e-9)
    if vert.any():
        h0 = terrain.height_vec(o[0], o[2])
        tv = (o[1] - h0) / (-D[vert, 1])
        tv = np.maximum(tv, 0.0)          # 相机在地形下方 → 取 0
        clipped_v = tv > d_max
        t[vert] = np.minimum(tv, d_max)
        clipped[vert] = clipped_v

    # --- 普通下斜射线：水平步进 bracket + 二分 ---
    normal = down & ~vert
    if normal.any():
        idx = np.flatnonzero(normal)
        Dd = D[idx]
        hh = horiz[idx]
        step_m = 0.5 * min(terrain.sx / (terrain.res_x - 1),
                           terrain.sz / (terrain.res_z - 1))
        f0 = float(o[1] - terrain.height_vec(o[0], o[2]))
        if f0 <= 0.0:
            # 相机在地形里/下方：根取 t=0
            t[idx] = 0.0
            clipped[idx] = False
        else:
            n = len(idx)
            s_lo = np.zeros(n)
            s_hi = np.full(n, d_max)
            found = np.zeros(n, dtype=bool)
            active = np.arange(n)
            n_steps = int(math.ceil(d_max / step_m))
            for k in range(1, n_steps + 1):
                s_k = min(k * step_m, d_max)
                ta = s_k / hh[active]
                xa = o[0] + ta * Dd[active, 0]
                za = o[2] + ta * Dd[active, 2]
                fa = (o[1] + ta * Dd[active, 1]) - terrain.height_vec(xa, za)
                hit = fa <= 0.0
                if hit.any():
                    hit_ids = active[hit]
                    s_lo[hit_ids] = (k - 1) * step_m
                    s_hi[hit_ids] = s_k
                    found[hit_ids] = True
                    active = active[~hit]
                    if len(active) == 0:
                        break
            # 二分求精（f(s_lo) > 0, f(s_hi) ≤ 0）
            fi = np.flatnonzero(found)
            if len(fi):
                lo, hi = s_lo[fi].copy(), s_hi[fi].copy()
                Df = Dd[fi]
                hf = hh[fi]
                for _ in range(iters):
                    mid = 0.5 * (lo + hi)
                    tm = mid / hf
                    fm = (o[1] + tm * Df[:, 1]) - terrain.height_vec(
                        o[0] + tm * Df[:, 0], o[2] + tm * Df[:, 2])
                    pos = fm > 0.0
                    lo[pos] = mid[pos]
                    hi[~pos] = mid[~pos]
                s_root = 0.5 * (lo + hi)
                t[idx[fi]] = s_root / hf
                clipped[idx[fi]] = False
            # 未找到根：保持 t_cap + clipped=True（30 m 截断语义）

    X = o[0] + t * D[:, 0]
    Z = o[2] + t * D[:, 2]
    return X, Z, clipped


# ==================== 评测窗口说明 ====================
# 评测栅格窗口由 w1_gate.eval_window_for 构建（以相机前向 XZ 投影为中心轴，
# 前缘覆盖 eval_range 米）。30 m 截断产生的巨型圆盘被窗口自然裁剪，
# 同时逐帧记录 horizon_cells 诊断，不暗中删结果。

# ==================== GT 白像素 → 世界 XZ 栅格 ====================

def project_gt_white_to_raster(gt_bgr, cam_pos, cam_quat, intr, terrain,
                               grid, d_max=D_MAX, white_thr=GT_WHITE_THR,
                               min_area_m2=0.5, quad_span_warn_m=GT_QUAD_SPAN_WARN_M):
    """GT 白像素（危险区）→ 世界 XZ 栅格并集（逐像素投影小 quad）。

    每个白像素的 4 个角射线 × 地形求交，得到该像素在地面上的真实
    四边形足迹，fillPoly 填充。相邻像素共享角点 → 区域天然连续，
    不再需要"行 run + 线宽"近似——旧实现的线宽取自整个 run 的
    max(spacings)，单个跳根 outlier（103 m）会把整个 run 粗化填满
    评测窗口（真实数据 frame44：3614 白像素 → 面积 576 m²）。
    剪影边缘（quad 横跨地形遮挡）不删除、不裁剪，只按
    quad_span_warn_m 计数诊断（与"不暗中删不利结果"一致）。

    返回 (raster, area_m2, diag)；diag 含：
        n_white: 白像素数；
        n_samples / n_clipped / clipped_fraction: 角射线总数 / 上翘
            截断数 / 占比（占比高提示图像方向或位姿异常，如 PNG 翻转）；
        n_quads / n_quads_clipped: quad 数 / 含截断角的 quad 数；
        n_span_outlier / span_max_m: 跨度超阈值的 quad 数 / 最大跨度。
    """
    fx, fy, cx, cy = intr
    mask = np.all(gt_bgr >= white_thr, axis=2)
    vs, us = np.nonzero(mask)
    n_white = len(us)
    raster = grid.empty()
    diag = {"n_white": n_white, "n_samples": 0, "n_clipped": 0,
            "clipped_fraction": 0.0, "n_quads": 0, "n_quads_clipped": 0,
            "n_span_outlier": 0, "span_max_m": 0.0}
    if n_white:
        us = us.astype(np.float64)
        vs = vs.astype(np.float64)
        # 4 角点顺序：(左上, 右上, 右下, 左下)，投影后保持环绕序
        cu = np.concatenate([us - 0.5, us + 0.5, us + 0.5, us - 0.5])
        cv_ = np.concatenate([vs - 0.5, vs - 0.5, vs + 0.5, vs + 0.5])
        dirs = camera_rays_world(cu, cv_, cam_quat, fx, fy, cx, cy)
        X, Z, cl = rays_terrain_intersect(cam_pos, dirs, terrain, d_max)
        n = n_white
        corners = [(X[i * n:(i + 1) * n], Z[i * n:(i + 1) * n]) for i in range(4)]
        clq = cl.reshape(4, n)
        quad_clipped = clq.any(axis=0)
        # 跨度诊断（6 组角点对的最大水平距离）
        span = np.zeros(n)
        for a in range(4):
            for b in range(a + 1, 4):
                span = np.maximum(span, np.hypot(corners[a][0] - corners[b][0],
                                                 corners[a][1] - corners[b][1]))
        quads = np.stack(
            [np.array([grid.to_cv(x, z) for x, z in zip(px, pz)])
             for px, pz in corners], axis=1).astype(np.int32)
        cv2.fillPoly(raster, [q.reshape(-1, 1, 2) for q in quads], 1,
                     lineType=cv2.LINE_8)
        diag.update({
            "n_samples": 4 * n_white,
            "n_clipped": int(cl.sum()),
            "clipped_fraction": float(cl.mean()),
            "n_quads": n_white,
            "n_quads_clipped": int(quad_clipped.sum()),
            "n_span_outlier": int((span > quad_span_warn_m).sum()),
            "span_max_m": float(span.max()),
        })

    if raster.any():
        n, labels, stats, _ = cv2.connectedComponentsWithStats(raster,
                                                               connectivity=8)
        keep = [i for i in range(1, n)
                if stats[i, cv2.CC_STAT_AREA] * grid.res ** 2 >= min_area_m2]
        raster = np.isin(labels, keep).astype(np.uint8) if keep \
            else grid.empty()
    return raster, grid.area_m2(raster), diag


# ==================== 8×8 风险网格 → 世界系圆盘 ====================

def grid_to_world_disks(grid_risk, cam_pos, cam_quat, intr, terrain,
                        img_w=640, img_h=480, d_max=D_MAX,
                        inflation=m2d.DEFAULT_INFLATION,
                        risk_threshold=0.0):
    """8×8 风险网格 → Unity world XZ 圆盘列表（过覆盖，含膨胀）。

    每个风险格四角像素射线 × 地形求交 → 最小外接圆（复用
    mask_to_disk.min_enclosing_circle）× inflation。
    返回 (disks, horizon_cells)：
        disks: [{center_x, center_z, radius, r, row, col, n_clipped}]
               （center_x/z 为 Unity world 坐标）；
        horizon_cells: [(row, col)] —— 含上翘截断角射线的格（诊断用，
               圆盘仍生成、只被评测窗口裁剪，不暗中删除）。
    """
    fx, fy, cx, cy = intr
    cam_pos = np.asarray(cam_pos, dtype=np.float64)
    cell_w, cell_h = img_w / m2d.GRID_COLS, img_h / m2d.GRID_ROWS
    disks, horizon_cells = [], []
    for row in range(min(len(grid_risk), m2d.GRID_ROWS)):
        for col in range(min(len(grid_risk[row]), m2d.GRID_COLS)):
            r = grid_risk[row][col]
            if r is None or r <= risk_threshold:
                continue
            u0, u1 = col * cell_w, (col + 1) * cell_w
            v0, v1 = row * cell_h, (row + 1) * cell_h
            us = [u0, u1, u1, u0]
            vs = [v0, v0, v1, v1]
            dirs = camera_rays_world(us, vs, cam_quat, fx, fy, cx, cy)
            X, Z, cl = rays_terrain_intersect(cam_pos, dirs, terrain, d_max)
            n_clipped = int(cl.sum())
            if n_clipped > 0:
                horizon_cells.append([row, col])
            (gx, gz), rad = m2d.min_enclosing_circle(list(zip(X, Z)))
            disks.append({"center_x": float(gx), "center_z": float(gz),
                          "radius": float(rad * inflation), "r": float(r),
                          "row": row, "col": col, "n_clipped": n_clipped})
    return disks, horizon_cells


def world_cell_ground_quad(row, col, cam_pos, cam_quat, intr, terrain,
                           img_w=640, img_h=480, d_max=D_MAX):
    """单格四角的世界 XZ 四边形（量化 IoU 上限用，与圆盘同几何）。"""
    fx, fy, cx, cy = intr
    cell_w, cell_h = img_w / m2d.GRID_COLS, img_h / m2d.GRID_ROWS
    u0, u1 = col * cell_w, (col + 1) * cell_w
    v0, v1 = row * cell_h, (row + 1) * cell_h
    dirs = camera_rays_world([u0, u1, u1, u0], [v0, v0, v1, v1],
                             cam_quat, fx, fy, cx, cy)
    X, Z, _ = rays_terrain_intersect(cam_pos, dirs, terrain, d_max)
    return list(zip(X.tolist(), Z.tolist()))


def world_disks_to_raster(disks, grid):
    """世界系圆盘并集栅格化（center_x/center_z 键）。"""
    raster = grid.empty()
    for d in disks:
        c = grid.to_cv(d["center_x"], d["center_z"])
        rad = int(round(d["radius"] / grid.res))
        cv2.circle(raster, c, rad, 1, thickness=-1, lineType=cv2.LINE_8)
    return raster


# ==================== 采集格式加载 ====================

def find_w1_runs(data_dir):
    """定位 W1Capture run 目录：data_dir 本身是 run（含 metadata.jsonl）
    或 data_dir 下的 run_* 子目录。返回排序后的 run 目录列表。"""
    if os.path.exists(os.path.join(data_dir, "metadata.jsonl")):
        return [data_dir]
    return sorted(d for d in glob_run_dirs(data_dir))


def glob_run_dirs(data_dir):
    import glob as _glob
    for d in _glob.glob(os.path.join(data_dir, "run_*")):
        if os.path.exists(os.path.join(d, "metadata.jsonl")):
            yield d


def load_run_metadata(run_dir):
    """读 metadata.jsonl → 逐帧 dict 列表（rgb/gt 转为绝对路径）。"""
    frames = []
    with open(os.path.join(run_dir, "metadata.jsonl"), "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = json.loads(line)
            m["rgb"] = os.path.join(run_dir, m["rgb"])
            m["gt"] = os.path.join(run_dir, m["gt"])
            m["run"] = os.path.basename(run_dir)
            frames.append(m)
    return frames


def frame_intrinsics(meta):
    """逐帧实际内参：fx 由 hfov、fy 由 vfov 分别推算（非方形像素假设）。"""
    w, h = meta["image_width"], meta["image_height"]
    fx = (w / 2.0) / math.tan(math.radians(meta["camera_horizontal_fov_deg"]) / 2.0)
    fy = (h / 2.0) / math.tan(math.radians(meta["camera_vertical_fov_deg"]) / 2.0)
    return fx, fy, w / 2.0, h / 2.0
