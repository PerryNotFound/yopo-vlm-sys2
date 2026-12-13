#!/usr/bin/env python3
"""mask_to_disk.py — 8×8 风险网格 → 地面投影 → 最小外接圆盘（纯函数，无 ROS 依赖）

对应 CSRA-handoff-v3 §1.1 的「空间锚定层」前半段：
    mask → 地面投影 → 最小外接圆（必须过覆盖，含膨胀系数）

几何要点：
- 投影**不依赖深度图**（深度相机 FOV 只有 ~30°，比 RGB ~70° 窄，且在
  水面/镜面反射工况下深度本身不可靠），一律用「像素射线 × 地面高度场求交」；
- 相机模型：针孔，光轴沿 base_link +x（正前方），默认俯仰角 0，
  安装位置 (x=0.15, z=0.34)（相对 base_link，单位 m）；
- 水平 FOV 不单独标定，由垂直 FOV 70° + 分辨率 640×480（4:3，方形像素假设）
  推算：hfov ≈ 86.1°。注意 M5（eval/vlm_semantic_avoid.py）沿用 D435 标称
  hfov=69.4°——若实测确认 RGB 实际 hfov 为 69.4°，用 intrinsics_override
  显式传入 fx 覆盖，W2 标定后冻结；
- 每个风险格的 4 个角像素各发一条射线，与地面求交得地面四边形，
  取最小外接圆并乘以 inflation 膨胀系数（默认 1.08，handoff 要求 5–10%
  过覆盖，同时吃掉 MPC 跟踪偏差，§1.5）；
- 射线上翘（格子上缘越过地平线）时按 D_MAX 截断取点，保证过覆盖而非漏覆盖。

输出圆盘为 dict：{center_x, center_y, radius, r, row, col}，
body 系（base_link：x 前 y 左）或 world 系（传入 robot_pose 时）。
"""

import math

# ==================== 相机与安装参数（W2 标定后冻结） ====================

IMG_W = 640
IMG_H = 480
VFOV_DEG = 70.0          # 垂直视场角
GRID_ROWS = 8
GRID_COLS = 8

# 相机相对 base_link 的安装位置与俯仰角（rad，正值 = 向下俯）
CAM_X = 0.15
CAM_Y = 0.0
CAM_Z = 0.34
CAM_PITCH = 0.0

# 圆盘膨胀系数（过覆盖，handoff §1.5 要求 5–10%）
DEFAULT_INFLATION = 1.08

# 射线不打地面（越地平线）时的水平截断距离（m）
D_MAX = 30.0

# 射线-高度场求交的不动点迭代次数（平地 1 次即收敛）
_HEIGHT_ITERS = 8


def camera_intrinsics(img_w=IMG_W, img_h=IMG_H, vfov_deg=VFOV_DEG):
    """由垂直 FOV 与分辨率推算针孔内参（方形像素假设，fx=fy）。

    返回 (fx, fy, cx, cy)。
    """
    fy = (img_h / 2.0) / math.tan(math.radians(vfov_deg) / 2.0)
    fx = fy  # 方形像素：hfov 由宽高比自然推出，4:3 时 hfov ≈ 86.1°
    return fx, fy, img_w / 2.0, img_h / 2.0


def pixel_ray_body(u, v, fx, fy, cx, cy, pitch=CAM_PITCH):
    """像素 (u,v) → base_link 系单位射线方向（x 前, y 左, z 上）。

    pitch 为相机俯仰角（rad，正值向下俯），绕 y（左）轴旋转。
    """
    dx = 1.0
    dy = -(u - cx) / fx   # 图像右 → base 右 → y 左为负
    dz = -(v - cy) / fy   # 图像下 → z 上为负
    cp, sp = math.cos(pitch), math.sin(pitch)
    dx, dz = cp * dx + sp * dz, -sp * dx + cp * dz
    n = math.sqrt(dx * dx + dy * dy + dz * dz)
    return dx / n, dy / n, dz / n


def ray_ground_point(direction, terrain_height_fn=None, cam_pos=(CAM_X, CAM_Y, CAM_Z)):
    """射线与地面高度场求交，返回 body 系地面点 (x, y)。

    terrain_height_fn(x, y) -> z（body 系地面高度），None 表示平地 z=0。
    平地时一次即解；有高度场时用不动点迭代（先按相机脚下高度求 t，
    再用交点处高度修正，缓起伏地形数次内收敛）。
    射线上翘（dz >= 0，越地平线）或求交失败时，按水平距离 D_MAX 截断取点，
    保证圆盘过覆盖。
    """
    dx, dy, dz = direction
    ox, oy, oz = cam_pos
    horiz = math.hypot(dx, dy)
    t_cap = D_MAX / horiz if horiz > 1e-9 else D_MAX

    if terrain_height_fn is None:
        h0 = 0.0
        if dz >= -1e-9:                      # 平行或上翘：打不到地面
            t = t_cap
        else:
            t = min((oz - h0) / (-dz), t_cap)
        return ox + t * dx, oy + t * dy

    # 不动点迭代：t_{k+1} = (oz - h(x_k, y_k)) / (-dz)
    if dz >= -1e-9:
        t = t_cap
    else:
        t = min((oz - terrain_height_fn(ox, oy)) / (-dz), t_cap)
        for _ in range(_HEIGHT_ITERS):
            x, y = ox + t * dx, oy + t * dy
            t_new = min((oz - terrain_height_fn(x, y)) / (-dz), t_cap)
            if abs(t_new - t) < 1e-6:
                t = t_new
                break
            t = t_new
    return ox + t * dx, oy + t * dy


def _circumcircle(a, b, c):
    """三点外接圆；共线返回 None。"""
    ax, ay = a
    bx, by = b
    cx_, cy_ = c
    d = 2.0 * (ax * (by - cy_) + bx * (cy_ - ay) + cx_ * (ay - by))
    if abs(d) < 1e-12:
        return None
    ux = ((ax * ax + ay * ay) * (by - cy_)
          + (bx * bx + by * by) * (cy_ - ay)
          + (cx_ * cx_ + cy_ * cy_) * (ay - by)) / d
    uy = ((ax * ax + ay * ay) * (cx_ - bx)
          + (bx * bx + by * by) * (ax - cx_)
          + (cx_ * cx_ + cy_ * cy_) * (bx - ax)) / d
    return (ux, uy), math.hypot(ux - ax, uy - ay)


def min_enclosing_circle(points):
    """最小外接圆（暴力枚举：n≤4 个点，取所有点对直径圆与三点外接圆中
    能覆盖全部点的最小者）。返回 ((cx, cy), radius)。

    圆盘必须过覆盖（handoff §1.5：under-cover 会静默击穿命题 1b），
    因此返回前浮点裕量由调用方的 inflation 系数统一承担。
    """
    pts = list(points)
    if len(pts) == 1:
        return pts[0], 0.0
    best = None

    def covers(center, radius):
        return all(math.hypot(px - center[0], py - center[1])
                   <= radius + 1e-9 for px, py in pts)

    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            c = ((pts[i][0] + pts[j][0]) / 2.0, (pts[i][1] + pts[j][1]) / 2.0)
            r = math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]) / 2.0
            if covers(c, r) and (best is None or r < best[1]):
                best = (c, r)
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            for k in range(j + 1, len(pts)):
                cc = _circumcircle(pts[i], pts[j], pts[k])
                if cc is None:
                    continue
                c, r = cc
                if covers(c, r) and (best is None or r < best[1]):
                    best = (c, r)
    if best is None:  # 全部共线：取最远点对直径圆
        i, j = max(((i, j) for i in range(len(pts)) for j in range(i + 1, len(pts))),
                   key=lambda ij: math.hypot(pts[ij[0]][0] - pts[ij[1]][0],
                                             pts[ij[0]][1] - pts[ij[1]][1]))
        best = (((pts[i][0] + pts[j][0]) / 2.0, (pts[i][1] + pts[j][1]) / 2.0),
                math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]) / 2.0)
    return best


def grid_cell_ground_quad(row, col, terrain_height_fn=None,
                          img_w=IMG_W, img_h=IMG_H, intrinsics_override=None):
    """单个网格 (row, col) 四角像素对应的 body 系地面四边形（4 个 (x, y)）。

    与 grid_to_disks 共用同一几何；w1_gate 的量化 IoU 上限计算等需要
    精确四边形（而非外接圆）的场景使用。
    """
    fx, fy, cx, cy = intrinsics_override or camera_intrinsics(img_w, img_h)
    cell_w, cell_h = img_w / GRID_COLS, img_h / GRID_ROWS
    u0, u1 = col * cell_w, (col + 1) * cell_w
    v0, v1 = row * cell_h, (row + 1) * cell_h
    return [
        ray_ground_point(pixel_ray_body(u, v, fx, fy, cx, cy), terrain_height_fn)
        for (u, v) in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
    ]


def grid_to_disks(grid, robot_pose=None, inflation=DEFAULT_INFLATION,
                  terrain_height_fn=None, img_w=IMG_W, img_h=IMG_H,
                  intrinsics_override=None):
    """8×8 风险网格 → 地面圆盘列表。

    参数：
        grid: 8×8 嵌套列表，元素为风险分 r ∈ [0,1] 或 None
              （None = 非地形/不可见格，跳过；r <= 0 的格不产生圆盘）；
        robot_pose: None → 输出 body 系；(x, y, yaw) → 输出 world 系；
        inflation: 最小外接圆膨胀系数（过覆盖，默认 1.08）；
        terrain_height_fn(x, y) -> z: 地面高度场接口，None = 平地 z=0；
        intrinsics_override: 可选 (fx, fy, cx, cy) 显式覆盖内参
              （如实测 hfov=69.4° 与方形像素推算不符时使用，W2 后冻结）。

    返回：[{center_x, center_y, radius, r, row, col}, ...]
    """
    disks = []
    for row in range(min(len(grid), GRID_ROWS)):
        for col in range(min(len(grid[row]), GRID_COLS)):
            r = grid[row][col]
            if r is None or r <= 0.0:
                continue
            corners = grid_cell_ground_quad(row, col, terrain_height_fn,
                                            img_w, img_h, intrinsics_override)
            (gx, gy), rad = min_enclosing_circle(corners)
            rad *= inflation
            if robot_pose is not None:
                rx, ry, yaw = robot_pose
                wx = rx + math.cos(yaw) * gx - math.sin(yaw) * gy
                wy = ry + math.sin(yaw) * gx + math.cos(yaw) * gy
                gx, gy = wx, wy
            disks.append({"center_x": gx, "center_y": gy, "radius": rad,
                          "r": float(r), "row": row, "col": col})
    return disks
