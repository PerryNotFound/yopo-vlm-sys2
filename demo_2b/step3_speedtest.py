"""Step 3: 1 帧打标测速。
复刻 TrajOpti 的优化器配置, 测单个 (vel_start, goal) 样本(5 候选)的耗时。
"""
import glob
import os
import time

import numpy as np
import rtoml

from diablo_python.geotiff import GeoTiffCostLut, GeoTiffReader
from diablo_python.optimizer import PolyTrajOptimizer

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
D0_SCENE = os.path.join(DEMO_DIR, "data/D0/Scene_0")


def main():
    with open(os.path.join(D0_SCENE, "data.toml")) as f:
        toml = rtoml.load(f)
    data = toml["dataArray"][0]
    pos_start = np.array(data["posStart"], dtype=np.float32)
    yaw_start = data["yawStart"]
    hfov = toml["depthCameraHorizontalFOV"]

    t0 = time.time()
    tiff = glob.glob(os.path.join(D0_SCENE, "map*.tif"))[0]
    reader = GeoTiffReader(tiff, dip_band=2, roughness_band=3)
    lut = GeoTiffCostLut(reader)
    lut.bake_lut(inflation_radius=0.3)
    optimizer = PolyTrajOptimizer()
    optimizer.setup_optim_params(
        v_max=2, t_end=10, look_ahead_distance=7.5,
        cost_lut=lut, sampling_number=30,
    )
    optimizer.bake_optim_func()
    t1 = time.time()
    print(f"setup (lut bake + optim bake): {t1 - t0:.2f}s")

    np.random.seed(0)
    times = []
    for _ in range(10):
        angle_offset = np.deg2rad(np.random.uniform(-hfov / 2, hfov / 2) + yaw_start)
        vel_start = np.random.uniform(0.5, 1.5) * np.array(
            [np.cos(angle_offset), np.sin(angle_offset)]
        )
        radius = np.random.uniform(5, 10)
        angle_offset = np.deg2rad(np.random.uniform(-hfov / 2, hfov / 2) + yaw_start)
        goal = pos_start + radius * np.array([np.cos(angle_offset), np.sin(angle_offset)])
        t0 = time.time()
        pos_end, vel_end, cost = optimizer.solve_optim_candidate(
            pos_start, vel_start, goal,
            candidate_num=5, candidate_theta_center=np.deg2rad(yaw_start),
        )
        times.append(time.time() - t0)
    print(f"per-sample time (5 candidates): mean={np.mean(times):.3f}s "
          f"min={np.min(times):.3f}s max={np.max(times):.3f}s")
    print(f"cost example: {np.round(cost.ravel(), 2)}")
    per_frame = np.mean(times)
    for n in (10, 20, 40, 60, 100):
        print(f"  N={n}: 65 frames 单进程约 {65 * n * per_frame / 60:.1f} min, "
              f"16 进程约 {65 * n * per_frame / 60 / 16:.1f} min")


if __name__ == "__main__":
    main()
