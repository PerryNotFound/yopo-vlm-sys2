"""Step 4: 打标。
用法: python step4_label.py D0|D1 [random_num_per_point]

- D0: 纯几何代价, 走原管线 TrajOpti(fixed_random_seed=0)。
- D1: 同样随机种子(样本与 D0 配对), 但 monkey-patch GeoTiffCostLut._build_cost,
      在几何代价上叠加语义水盘代价 w_s*disk_indicator, clip 到 [0,1]。
      CasADi bspline 插值接口不变。
"""
import os
import sys

import numpy as np

from diablo_python.data_process import TrajOpti
from diablo_python.geotiff import GeoTiffCostLut

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(DEMO_DIR, "puddle.txt")) as f:
    CX, CY, DISK_R, W_S = map(float, f.read().split())


def patch_semantic_disk(w_s=W_S, clip=True):
    """monkey-patch: 在 _build_cost 之后叠加语义水盘代价。"""
    orig_build_cost = GeoTiffCostLut._build_cost

    def patched(self: GeoTiffCostLut):
        orig_build_cost(self)
        reader = self._geotiff_reader
        row0, col0 = reader.xy_to_row_col(CX, CY)
        rows, cols = np.mgrid[0 : reader.height, 0 : reader.width]
        rad_px = DISK_R / reader.grid_size
        mask = ((rows - row0) ** 2 + (cols - col0) ** 2) <= rad_px**2
        new_cost = self._cost + w_s * mask.astype(np.float64)
        if clip:
            # clip 只作用于盘内(原管线代价未 clip, 障碍内部 sdf_cost 可 >1, 不能全局 clip)
            new_cost[mask] = np.clip(new_cost[mask], 0, 1)
        self._cost = new_cost
        print(f"[semantic disk] center=({CX},{CY}) r={DISK_R}m w_s={w_s} clip={clip}, "
              f"pixels={mask.sum()}")

    GeoTiffCostLut._build_cost = patched


def main():
    group = sys.argv[1]
    random_num = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    w_s = float(sys.argv[3]) if len(sys.argv) > 3 else W_S
    clip = (sys.argv[4] != "noclip") if len(sys.argv) > 4 else True

    scene = os.path.join(DEMO_DIR, f"data/{group}/Scene_0")
    toml_file = os.path.join(scene, "data.toml")
    lut_cache = os.path.join(scene, "cost_lut_for_xy_bspline.casadi")

    if group != "D0":
        # 语义组的 LUT 缓存必须重新 bake(D0 的缓存是纯几何代价)
        if os.path.exists(lut_cache):
            os.remove(lut_cache)
        patch_semantic_disk(w_s=w_s, clip=clip)

    traj_opt = TrajOpti(
        "map",
        random_num_per_point=random_num,
        candidate_num=5,
        fixed_random_seed=0,
        multi_process=False,
    )
    traj_opt.set_toml_opt_pattern("data_opt.toml")
    traj_opt.process([toml_file], show_progress=True)
    print("done:", os.path.join(scene, "data_opt.toml"))

    # 保存语义代价图供可视化/评估使用
    if group != "D0":
        from diablo_python.geotiff import GeoTiffReader

        reader = GeoTiffReader(os.path.join(scene, "map.tif"), 2, 3)
        lut = GeoTiffCostLut(reader)
        lut.bake_lut(inflation_radius=0.3)
        np.savez(
            os.path.join(scene, "semantic_cost.npz"),
            cost=lut.cost,
            bounds=list(reader._dataset.bounds),
            puddle=np.array([CX, CY, DISK_R, w_s]),
        )


if __name__ == "__main__":
    main()
