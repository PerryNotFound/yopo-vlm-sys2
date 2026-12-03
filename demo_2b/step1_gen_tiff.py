"""Step 1: 用 CloudCompare 把 Scene_0 的 terrain+tree 点云栅格化为 GeoTIFF。

本机 CloudCompare 2.11.3(Ubuntu 仓库版)限制:
- 无 GDAL,不能输出 GeoTIFF;
- 无 -REMOVE_SF / -RENAME_ENTITIES / -OUTPUT_RASTER_Z_AND_SF 命令。
因此流程改为:CC 计算 dip/roughness 并栅格化为点云(-OUTPUT_CLOUD),
导出 ASC(x y z + SF 列),再用 rasterio 转成管线标准布局的 tif:
band1=Z, band2=dip(度), band3=roughness, 分辨率 0.3m。
只在 D0 目录生成一次,再复制到 D1(两组 costmap 几何层必须完全一致)。
"""
import glob
import os
import shutil
import subprocess

import numpy as np
import rasterio
from rasterio.transform import Affine

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
D0_SCENE = os.path.join(DEMO_DIR, "data/D0/Scene_0")
D1_SCENE = os.path.join(DEMO_DIR, "data/D1/Scene_0")
TIFF_PREFIX = "map"
GRID_STEP = 0.3


def run_cloud_compare():
    env = os.environ.copy()
    for k in ("VIRTUAL_ENV", "QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
        env.pop(k, None)
    cmd = [
        "CloudCompare",
        "-SILENT",
        "-AUTO_SAVE",
        "OFF",
        "-O",
        os.path.join(D0_SCENE, "terrain.ply"),
        "-O",
        os.path.join(D0_SCENE, "tree.ply"),
        "-MERGE_CLOUDS",
        "-REMOVE_ALL_SFS",
        "-OCTREE_NORMALS",
        "0.3",
        "-ORIENT",
        "PLUS_Z",
        "-MODEL",
        "LS",
        "-NORMALS_TO_DIP",
        "-ROUGH",
        "0.3",
        "-NO_TIMESTAMP",
        "-C_EXPORT_FMT",
        "ASC",
        "-RASTERIZE",
        "-GRID_STEP",
        str(GRID_STEP),
        "-OUTPUT_CLOUD",
        "-SAVE_CLOUDS",
        "-CLEAR",
    ]
    subprocess.run(cmd, env=env, check=True, cwd=D0_SCENE)


def asc_to_tif():
    ascs = glob.glob(os.path.join(D0_SCENE, "*_RASTER.asc"))
    assert len(ascs) == 1, f"expect 1 asc, got {ascs}"
    data = np.loadtxt(ascs[0])
    x, y, z = data[:, 0], data[:, 1], data[:, 2]
    sfs = data[:, 3:]
    print("asc columns:", data.shape[1], "-> SF columns:", sfs.shape[1])
    for i in range(sfs.shape[1]):
        col = sfs[:, i]
        print(
            f"  SF{i}: min={col.min():.4g} max={col.max():.4g} "
            f"mean={col.mean():.4g} nonzero={(col != 0).mean():.3f}"
        )

    xs = np.unique(x)
    ys = np.unique(y)
    assert len(xs) * len(ys) == len(x), "not a full regular grid"
    step = np.median(np.diff(xs))
    assert abs(step - GRID_STEP) < 1e-3, f"grid step {step}"
    width, height = len(xs), len(ys)
    print(f"grid: {width} x {height}, x:[{xs[0]},{xs[-1]}] y:[{ys[0]},{ys[-1]}]")

    col_idx = np.round((x - xs[0]) / step).astype(int)
    row_idx = np.round((ys[-1] - y) / step).astype(int)  # row 0 = ymax (north up)

    bands = np.full((1 + sfs.shape[1], height, width), np.nan, dtype=np.float32)
    bands[0, row_idx, col_idx] = z
    for i in range(sfs.shape[1]):
        bands[1 + i, row_idx, col_idx] = sfs[:, i]

    # 仿射变换: 左上角像素中心在 (xs[0], ys[-1]), 角点再退半个像素
    transform = Affine(step, 0, xs[0] - step / 2, 0, -step, ys[-1] + step / 2)
    out_path = os.path.join(D0_SCENE, f"{TIFF_PREFIX}.tif")
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=bands.shape[0],
        dtype="float32",
        transform=transform,
    ) as ds:
        ds.write(bands)
    os.remove(ascs[0])
    return out_path


def identify_and_reorder(tif_path):
    """识别 dip/roughness 波段并重排为 band1=Z, band2=dip, band3=roughness。"""
    with rasterio.open(tif_path) as ds:
        data = ds.read()
        profile = ds.profile.copy()
    stats = []
    for i in range(data.shape[0]):
        b = data[i]
        b = b[np.isfinite(b)]
        stats.append((float(b.min()), float(b.max())))
    print("band stats:", stats)
    dip_idx = rough_idx = None
    for i in range(1, data.shape[0]):
        lo, hi = stats[i]
        if hi > 90.5:  # dip direction 可到 360, 跳过
            continue
        if hi > 10 and dip_idx is None:  # dip: 0~90 度
            dip_idx = i
        elif hi <= 10 and hi > 1e-6:  # roughness: 小的正值
            rough_idx = i
    assert dip_idx is not None and rough_idx is not None, f"band identify failed: {stats}"
    print(f"dip band={dip_idx + 1}, roughness band={rough_idx + 1}")
    out = np.stack([data[0], data[dip_idx], data[rough_idx]], axis=0)
    profile.update(count=3)
    with rasterio.open(tif_path, "w", **profile) as ds:
        ds.write(out)


def main():
    if not os.path.exists(os.path.join(D0_SCENE, f"{TIFF_PREFIX}.tif")):
        if not glob.glob(os.path.join(D0_SCENE, "*_RASTER.asc")):
            run_cloud_compare()
        tif_path = asc_to_tif()
        identify_and_reorder(tif_path)
    tif_path = os.path.join(D0_SCENE, f"{TIFF_PREFIX}.tif")
    dst = os.path.join(D1_SCENE, os.path.basename(tif_path))
    shutil.copy(tif_path, dst)
    print("D0 tif:", tif_path)
    print("copied to:", dst)


if __name__ == "__main__":
    main()
