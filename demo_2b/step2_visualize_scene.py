"""Step 2: 可视化几何 costmap + 65 帧相机位姿(位置+朝向), 辅助选水盘位置。
输出 figures/scene0_costmap_poses.png
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rtoml

from diablo_python.geotiff import GeoTiffCostLut, GeoTiffReader

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
D0_SCENE = os.path.join(DEMO_DIR, "data/D0/Scene_0")
HFOV_DEG = 89.1595764160156


def main():
    with open(os.path.join(D0_SCENE, "data.toml")) as f:
        toml = rtoml.load(f)
    frames = [(d["posStart"], d["yawStart"]) for d in toml["dataArray"]]
    print(f"{len(frames)} frames")

    reader = GeoTiffReader(os.path.join(D0_SCENE, "map.tif"), 2, 3)
    lut = GeoTiffCostLut(reader)
    lut.bake_lut(inflation_radius=0.3)

    bounds = reader._dataset.bounds
    fig, ax = plt.subplots(figsize=(12, 12))
    im = ax.imshow(
        lut.cost,
        extent=(bounds.left, bounds.right, bounds.bottom, bounds.top),
        origin="upper",
        cmap="viridis",
        vmin=0,
        vmax=1,
    )
    plt.colorbar(im, ax=ax, label="geometry cost")
    for i, (pos, yaw) in enumerate(frames):
        rad = np.deg2rad(yaw)
        ax.plot(pos[0], pos[1], "r.", ms=4)
        ax.annotate(
            "",
            xy=(pos[0] + 6 * np.cos(rad), pos[1] + 6 * np.sin(rad)),
            xytext=(pos[0], pos[1]),
            arrowprops=dict(arrowstyle="->", color="red", lw=1),
        )
        ax.text(pos[0] + 0.5, pos[1] + 0.5, str(i), color="red", fontsize=7)
    ax.set_aspect("equal")
    ax.set_title("Scene_0 geometry cost + camera poses (arrow=yaw)")
    out = os.path.join(DEMO_DIR, "figures/scene0_costmap_poses.png")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print("saved", out)

    # 平坦区域统计: dip/roughness 双低的像素占比
    cost = lut.geometry_cost
    print(
        "geometry_cost percentiles:",
        np.percentile(cost, [10, 50, 90, 99]),
    )


if __name__ == "__main__":
    main()
