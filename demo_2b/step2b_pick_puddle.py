"""Step 2b: 选水盘中心。
准则:
1. 半径 r+1m 内几何代价低(平坦开阔, 深度图中不可见)——这是 demo 的卖点;
2. 尽量多的标注样本处于"部分穿盘"状态(5 条候选中 1~3 条穿盘),
   这样才有不穿盘候选可供网络换选, 直接验证"改变轨迹选择";
3. 平分条件下优先被更多帧看到(视锥内、距离 3~15m)。

依赖 D0 打标结果(data/D0/Scene_0/data_opt.toml)评估真实候选轨迹的穿盘情况。
输出 puddle.txt 与 figures/puddle_location.png。
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rtoml
from scipy.interpolate import CubicHermiteSpline

from diablo_python.geotiff import GeoTiffCostLut, GeoTiffReader

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
D0_SCENE = os.path.join(DEMO_DIR, "data/D0/Scene_0")
HFOV = np.deg2rad(89.1595764160156)
DISK_R = 2.0
W_S = 0.8
T_END = 10.0


def main():
    reader = GeoTiffReader(os.path.join(D0_SCENE, "map.tif"), 2, 3)
    lut = GeoTiffCostLut(reader)
    lut.bake_lut(inflation_radius=0.3)
    cost = lut.cost

    with open(os.path.join(D0_SCENE, "data_opt.toml")) as f:
        d0 = rtoml.load(f)["dataArray"]

    # 预计算全部标注轨迹折线
    polys, starts, yaws = [], [], []
    for a in d0:
        ps = np.array(a["posStart"])
        for k in range(len(a["velStart"])):
            vs = np.array(a["velStart"][k])
            pe = np.array(a["posEnd"][k])
            ve = np.array(a["velEnd"][k])
            t = np.linspace(0, T_END, 50)
            pts = np.zeros((5, 50, 2))
            for i in range(5):
                sx = CubicHermiteSpline([0, T_END], [ps[0], pe[i, 0]], [vs[0], ve[i, 0]])
                sy = CubicHermiteSpline([0, T_END], [ps[1], pe[i, 1]], [vs[1], ve[i, 1]])
                pts[i, :, 0] = sx(t)
                pts[i, :, 1] = sy(t)
            polys.append(pts)
            starts.append(ps)
            yaws.append(np.deg2rad(a["yawStart"]))
    polys = np.array(polys)
    starts = np.array(starts)

    results = []
    for cx in np.arange(40, 140, 1.0):
        for cy in np.arange(-140, -45, 1.0):
            row, col = reader.xy_to_row_col(cx, cy)
            row, col = int(round(row)), int(round(col))
            rad_px = int((DISK_R + 1.0) / reader.grid_size)
            patch = cost[
                max(0, row - rad_px) : row + rad_px + 1,
                max(0, col - rad_px) : col + rad_px + 1,
            ]
            if patch.size == 0 or patch.max() > 0.2:
                continue
            near = np.hypot(starts[:, 0] - cx, starts[:, 1] - cy) < 20
            if near.sum() < 20:
                continue
            d = np.hypot(polys[near][..., 0] - cx, polys[near][..., 1] - cy).min(axis=2)
            ncross = (d < DISK_R).sum(axis=1)
            partial = int(((ncross >= 1) & (ncross <= 3)).sum())
            if partial < 5:
                continue
            n_view = 0
            for pos, yaw in zip(starts[::100], yaws[::100]):  # 每帧取一个代表位姿
                dist = np.hypot(cx - pos[0], cy - pos[1])
                diff = (np.arctan2(cy - pos[1], cx - pos[0]) - yaw + np.pi) % (2 * np.pi) - np.pi
                if 3.0 < dist < 15.0 and abs(diff) < HFOV / 2:
                    n_view += 1
            results.append((partial, n_view, cx, cy))

    results.sort(key=lambda r: (r[0], r[1]), reverse=True)
    print("top candidates (partial_samples, n_view, cx, cy):")
    for r in results[:10]:
        print(r)
    partial, n_view, cx, cy = results[0]
    print(f"chosen: center=({cx}, {cy}), r={DISK_R}, w_s={W_S}, "
          f"partial samples={partial}, visible frames={n_view}")

    bounds = reader._dataset.bounds
    fig, ax = plt.subplots(figsize=(12, 12))
    im = ax.imshow(
        cost,
        extent=(bounds.left, bounds.right, bounds.bottom, bounds.top),
        origin="upper",
        cmap="viridis",
        vmin=0,
        vmax=1,
    )
    plt.colorbar(im, ax=ax)
    ax.add_patch(plt.Circle((cx, cy), DISK_R, color="red", fill=False, lw=2))
    for pos, yaw in zip(starts[::100], yaws[::100]):
        dist = np.hypot(cx - pos[0], cy - pos[1])
        diff = (np.arctan2(cy - pos[1], cx - pos[0]) - yaw + np.pi) % (2 * np.pi) - np.pi
        sees = 3.0 < dist < 15.0 and abs(diff) < HFOV / 2
        color = "lime" if sees else "red"
        ax.plot(pos[0], pos[1], ".", color=color, ms=5)
        ax.annotate(
            "",
            xy=(pos[0] + 4 * np.cos(yaw), pos[1] + 4 * np.sin(yaw)),
            xytext=(pos[0], pos[1]),
            arrowprops=dict(arrowstyle="->", color=color, lw=0.8),
        )
    ax.set_xlim(cx - 30, cx + 30)
    ax.set_ylim(cy - 30, cy + 30)
    ax.set_aspect("equal")
    ax.set_title(
        f"puddle at ({cx:.0f},{cy:.0f}) r={DISK_R}, "
        f"green=frames seeing it ({n_view}), partial samples={partial}"
    )
    out = os.path.join(DEMO_DIR, "figures/puddle_location.png")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print("saved", out)

    with open(os.path.join(DEMO_DIR, "puddle.txt"), "w") as f:
        f.write(f"{cx} {cy} {DISK_R} {W_S}\n")


if __name__ == "__main__":
    main()
