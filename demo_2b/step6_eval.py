"""Step 6: 对比评估 Net-geo (D0) vs Net-sem (D1)。
1) eval_network.py 风格的验证集分量 loss(两组各自的 90/10 划分, seed=0 一致)
2) 行为指标: 穿盘候选的预测 cost 变化; argmin 翻转率
3) 可视化: 典型帧 costmap+水盘+候选轨迹(按预测 cost 着色), 微调前后对比
输出: figures/eval_*.png, logs/eval_metrics.txt
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.interpolate import CubicHermiteSpline
from torch.utils.data import DataLoader, random_split

from diablo_python.network import (
    OutputTransform,
    StateTransform,
    YOPODataset,
    YOPOTrainTransform,
)
from diablo_python.network.coord_transform import CoordTransform
from diablo_python.network.yopo_net import YOPONet

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(DEMO_DIR, "puddle.txt")) as f:
    CX, CY, DISK_R, W_S = map(float, f.read().split())
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T_END = 10.0


def load_net(group):
    net = YOPONet()
    sd = torch.load(
        os.path.join(DEMO_DIR, f"models/{group}/yopo_net_state.pth"),
        map_location=DEVICE,
        weights_only=True,
    )
    net.load_state_dict(sd)
    return net.to(DEVICE).eval()


def load_dataset(group):
    transform = YOPOTrainTransform(
        state_transform=StateTransform(),
        output_transform=OutputTransform(),
        coord_transform=CoordTransform(),
    )
    return YOPODataset(
        data_folder_path=os.path.join(DEMO_DIR, f"data/{group}"),
        transform=transform,
        image_size=(160, 32),
        bake_cache=True,
    )


def val_loader(dataset):
    torch.manual_seed(0)
    _, val = random_split(dataset, [0.9, 0.1])
    return DataLoader(val, batch_size=256, shuffle=False)


@torch.inference_mode()
def component_loss(net, loader):
    loss_fn = torch.nn.MSELoss()
    tot = np.zeros(5)
    n = 0
    for image, state, output in loader:
        image, state, output = (
            image.to(DEVICE),
            state.to(DEVICE),
            output.to(DEVICE),
        )
        pred = net(image, state)
        comps = [
            loss_fn(pred, output),
            loss_fn(pred[:, -1, ...], output[:, -1, ...]),
            loss_fn(pred[:, 2:4, ...], output[:, 2:4, ...]),
            loss_fn(pred[:, 0, ...], output[:, 0, ...]),
            loss_fn(pred[:, 1, ...], output[:, 1, ...]),
        ]
        for i, c in enumerate(comps):
            tot[i] += c.item()
        n += 1
    return tot / n  # total, cost, velocity, p_n, p_theta


def spline_crosses_disk(pos_start, vel_start, pos_end, vel_end):
    """pos_end/vel_end: (5,2). 返回 (5,) bool: 各候选轨迹是否穿盘。"""
    t_eval = np.linspace(0, T_END, 200)
    crosses = np.zeros(len(pos_end), dtype=bool)
    trajs = []
    for i in range(len(pos_end)):
        sx = CubicHermiteSpline(
            [0, T_END], [pos_start[0], pos_end[i, 0]], [vel_start[0], vel_end[i, 0]]
        )
        sy = CubicHermiteSpline(
            [0, T_END], [pos_start[1], pos_end[i, 1]], [vel_start[1], vel_end[i, 1]]
        )
        px, py = sx(t_eval), sy(t_eval)
        trajs.append((px, py))
        d = np.hypot(px - CX, py - CY)
        crosses[i] = d.min() < DISK_R
    return crosses, trajs


@torch.inference_mode()
def predict_costs(net, images, states):
    """images: (B,1,32,160), states: (B,4,1,4) -> (B,5) denormalized cost"""
    out = net(images, states)
    return out[:, 4, 0, :] * 50.0


def main():
    g_geo = sys.argv[1] if len(sys.argv) > 1 else "D0"
    g_sem = sys.argv[2] if len(sys.argv) > 2 else "D1"
    tag = f"{g_geo}_vs_{g_sem}"
    log_lines = []

    def log(msg):
        print(msg)
        log_lines.append(str(msg))

    # ---------- 1) 分量 loss ----------
    log("=== 验证集分量 loss (total / cost / velocity / p_n / p_theta) ===")
    for group in (g_geo, g_sem):
        ds = load_dataset(group)
        net = load_net(group)
        losses = component_loss(net, val_loader(ds))
        log(f"{group} on own val: " + " ".join(f"{v:.5f}" for v in losses))

    # ---------- 2) 行为指标 ----------
    log(f"\n=== 行为指标 (全部 {len(load_dataset(g_geo))} 个标注样本, 两模型喂同样输入) ===")
    ds0 = load_dataset(g_geo)  # 标签几何用几何组(两组输入完全配对)
    net_geo = load_net(g_geo)
    net_sem = load_net(g_sem)

    n = len(ds0)
    images = torch.stack([ds0[i][0] for i in range(n)])
    states = torch.stack([ds0[i][1] for i in range(n)])
    cost_geo, cost_sem = [], []
    B = 512
    for s in range(0, n, B):
        cost_geo.append(
            predict_costs(net_geo, images[s : s + B].to(DEVICE), states[s : s + B].to(DEVICE)).cpu()
        )
        cost_sem.append(
            predict_costs(net_sem, images[s : s + B].to(DEVICE), states[s : s + B].to(DEVICE)).cpu()
        )
    cost_geo = torch.cat(cost_geo).numpy()
    cost_sem = torch.cat(cost_sem).numpy()

    cross_mask = np.zeros((n, 5), dtype=bool)
    trajs_all = []
    for i in range(n):
        crosses, trajs = spline_crosses_disk(
            np.asarray(ds0._pos_start_list[i]),
            np.asarray(ds0._vel_start_list[i]),
            np.asarray(ds0._pos_end_list[i]),  # (5,2)
            np.asarray(ds0._vel_end_list[i]),
        )
        cross_mask[i] = crosses
        trajs_all.append(trajs)

    n_cross_samples = int((cross_mask.any(axis=1)).sum())
    n_cross_cand = int(cross_mask.sum())
    log(f"穿盘样本数(至少1条候选穿盘): {n_cross_samples}/{n}")
    log(f"穿盘候选数: {n_cross_cand}/{n * 5}")

    delta = cost_sem - cost_geo
    if n_cross_cand:
        log(
            f"穿盘候选预测 cost 变化 Δ = sem - geo: "
            f"mean={delta[cross_mask].mean():.3f}, median={np.median(delta[cross_mask]):.3f}, "
            f"p90={np.percentile(delta[cross_mask], 90):.3f}"
        )
        log(
            f"不穿盘候选预测 cost 变化: mean={delta[~cross_mask].mean():.4f}, "
            f"median={np.median(delta[~cross_mask]):.4f}"
        )

    argmin_geo = cost_geo.argmin(axis=1)
    argmin_sem = cost_sem.argmin(axis=1)
    geo_picks_cross = cross_mask[np.arange(n), argmin_geo]
    n_pick = int(geo_picks_cross.sum())
    log(f"Net-geo 选中轨迹穿盘的样本数: {n_pick}")
    if n_pick:
        flips = (argmin_sem != argmin_geo)[geo_picks_cross]
        log(f"argmin 翻转率(Net-sem 换选非穿盘/其他候选): {flips.mean() * 100:.1f}% ({flips.sum()}/{n_pick})")
        flip_to_safe = flips & (~cross_mask[np.arange(n), argmin_sem])[geo_picks_cross]
        log(f"  其中换选到不穿盘候选: {flip_to_safe.sum()}/{n_pick}")
    log(f"全部样本 argmin 一致率: {(argmin_sem == argmin_geo).mean() * 100:.1f}%")

    # ---------- 3) 可视化 ----------
    log("\n=== 可视化 ===")
    make_grid_figure(ds0, cost_geo, cost_sem, cross_mask, trajs_all, geo_picks_cross, tag, g_geo)
    make_delta_hist(delta, cross_mask, tag)

    with open(os.path.join(DEMO_DIR, f"logs/eval_metrics_{tag}.txt"), "w") as f:
        f.write("\n".join(log_lines))


def make_grid_figure(ds0, cost_geo, cost_sem, cross_mask, trajs_all, geo_picks_cross, tag, group):
    import rasterio

    n = len(ds0)
    # 选 Net-geo 选中穿盘轨迹的样本, 按 Δcost 排序挑 9 个典型帧
    cand_idx = np.where(geo_picks_cross)[0]
    scored = sorted(
        cand_idx,
        key=lambda i: cost_sem[i].max() - cost_geo[i][cross_mask[i]].min(),
        reverse=True,
    )
    picked = scored[:9]
    with rasterio.open(os.path.join(DEMO_DIR, f"data/{group}/Scene_0/map.tif")) as tif:
        bounds = tif.bounds
    from diablo_python.geotiff import GeoTiffCostLut, GeoTiffReader

    reader = GeoTiffReader(
        os.path.join(DEMO_DIR, f"data/{group}/Scene_0/map.tif"), 2, 3
    )
    lut = GeoTiffCostLut(reader)
    lut.bake_lut(inflation_radius=0.3)
    cost_bg = np.clip(lut.cost, 0, 1)

    fig, axes = plt.subplots(3, 3, figsize=(17, 16))
    for ax, i in zip(axes.ravel(), picked):
        pos = np.asarray(ds0._pos_start_list[i])
        extent_half = 12
        ax.imshow(
            cost_bg,
            extent=(bounds.left, bounds.right, bounds.bottom, bounds.top),
            cmap="viridis",
            origin="upper",
            vmin=0,
            vmax=1,
        )
        ax.add_patch(
            plt.Circle((CX, CY), DISK_R, color="red", fill=True, alpha=0.35, zorder=5)
        )
        ax.add_patch(plt.Circle((CX, CY), DISK_R, color="red", fill=False, lw=1.5, zorder=6))
        for j in range(5):
            px, py = trajs_all[i][j]
            color = "orange" if cross_mask[i][j] else "cyan"
            lw = 2.5 if j in (cost_geo[i].argmin(), cost_sem[i].argmin()) else 1.0
            ax.plot(px, py, color=color, lw=lw, alpha=0.9 if lw > 1 else 0.5)
        ag, as_ = cost_geo[i].argmin(), cost_sem[i].argmin()
        ax.plot(*trajs_all[i][ag][0][-1:], *trajs_all[i][ag][1][-1:], "v", color="blue", ms=10, zorder=7)
        ax.plot(*trajs_all[i][as_][0][-1:], *trajs_all[i][as_][1][-1:], "^", color="magenta", ms=10, zorder=7)
        ax.plot(pos[0], pos[1], "w*", ms=12, zorder=8)
        ax.set_xlim(pos[0] - extent_half, pos[0] + extent_half)
        ax.set_ylim(pos[1] - extent_half, pos[1] + extent_half)
        ax.set_aspect("equal")
        costs_g = np.array2string(cost_geo[i], precision=1, separator=" ")
        costs_s = np.array2string(cost_sem[i], precision=1, separator=" ")
        ax.set_title(
            f"sample {i}\ngeo:{costs_g} -> pick {ag}\nsem:{costs_s} -> pick {as_}",
            fontsize=7,
        )
    fig.suptitle(
        f"red disk=semantic puddle | orange=crossing cand, cyan=safe cand | "
        f"▼blue=Net-geo pick, ▲magenta=Net-sem pick | bg=geometry cost ({tag})"
    )
    fig.tight_layout()
    out = os.path.join(DEMO_DIR, f"figures/eval_traj_grid_{tag}.png")
    fig.savefig(out, dpi=100, bbox_inches="tight")
    print("saved", out)


def make_delta_hist(delta, cross_mask, tag):
    fig, ax = plt.subplots(figsize=(8, 5))
    if cross_mask.sum():
        ax.hist(
            delta[cross_mask], bins=40, alpha=0.8, label=f"crossing ({cross_mask.sum()})"
        )
    ax.hist(
        delta[~cross_mask],
        bins=40,
        alpha=0.6,
        label=f"non-crossing ({(~cross_mask).sum()})",
    )
    ax.set_yscale("log")
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("Δ predicted cost (Net-sem - Net-geo)")
    ax.set_ylabel("count")
    ax.legend()
    ax.set_title("Predicted cost change after semantic fine-tune")
    out = os.path.join(DEMO_DIR, f"figures/eval_cost_delta_hist_{tag}.png")
    fig.savefig(out, dpi=100, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
