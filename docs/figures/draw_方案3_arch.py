#!/usr/bin/env python
"""方案3 system architecture figure: (a) System Overview, (b) Network Detail. v2"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_PNG = "/home/admin0/YOPO-Rally-Whole/yopo-vlm-sys2/docs/figures/方案3-架构图.png"
OUT_PDF = "/home/admin0/YOPO-Rally-Whole/yopo-vlm-sys2/docs/figures/方案3-架构图.pdf"

C_EDGE   = "#3a3a3a"
C_TEXT   = "#1a1a1a"
C_SLOWBG = "#e9f1fa"
C_SLOWE  = "#c3d5ea"
C_FASTBG = "#ecf6ec"
C_FASTE  = "#c6dfc6"
C_ORANGE = "#d9820b"
C_ORANGE_BG = "#fdecd4"
C_GRAY   = "#6b6b6b"
C_BLUE_E = "#4a7ebb"
C_GREEN_E= "#5a9a5a"

FS     = 8.2
FS_SM  = 7.2
FS_T   = 7.2
FS_TTL = 10.5
MONO   = "DejaVu Sans Mono"

def box(ax, x, y, w, h, text, fc="white", ec=C_EDGE, fs=FS, lw=1.1,
        weight="normal", zorder=3):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle="round,pad=0.02,rounding_size=0.8",
                       fc=fc, ec=ec, lw=lw, zorder=zorder)
    ax.add_patch(p)
    if text:
        ax.text(x + w/2, y + h/2, text, ha="center", va="center",
                fontsize=fs, color=C_TEXT, weight=weight, zorder=zorder+1,
                linespacing=1.35)

def tensor_label(ax, x, y, text, color=C_GRAY, fs=FS_T, ha="center"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=fs,
            family=MONO, color=color, zorder=5)

def arrow(ax, p1, p2, dashed=False, color=C_EDGE, lw=1.4, rad=0.0,
          zorder=2, arrowstyle="-|>", ms=11):
    a = FancyArrowPatch(p1, p2, arrowstyle=arrowstyle, mutation_scale=ms,
                        lw=lw, color=color, zorder=zorder,
                        linestyle=(0, (4, 3)) if dashed else "solid",
                        connectionstyle=f"arc3,rad={rad}",
                        shrinkA=1.5, shrinkB=1.5)
    ax.add_patch(a)

fig = plt.figure(figsize=(14, 7.6))
axA = fig.add_axes([0.005, 0.005, 0.545, 0.99])
axB = fig.add_axes([0.555, 0.005, 0.44, 0.99])
for ax in (axA, axB):
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.axis("off")

# ================= Panel (a) =================
ax = axA
ax.text(1, 99.5, "(a) System Overview", fontsize=FS_TTL, weight="bold",
        ha="left", va="top", color=C_TEXT)

# background regions
box(ax, 2, 63, 96, 33.5, "", fc=C_SLOWBG, ec=C_SLOWE, lw=1.0, zorder=1)
box(ax, 2, 0.5, 96, 60.5, "", fc=C_FASTBG, ec=C_FASTE, lw=1.0, zorder=1)
ax.text(4, 94.6, "Slow system — semantic perception (async, ~0.2 s)",
        fontsize=FS_SM, color=C_BLUE_E, weight="bold", ha="left", va="top", zorder=2)
ax.text(17, 59.4, "Fast system — geometric control (10 Hz)",
        fontsize=FS_SM, color=C_GREEN_E, weight="bold", ha="left", va="top", zorder=2)

# slow chain row 1
box(ax, 4, 79, 15, 10, "RGB\nCamera", fs=FS_SM)
box(ax, 23, 78, 20, 12, "Qwen3-VL-4B\n(frozen)", fs=FS_SM)
box(ax, 47, 79, 15, 10, "8×8\nrisk grid", fs=FS_SM)
box(ax, 66, 77.5, 31, 13, "SRA disks\n(world frame, with expiry)", fs=FS_SM)
arrow(ax, (19.5, 84), (22.5, 84), dashed=True, color=C_BLUE_E)
arrow(ax, (43.5, 84), (46.5, 84), dashed=True, color=C_BLUE_E)
arrow(ax, (62.5, 84), (65.5, 84), dashed=True, color=C_BLUE_E)

# slow chain row 2
box(ax, 62, 65, 35, 9, "per-sector aggregation", fs=FS_SM)
box(ax, 10, 64.5, 44, 10, "Semantic Channel  (3,1,5)\n[risk, dist, valid]",
    fc=C_ORANGE_BG, ec=C_ORANGE, lw=1.5, fs=FS_SM, weight="bold")
arrow(ax, (81.5, 77), (79.5, 74.5), dashed=True, color=C_BLUE_E)
arrow(ax, (61.5, 69.5), (54.5, 69.5), dashed=True, color=C_BLUE_E)

# fast rows (shifted right to leave a left lane for the async arrow)
box(ax, 16, 45, 13, 9, "Depth\nCamera", fs=FS_SM)
box(ax, 32, 44, 28, 11, "preprocess\n(/20, inpaint, cosine-correct)", fs=FS_SM)
arrow(ax, (29.5, 49.5), (31.5, 49.5), color=C_GREEN_E)
arrow(ax, (60.5, 49.5), (63.5, 49.5), color=C_GREEN_E, arrowstyle="-")
tensor_label(ax, 69, 49.5, "(1,32,160)")

box(ax, 16, 31, 13, 9, "Odom\n+ Goal", fs=FS_SM)
box(ax, 32, 31, 28, 9, "state transform", fs=FS_SM)
arrow(ax, (29.5, 35.5), (31.5, 35.5), color=C_GREEN_E)
arrow(ax, (60.5, 35.5), (63.5, 35.5), color=C_GREEN_E, arrowstyle="-")
tensor_label(ax, 69, 35.5, "(4,1,5)")

# YOPO core
box(ax, 4, 7, 44, 16, "Semantic-Channel-\nConditioned YOPO\n(10 Hz)",
    fs=FS, weight="bold", ec=C_EDGE, lw=1.6, fc="white")
# async orange arrow down the left lane
arrow(ax, (12, 64), (12, 23.5), dashed=True, color=C_ORANGE, lw=1.7)
ax.text(8.2, 44, "async, cached w/ expiry", fontsize=6.6, color=C_ORANGE,
        ha="center", va="center", rotation=90, zorder=4)
# fast inputs into YOPO top
arrow(ax, (66, 45.5), (36, 23.5), color=C_GREEN_E, rad=-0.12)
arrow(ax, (64, 32), (26, 23.5), color=C_GREEN_E, rad=-0.15)

# output chain
box(ax, 52, 10, 22, 13, "(5,1,5)\n5 candidates ×\n[p_n, p_θ, v_x, v_y, cost]", fs=6.8)
arrow(ax, (48.5, 15.5), (51.5, 16.5), color=C_EDGE)
box(ax, 77, 10, 21, 13, "argmin + hysteresis\n(+ hard-veto fallback)", fs=FS_SM)
arrow(ax, (74.5, 16.5), (76.5, 16.5), color=C_EDGE)
box(ax, 66, 1, 32, 6.5, "/end_state → MPC (20 Hz) → cmd_vel", fs=FS_SM)
arrow(ax, (87, 9.6), (85, 7.9), color=C_EDGE)

# ================= Panel (b) =================
ax = axB
ax.text(1, 99.5, "(b) Network Detail", fontsize=FS_TTL, weight="bold",
        ha="left", va="top", color=C_TEXT)

cD, cS, cSem = 16, 45, 80.5

# inputs
box(ax, 2, 89, 28, 7.5, "Depth", fs=FS_SM)
box(ax, 31, 89, 28, 7.5, "State   [ṽx, ṽy, ĝx, ĝy]", fs=6.6)
box(ax, 63, 89, 35, 7.5, "Semantic   [risk, dist, valid]   (NEW)",
    fc=C_ORANGE_BG, ec=C_ORANGE, lw=1.5, fs=6.6, weight="bold")

# depth branch
box(ax, 2, 71, 28, 12, "CustomResNet18\n(conv1 1-ch,\nno avgpool/fc)", fs=FS_SM)
arrow(ax, (cD, 88.5), (cD, 83.5))
tensor_label(ax, 19, 86, "(B,1,32,160)", ha="left")
box(ax, 2, 55, 28, 8.5, "CBL  512→128", fs=FS_SM)
arrow(ax, (cD, 70.5), (cD, 64))
tensor_label(ax, 19, 67, "(B,512,1,5)", ha="left")

# state branch
box(ax, 31, 66, 28, 9, "CBL  4→32  (1×1)", fs=FS_SM)
arrow(ax, (cS, 88.5), (cS, 75.5))
tensor_label(ax, 48, 82, "(B,4,1,5)", ha="left")

# semantic branch
box(ax, 63, 66, 35, 9, "CBL  3→32  (1×1)   (NEW)",
    fc=C_ORANGE_BG, ec=C_ORANGE, lw=1.5, fs=FS_SM, weight="bold")
arrow(ax, (cSem, 88.5), (cSem, 75.5), color=C_ORANGE)
tensor_label(ax, 77.5, 82, "(B,3,1,5)", color=C_ORANGE, ha="right")

# concat
box(ax, 12, 42, 76, 8.5, "concat (dim=1)", fs=FS)
arrow(ax, (16, 54.5), (24, 51), rad=-0.15)
tensor_label(ax, 27, 53.5, "(B,128,1,5)", ha="left")
arrow(ax, (45, 65.5), (45, 51))
tensor_label(ax, 48, 58, "(B,32,1,5)", ha="left")
arrow(ax, (80.5, 65.5), (72, 51), rad=0.15, color=C_ORANGE)
tensor_label(ax, 84, 58, "(B,32,1,5)", color=C_ORANGE, ha="left")

# head
box(ax, 26, 29, 48, 9, "CBL  192→512   (1st layer re-init)", fs=FS_SM)
arrow(ax, (50, 41.5), (50, 38.5))
tensor_label(ax, 53, 40, "(B,192,1,5)    160 → 192", ha="left")
box(ax, 26, 18, 48, 8, "CBL  512→256", fs=FS_SM)
arrow(ax, (50, 28.5), (50, 26.5))
box(ax, 14, 7, 58, 8.5, "Conv  256→5   +   per-channel activations", fs=FS_SM)
arrow(ax, (50, 17.5), (50, 16))
tensor_label(ax, 43, 4.6, "(B,5,1,5)", color=C_TEXT)

# output annotation block
box(ax, 74.5, 3.5, 24.5, 15, "", fc="#f4f4f4", ec="#cccccc", lw=0.9, zorder=2)
ax.text(76, 16.2, "5 columns = 5 × 18° sectors\n(±45° FOV)\n"
                  "activ: Sigmoid/Tanh/Tanh/\nTanh/Sigmoid\n"
                  "denorm: ×15, ×π/3, ×3,\n×3, ×50",
        fontsize=6.2, ha="left", va="top", color=C_GRAY, linespacing=1.45, zorder=3)

ax.text(50, 1.2, "Params  13.69M → 13.85M  (+1%)", fontsize=FS_SM,
        ha="center", va="bottom", color=C_GRAY, style="italic")

fig.savefig(OUT_PNG, dpi=300, facecolor="white")
fig.savefig(OUT_PDF, facecolor="white")
print("saved")
