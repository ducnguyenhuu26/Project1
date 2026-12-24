"""Generate 4 publication-quality figures for the SOICTERRA Project 1 report (Clean v2 + Grid Search)."""
import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).parent / "figures"
DATA_DIR = Path(__file__).parent / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def make_fig1():
    datasets = ["mostafaabla\n(3.000)", "vn_test\n(608)", "ak_rw\n(2.800)", "RealWaste\n(2.000)"]
    methods = [
        ("1. YOLO26s v8 Only (Baseline)", [88.67, 81.41, 56.82, 42.35], "#1f77b4"),
        ("2. YOLO + CLIP Support-Only", [88.67, 81.41, 56.82, 42.35], "#ff7f0e"),
        ("3. Soft-Prior (α=0,025, No Reject)", [94.57, 91.12, 81.93, 50.10], "#2ca02c"),
        ("4. Soft-Prior + Unknown Gate (Fair)", [94.57, 91.12, 81.93, 50.10], "#d62728"),
        ("5. Unknown-Gated (6cls_plus_ood, Y=1,0)", [90.07, 83.39, 66.75, 44.15], "#9467bd"),
        ("6. Unknown-Gated (6cls_only — Base, Y=1,0)", [90.77, 84.21, 67.25, 46.05], "#8c564b"),
        ("7. Unknown-Gated (6cls_only — Prod, Y=0,85)", [90.57, 83.55, 63.14, 45.65], "#e377c2"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.5), gridspec_kw={"width_ratios": [1.2, 1.0]})

    x = np.arange(len(datasets))
    w = 0.115
    for i, (label, vals, color) in enumerate(methods):
        offset = (i - 3.0) * w
        ax1.bar(x + offset, vals, width=w, label=label, color=color, edgecolor="white", linewidth=0.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets, fontsize=9.4)
    ax1.set_ylabel("Độ chính xác 6 lớp (%)", fontsize=10)
    ax1.set_ylim(0, 122)
    ax1.set_title("(a) Độ chính xác 6 lớp — 7 phương án (8.408 ảnh)", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cbd5e1")

    labels_b = ["2. Support\nOnly", "3. SP\nNoRej", "4. SP\n+Gate", "5. +OOD\n(Y=1,0)", "6. Base\n(Y=1,0)", "7. Prod\n(Y=0,85)"]
    ood_block = [89.49, 0.0, 69.09, 54.07, 81.23, 85.86]
    in_unk = [44.09, 0.0, 30.26, 35.88, 37.89, 39.75]

    xb = np.arange(len(labels_b))
    wb = 0.36
    b1 = ax2.bar(xb - wb / 2, ood_block, width=wb, label="OOD Block Rate (% — 799 ảnh)", color="#2563eb", edgecolor="white", linewidth=0.5)
    b2 = ax2.bar(xb + wb / 2, in_unk, width=wb, label="In-Domain Unknown Rate (%)", color="#f59e0b", edgecolor="white", linewidth=0.5)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.4,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=6.9,
                color="#1e293b",
                fontweight="bold",
            )

    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b, fontsize=8.4)
    ax2.set_ylabel("Tỷ lệ (%)", fontsize=10)
    ax2.set_ylim(0, 112)
    ax2.set_title("(b) Đánh đổi từ chối OOD vs tỷ lệ UNKNOWN trên rác thường", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cbd5e1")

    plt.tight_layout(w_pad=2.2)
    out = OUT_DIR / "fig1_method_comparison.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig2():
    configs = [
        "P0. Production\n(Y=0,85)",
        "P1. No Conf Cap\n(Y=1,0)",
        "P2. Stricter\n(M=0,10)",
        "P3. Looser\n(M=0,04)",
        "P4. No Margin\n(M=0,00)",
        "P5. No Generic\nAnchor",
        "P6. No Non-Waste\nGuard",
        "P7. No Unknown\nGate (Y=0,85)",
    ]
    helped = [314, 451, 263, 360, 364, 315, 314, 337]
    hurt = [1, 5, 0, 9, 32, 1, 1, 1]
    w2w = [13, 13, 9, 36, 39, 13, 13, 13]

    fig, ax = plt.subplots(figsize=(13.6, 5.4))
    x = np.arange(len(configs))
    w = 0.25

    b_help = ax.bar(x - w, helped, width=w, label="Helped — Sai→Đúng (ảnh)", color="#16a34a", edgecolor="white", linewidth=0.5)
    b_hurt = ax.bar(x, hurt, width=w, label="Hurt — Đúng→Sai (ảnh)", color="#dc2626", edgecolor="white", linewidth=0.5)
    b_w2w = ax.bar(x + w, w2w, width=w, label="Wrong→Wrong (ảnh)", color="#64748b", edgecolor="white", linewidth=0.5)

    for bars, color in ((b_help, "#14532d"), (b_hurt, "#7f1d1d"), (b_w2w, "#334155")):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 6, f"{int(h)}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=color)

    ax.set_xticks(x)
    ax.set_xticklabels(configs, fontsize=8.4)
    ax.set_ylabel("Số ảnh trên tổng 4 bộ dữ liệu (8.408 ảnh)", fontsize=10)
    ax.set_ylim(0, 520)
    ax.set_title("Ablation 5 chốt & neo quanh Production (ViT-B-32, Y=0,85, T=0,28)", fontsize=11.5, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cbd5e1")

    plt.tight_layout()
    out = OUT_DIR / "fig2_guard_ablation.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig3():
    pts = [
        ("1. YOLO Only", 100.00, 0.00, "#1f77b4", (-105, 8), "o", 120),
        ("2. Support-Only", 55.91, 90.36, "#ff7f0e", (-92, -38), "o", 120),
        ("3. Soft-Prior (No Reject)", 100.00, 13.02, "#2ca02c", (-150, 12), "o", 120),
        ("4. Soft-Prior + Gate (Fair)", 69.74, 77.72, "#d62728", (14, -22), "o", 120),
        ("5. 6cls_plus_ood (Y=1,0)", 64.12, 86.86, "#9467bd", (20, 26), "o", 120),
        ("6. Base 6cls_only (Y=1,0)", 62.11, 85.73, "#8c564b", (-130, -56), "o", 120),
        ("7. Production (Y=0,85)", 60.25, 87.36, "#e11d48", (-45, 36), "*", 260),
    ]

    fig, ax = plt.subplots(figsize=(10.6, 5.4))
    for name, cov, safe, color, (dx, dy), marker, size in pts:
        ax.scatter(cov, safe, s=size, color=color, marker=marker, edgecolor="white", linewidth=1.2, zorder=4)
        ax.annotate(
            f"{name}\n({cov:.1f}%, {safe:.1f}%)",
            (cov, safe),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.9,
            fontweight="bold" if name.startswith("7.") else "normal",
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=color, alpha=0.92, linewidth=0.9),
            arrowprops=dict(arrowstyle="-", color=color, lw=0.8, alpha=0.75),
            zorder=5,
        )

    ax.set_xlabel("Matched Coverage trên In-Domain (%)", fontsize=10)
    ax.set_ylabel("Safe OOD Stream Rate (%) — không rơi về Tái chế", fontsize=10)
    ax.set_title("Cân bằng Độ phủ nhận diện (In-Domain) vs Xử lý OOD an toàn", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlim(43, 105)
    ax.set_ylim(-6, 108)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)

    plt.tight_layout()
    out = OUT_DIR / "fig3_coverage_vs_ood.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig4():
    grid_csv = DATA_DIR / "grid_search_2ab_dev_v2.csv"
    cmp_csv = DATA_DIR / "grid_search_dev_vs_heldout_v2.csv"
    with grid_csv.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    with cmp_csv.open(encoding="utf-8") as fh:
        cmp_rows = [r for r in csv.DictReader(fh) if r["split"] == "dev_50%"]

    in_unk = np.array([float(r["in_unknown_rate_pct"]) for r in rows])
    ood_blk = np.array([float(r["ood_block_rate_pct"]) for r in rows])
    acc = np.array([float(r["macro_4ds_acc_pct"]) for r in rows])
    is_par = np.array([r["is_pareto"] == "True" for r in rows])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.8), gridspec_kw={"width_ratios": [1.18, 1.0]})

    sc = ax1.scatter(in_unk, ood_blk, c=acc, cmap="viridis", s=24, alpha=0.56, edgecolors="none", zorder=2)
    cbar = plt.colorbar(sc, ax=ax1, pad=0.02)
    cbar.set_label("6-Class Acc TB 4 (%)", fontsize=9.5)

    ax1.scatter(
        in_unk[is_par],
        ood_blk[is_par],
        facecolors="none",
        edgecolors="#0f172a",
        linewidths=1.0,
        s=48,
        label=f"Biên Pareto ({int(is_par.sum())} điểm)",
        zorder=3,
    )

    marker_styles = [
        ("Current Prod (Ref)", "*", 260, "#dc2626", "Current Prod / PA1", 6),
        ("Grid-C (Balanced Acc + OOD)", "^", 120, "#16a34a", "Grid-C (Balanced)", 7),
        ("Grid-B (Precision-First Max Sep)", "s", 92, "#7c3aed", "Grid-B (PF Max Sep)", 8),
        ("Grid-A (Precision-First Max Acc)", "D", 64, "#2563eb", "Grid-A (PF Max Acc)", 9),
    ]
    for cfg_name, mk, sz, col, leg_lbl, zord in marker_styles:
        hit = [r for r in cmp_rows if r["config"] == cfg_name]
        if hit:
            hr = hit[0]
            tx_s = "tx" if hr["textile_offset"] == "True" else "no-tx"
            ax1.scatter(
                [float(hr["in_unknown_rate_pct"])],
                [float(hr["ood_block_rate_pct"])],
                marker=mk,
                s=sz,
                c=col,
                edgecolors="white",
                linewidths=0.9,
                zorder=zord,
                label=f"{leg_lbl} ({float(hr['min_raw']):.2f}, {tx_s}, T={float(hr['t_other']):.2f}, M={float(hr['m_margin']):.2f}, Y={float(hr['t_yconf']):.2f})",
            )

    ax1.set_xlabel("In-Domain Unknown Rate trên dev (%)", fontsize=10)
    ax1.set_ylabel("OOD Block Rate trên dev (%)", fontsize=10)
    ax1.set_title(f"(a) {len(rows)} tổ hợp Grid Search trên dev (50%) & biên Pareto", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.set_axisbelow(True)
    ax1.legend(fontsize=7.1, loc="lower right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

    sl = [
        r for r in rows
        if abs(float(r["min_raw"]) - 0.25) < 1e-6
        and r["textile_offset"] == "True"
        and abs(float(r["t_other"]) - 0.28) < 1e-6
    ]
    m_vals = sorted({float(r["m_margin"]) for r in sl})
    y_vals = sorted({float(r["t_yconf"]) for r in sl})
    hmap = np.full((len(m_vals), len(y_vals)), np.nan)
    cell_txt = {}
    for r in sl:
        mi = m_vals.index(float(r["m_margin"]))
        yi = y_vals.index(float(r["t_yconf"]))
        ob = float(r["ood_block_rate_pct"])
        hmap[mi, yi] = ob
        cell_txt[(mi, yi)] = f"{int(r['helped'])}:{int(r['hurt'])}\n{ob:.1f}%"

    im = ax2.imshow(hmap, cmap="YlGnBu", aspect="auto")
    cbar2 = plt.colorbar(im, ax=ax2, pad=0.02)
    cbar2.set_label("OOD Block Rate (%)", fontsize=9.5)
    ax2.set_xticks(np.arange(len(y_vals)))
    ax2.set_xticklabels([f"{y:.2f}" for y in y_vals], fontsize=8.8)
    ax2.set_yticks(np.arange(len(m_vals)))
    ax2.set_yticklabels([f"{m:.2f}" for m in m_vals], fontsize=8.8)
    ax2.set_xlabel("Trần độ tin cậy YOLO (Y_cap)", fontsize=10)
    ax2.set_ylabel("Biên áp đảo lớp mới (M_margin)", fontsize=10)
    ax2.set_title("(b) Lát cắt dev: M_margin × Y_cap (min_raw=0,25, tx=0,24, T=0,28)\nô: Helped:Hurt / OOD Blk% · khung đỏ: Prod (M=0,08, Y=0,85)", fontsize=10.1, fontweight="bold", pad=10)

    mid = (float(np.nanmin(hmap)) + float(np.nanmax(hmap))) / 2.0
    for (mi, yi), txt in cell_txt.items():
        tcol = "white" if hmap[mi, yi] > mid else "#0f172a"
        ax2.text(yi, mi, txt, ha="center", va="center", fontsize=7.6, color=tcol, fontweight="bold")

    pm = m_vals.index(0.08)
    py = y_vals.index(0.85)
    ax2.add_patch(plt.Rectangle((py - 0.5, pm - 0.5), 1.0, 1.0, fill=False, edgecolor="#dc2626", linewidth=2.6))

    plt.tight_layout(w_pad=2.0)
    out = OUT_DIR / "fig4_grid_search_pareto.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
