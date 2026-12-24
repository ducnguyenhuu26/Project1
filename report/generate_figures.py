"""Generate 9 publication-quality RGB JPEG figures for the SOICTERRA Project 1 report (fast Overleaf compile)."""
import csv
import io
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image

OUT_DIR = Path(__file__).parent / "figures"
DATA_DIR = Path(__file__).parent / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def save_fast_jpg(fig, stem: str, dpi: int = 140) -> Path:
    """Render matplotlib figure as crisp 4:4:4 RGB JPEG (no alpha) for instant pdfLaTeX /DCTDecode embedding."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    with Image.open(buf) as im:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
            rgb = bg
        else:
            rgb = im.convert("RGB")
        out = OUT_DIR / f"{stem}.jpg"
        rgb.save(out, format="JPEG", quality=85, subsampling=0, optimize=True)
        size_kb = out.stat().st_size / 1024.0
        print(f"Saved {out.name}: {rgb.size[0]}x{rgb.size[1]} RGB {size_kb:.1f} KB")
        return out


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
    save_fast_jpg(fig, "fig1_method_comparison", dpi=140)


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
    save_fast_jpg(fig, "fig2_guard_ablation", dpi=140)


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
    save_fast_jpg(fig, "fig3_coverage_vs_ood", dpi=140)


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
    save_fast_jpg(fig, "fig4_grid_search_pareto", dpi=140)


def make_fig_yolo_val():
    classes_lbl = ["Plastic", "Paper", "Metal", "Glass", "Organic", "Textile"]
    val_p = [91.70, 77.07, 79.76, 87.43, 79.55, 89.27]
    val_r = [77.50, 57.00, 80.82, 58.71, 60.79, 93.64]
    val_map50 = [87.09, 66.51, 83.58, 67.89, 68.63, 97.12]
    val_map5095 = [68.61, 51.15, 62.98, 52.95, 39.02, 88.87]

    with (DATA_DIR / "yolo_v8_per_class_8408.csv").open(encoding="utf-8") as fh:
        ext_rows = list(csv.DictReader(fh))
    ext_rec = [float(r["recall_pct"]) for r in ext_rows]
    ext_f1 = [float(r["f1_pct"]) for r in ext_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.6), gridspec_kw={"width_ratios": [1.22, 1.0]})

    x = np.arange(len(classes_lbl))
    w = 0.19
    series = [
        ("Precision", val_p, "#1d4ed8"),
        ("Recall", val_r, "#0ea5e9"),
        ("mAP@0.5", val_map50, "#16a34a"),
        ("mAP@0.5:0.95", val_map5095, "#f59e0b"),
    ]
    for i, (lbl, vals, col) in enumerate(series):
        bars = ax1.bar(x + (i - 1.5) * w, vals, width=w, label=lbl, color=col, edgecolor="white", linewidth=0.5)
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.0f}", ha="center", va="bottom", fontsize=6.4, color="#1e293b", fontweight="bold")

    ax1.axhline(78.47, color="#15803d", linestyle="--", linewidth=1.1, alpha=0.85, label="TB mAP@0.5 (78,47%)")
    ax1.axhline(60.60, color="#b45309", linestyle=":", linewidth=1.2, alpha=0.9, label="TB mAP@0.5:0.95 (60,60%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(classes_lbl, fontsize=9.6, fontweight="bold")
    ax1.set_ylabel("Chỉ số (%)", fontsize=10)
    ax1.set_ylim(0, 118)
    ax1.set_title("(a) YOLO26s v8 trên tập val nội bộ (1.745 ảnh / 8.548 objects)", fontsize=10.8, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper center", ncol=3, fontsize=7.4, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cbd5e1")

    w2 = 0.25
    b_val = ax2.bar(x - w2, val_map50, width=w2, label="Val nội bộ — mAP@0.5", color="#16a34a", edgecolor="white", linewidth=0.5)
    b_f1 = ax2.bar(x, ext_f1, width=w2, label="4 tập ngoài — F1 (8.408 ảnh)", color="#7c3aed", edgecolor="white", linewidth=0.5)
    b_rec = ax2.bar(x + w2, ext_rec, width=w2, label="4 tập ngoài — Recall (8.408 ảnh)", color="#dc2626", edgecolor="white", linewidth=0.5)

    for bars in (b_val, b_f1, b_rec):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.1, f"{h:.0f}", ha="center", va="bottom", fontsize=6.4, color="#1e293b", fontweight="bold")

    ax2.annotate(
        "Domain shift\n(1 nguồn train)",
        xy=(5 + w2, 47.0),
        xytext=(3.95, 102),
        fontsize=7.6,
        fontweight="bold",
        color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#fef2f2", edgecolor="#dc2626", linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.0),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(classes_lbl, fontsize=9.6, fontweight="bold")
    ax2.set_ylabel("Tỷ lệ (%)", fontsize=10)
    ax2.set_ylim(0, 118)
    ax2.set_title("(b) Chênh lệch nội bộ (val) vs ngoài miền (4 tập, zero-shot)", fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cbd5e1")

    plt.tight_layout(w_pad=2.0)
    save_fast_jpg(fig, "fig_yolo_val_perclass", dpi=140)


def make_fig_yolo_cm():
    with (DATA_DIR / "yolo_v8_confusion_8408.csv").open(encoding="utf-8") as fh:
        cm_rows = list(csv.DictReader(fh))
    with (DATA_DIR / "yolo_v8_per_class_8408.csv").open(encoding="utf-8") as fh:
        ext_rows = list(csv.DictReader(fh))

    row_labels = [r["gt_class"].capitalize() for r in cm_rows]
    col_keys = ["plastic", "paper", "metal", "glass", "organic", "textile", "MISS"]
    col_labels = ["Plastic", "Paper", "Metal", "Glass", "Organic", "Textile", "MISS"]
    counts = np.array([[int(r[k]) for k in col_keys] for r in cm_rows], dtype=int)
    row_sums = counts.sum(axis=1, keepdims=True)
    pct = counts / np.maximum(1, row_sums) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 5.8), gridspec_kw={"width_ratios": [1.18, 1.0]})

    im = ax1.imshow(pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    cbar = plt.colorbar(im, ax=ax1, pad=0.02)
    cbar.set_label("Tỷ lệ theo hàng (%)", fontsize=9.5)
    ax1.set_xticks(np.arange(len(col_labels)))
    ax1.set_xticklabels(col_labels, fontsize=9.0, fontweight="bold")
    ax1.set_yticks(np.arange(len(row_labels)))
    ax1.set_yticklabels([f"{lbl}\n(n={int(s[0])})" for lbl, s in zip(row_labels, row_sums)], fontsize=8.6, fontweight="bold")
    ax1.set_xlabel("Nhãn dự đoán của YOLO26s v8", fontsize=10)
    ax1.set_ylabel("Nhãn thực tế (Ground Truth)", fontsize=10)
    ax1.set_title("(a) Ma trận nhầm lẫn 6×7 (chuẩn hóa hàng) trên 8.408 ảnh", fontsize=10.8, fontweight="bold", pad=10)

    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):
            tcol = "white" if pct[i, j] >= 52 else "#0f172a"
            ax1.text(j, i, f"{pct[i, j]:.1f}%\n({counts[i, j]})", ha="center", va="center", fontsize=7.0, color=tcol, fontweight="bold")

    classes_lbl = [r["class"].capitalize() for r in ext_rows]
    ds_meta = [
        ("mb_rec", "mostafaabla", "#2563eb"),
        ("vn_rec", "vn_test (3 lớp)", "#16a34a"),
        ("ak_rec", "ak_rw", "#f59e0b"),
        ("rw_rec", "RealWaste", "#dc2626"),
    ]
    from matplotlib.patches import Patch

    x = np.arange(len(classes_lbl))
    w = 0.19
    for idx, (col_key, lbl, color) in enumerate(ds_meta):
        vals = [0.0 if r[col_key] == "" else float(r[col_key]) for r in ext_rows]
        present = [r[col_key] != "" for r in ext_rows]
        for xi, v, ok in zip(x, vals, present):
            if ok:
                ax2.bar(xi + (idx - 1.5) * w, v, width=w, color=color, edgecolor="white", linewidth=0.5)
                ax2.text(xi + (idx - 1.5) * w, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=6.2, color="#1e293b", fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(classes_lbl, fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("YOLO26s v8 Recall (%)", fontsize=10)
    ax2.set_ylim(0, 114)
    ax2.set_title("(b) Recall từng lớp của YOLO26s v8 theo từng bộ dữ liệu ngoài", fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.set_axisbelow(True)
    legend_handles = [Patch(facecolor=col, edgecolor="white", label=lbl) for _, lbl, col in ds_meta]
    ax2.legend(handles=legend_handles, loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cbd5e1")

    plt.tight_layout(w_pad=2.2)
    save_fast_jpg(fig, "fig_yolo_confusion_8408", dpi=140)


def _draw_rbox(ax, cx, cy, w, h, fc, ec, lw=1.6, pad=0.06, rounding=0.14):
    """Draw a rounded rectangle centered at (cx, cy)."""
    patch = FancyBboxPatch(
        (cx - w / 2, cy - h / 2),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size={rounding}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(patch)
    return patch


def _draw_arrow(ax, p1, p2, color="#475569", lw=1.5, ls="-", rad=0.0, ms=13):
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>",
        mutation_scale=ms,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=0,
        shrinkB=0,
        zorder=3,
    )
    ax.add_patch(arr)
    return arr


def make_fig_usecase():
    """Pre-render fig:usecase replacing TikZ for instant Overleaf compilation."""
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    ax.set_xlim(-0.5, 13.0)
    ax.set_ylim(-0.3, 6.3)
    ax.axis("off")

    # Actor on the left
    _draw_rbox(ax, 1.05, 3.0, 2.15, 1.15, fc="#EFF6FF", ec="#1D4ED8", lw=1.8, rounding=0.22)
    ax.text(1.05, 3.0, "Người dùng\ncuối", ha="center", va="center", fontsize=11.0, fontweight="bold", color="#1E293B", zorder=4)

    # 4 use-case ellipses in the middle
    uc_data = [
        (5.05, "Quét ảnh / Dán Ctrl+V\n& Quét lại vùng"),
        (3.68, "Xem Quick Action Card\n& Xác nhận UNKNOWN"),
        (2.32, "Tra cứu & Wizard\n201 món KB"),
        (0.95, "Hỏi Trợ lý AI\n& Xem tin RSS"),
    ]
    uc_cx, uc_rx, uc_ry = 6.0, 2.25, 0.50
    for cy, label in uc_data:
        el = Ellipse((uc_cx, cy), width=uc_rx * 2, height=uc_ry * 2, facecolor="#F8FAFC", edgecolor="#475569", linewidth=1.5, zorder=2)
        ax.add_patch(el)
        ax.text(uc_cx, cy, label, ha="center", va="center", fontsize=9.2, color="#0F172A", linespacing=1.3, zorder=4)
        _draw_arrow(ax, (2.20, 3.0 + (cy - 3.0) * 0.14), (uc_cx - uc_rx - 0.04, cy), color="#475569", lw=1.45)

    # 2 external/runtime boxes on the right
    _draw_rbox(ax, 11.15, 3.68, 2.75, 1.15, fc="#FFFBEB", ec="#B45309", lw=1.7, rounding=0.14)
    ax.text(11.15, 3.68, "CPU Local\n(YOLO + CLIP + KB)", ha="center", va="center", fontsize=9.6, fontweight="bold", color="#1E293B", linespacing=1.35, zorder=4)

    _draw_rbox(ax, 11.15, 0.95, 2.75, 1.15, fc="#FFFBEB", ec="#B45309", lw=1.7, rounding=0.14)
    ax.text(11.15, 0.95, "Dịch vụ ngoài (tùy chọn)\nGroq API / RSS", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1E293B", linespacing=1.35, zorder=4)

    # Dashed connections to runtime / external services
    _draw_arrow(ax, (uc_cx + uc_rx + 0.04, 5.05), (9.70, 4.02), color="#475569", lw=1.4, ls="--")
    _draw_arrow(ax, (uc_cx + uc_rx + 0.04, 3.68), (9.70, 3.68), color="#475569", lw=1.4, ls="--")
    _draw_arrow(ax, (uc_cx + uc_rx + 0.04, 2.32), (9.70, 3.34), color="#475569", lw=1.4, ls="--")
    _draw_arrow(ax, (uc_cx + uc_rx + 0.04, 0.95), (9.70, 0.95), color="#475569", lw=1.4, ls="--")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    save_fast_jpg(fig, "fig_usecase", dpi=150)


def make_fig_arch():
    """Pre-render fig:arch 4-tier architecture diagram replacing TikZ."""
    fig, ax = plt.subplots(figsize=(12.2, 10.2))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 10.2)
    ax.axis("off")

    cx = 6.1
    fw = 10.8  # full box width
    fh = 0.94  # full box height

    tiers = [
        (9.35, "#F8FAFC", "#475569", "Tầng 0: Admission Control & Chuẩn hóa (main.py, admission.py)", "JPEG/PNG/WebP ≤10 MB, ≤24 MP · EXIF transpose · BoundedSemaphore(2) · SHA-256 Manifest"),
        (7.90, "#EFF6FF", "#1D4ED8", "Tầng 1: Stage 1 YOLO26s (services.py)", "1 lượt conf=0,15 (imgsz=640) → Primary (≥0,35) / Recovery (0,15–0,35, tối đa 3 box)"),
        (6.45, "#EFF6FF", "#1D4ED8", "Hậu xử lý hình học & Recovery Tier-1", "merge_organic_clusters (DFS) · dedupe_cross_class_overlaps (IoU≥0,70 + CLIP arbiter)"),
        (5.00, "#FFFBEB", "#B45309", "Tầng 2A: CLIP ViT-B-32 Support-Only + Hierarchical Stream (clip_classifier.py)", "Dual-Scale Letterbox (0,06/0,24; 0,65/0,35) · 77 prototypes · Softmax τ=65 · textile=0,24"),
    ]
    for cy, fc, ec, title, sub in tiers:
        _draw_rbox(ax, cx, cy, fw, fh, fc=fc, ec=ec, lw=1.7, rounding=0.12)
        ax.text(cx, cy + 0.17, title, ha="center", va="center", fontsize=10.3, fontweight="bold", color="#0F172A", zorder=4)
        ax.text(cx, cy - 0.19, sub, ha="center", va="center", fontsize=8.85, color="#334155", zorder=4)

    # Vertical arrows through tiers 0..2A
    _draw_arrow(ax, (cx, 8.82), (cx, 8.43))
    _draw_arrow(ax, (cx, 7.37), (cx, 6.98))
    _draw_arrow(ax, (cx, 5.92), (cx, 5.53))

    # Branch row: MATCHED (left) & Stage 2B (right)
    by, bw, bh = 3.22, 4.75, 1.02
    lx, rx = 3.30, 8.90

    _draw_rbox(ax, lx, by, bw, bh, fc="#F0FDF4", ec="#15803D", lw=1.7, rounding=0.12)
    ax.text(lx, by + 0.22, "Chốt MATCHED", ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(lx, by - 0.16, "Giữ nguyên nhãn YOLO\nKhông kích hoạt Override", ha="center", va="center", fontsize=8.9, color="#334155", linespacing=1.28, zorder=4)

    _draw_rbox(ax, rx, by, bw, bh, fc="#FFFBEB", ec="#B45309", lw=1.7, rounding=0.12)
    ax.text(rx, by + 0.22, "Tầng 2B: Unknown-Gated Override", ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(rx, by - 0.16, "Chỉ 6cls_only · 5 chốt (Y ≤ 0,85)\nĐạt: sửa nhóm; Trượt: UNKNOWN + 2C Hint", ha="center", va="center", fontsize=8.8, color="#334155", linespacing=1.28, zorder=4)

    # Orthogonal split from 2A down to MATCHED and 2B
    split_y = 4.18
    ax.plot([cx, cx], [4.47, split_y], color="#475569", lw=1.55, zorder=2)
    ax.plot([lx, rx], [split_y, split_y], color="#475569", lw=1.55, zorder=2)
    _draw_arrow(ax, (lx, split_y), (lx, by + bh / 2 + 0.06))
    _draw_arrow(ax, (rx, split_y), (rx, by + bh / 2 + 0.06))
    ax.text(4.65, split_y + 0.13, "Đạt", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#15803D", bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.95), zorder=5)
    ax.text(7.55, split_y + 0.13, "UNKNOWN", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#B45309", bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.95), zorder=5)

    # Tier 3 & Tier 4 boxes
    _draw_rbox(ax, cx, 1.92, fw, fh, fc="#F0FDF4", ec="#15803D", lw=1.7, rounding=0.12)
    ax.text(cx, 1.92 + 0.17, "Tầng 3: Deterministic KB & Quick Action Card (recommendations.py, quick_advice.py)", ha="center", va="center", fontsize=10.1, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(cx, 1.92 - 0.19, "201 món / 16 nhóm / 9 luồng + trạng thái unknown trung tính (không mặc định tái chế) · quick_chips 1 chạm", ha="center", va="center", fontsize=8.75, color="#334155", zorder=4)

    _draw_rbox(ax, cx, 0.62, fw, fh - 0.04, fc="#FEF2F2", ec="#B42318", lw=1.7, rounding=0.12)
    ax.text(cx, 0.62 + 0.16, "Tầng 4 & Giao diện: FastAPI + React/Vite + Grounded Chat (Groq/KB) + RSS News", ha="center", va="center", fontsize=10.1, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(cx, 0.62 - 0.18, "Minh bạch dấu vết Stage 1 → Stage 2 · Cảnh báo đỏ OOD nguy hại · 13 REST Endpoints", ha="center", va="center", fontsize=8.85, color="#334155", zorder=4)

    # Merge arrows from MATCHED and 2B into Tier 3, then Tier 3 -> Tier 4
    _draw_arrow(ax, (lx, by - bh / 2 - 0.06), (lx, 1.92 + fh / 2 + 0.07))
    _draw_arrow(ax, (rx, by - bh / 2 - 0.06), (rx, 1.92 + fh / 2 + 0.07))
    _draw_arrow(ax, (cx, 1.92 - fh / 2 - 0.06), (cx, 0.62 + (fh - 0.04) / 2 + 0.07))

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    save_fast_jpg(fig, "fig_arch", dpi=150)


def make_fig_flow():
    """Pre-render fig:flow sequential scan pipeline replacing TikZ."""
    fig, ax = plt.subplots(figsize=(13.2, 2.85))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 2.85)
    ax.axis("off")

    steps = [
        ("1. Frontend", "Upload / Ctrl+V\n(timeout 60s)"),
        ("2. FastAPI", "Semaphore(2)\nEXIF, ≤10 MB"),
        ("3. YOLO26s", "conf=0,15\nPrimary/Recovery"),
        ("4. Hậu xử lý", "Merge organic\nDedupe IoU≥0,70"),
        ("5. CLIP + KB", "2A/2B/2C\nQuick Card (1→7)"),
    ]
    bw, bh = 2.08, 1.18
    cy = 1.78
    xs = [1.30, 3.95, 6.60, 9.25, 11.90]

    for i, (x, (title, sub)) in enumerate(zip(xs, steps)):
        _draw_rbox(ax, x, cy, bw, bh, fc="#F8FAFC", ec="#1D4ED8", lw=1.7, rounding=0.11)
        ax.text(x, cy + 0.28, title, ha="center", va="center", fontsize=10.3, fontweight="bold", color="#0F172A", zorder=4)
        ax.text(x, cy - 0.16, sub, ha="center", va="center", fontsize=8.9, color="#334155", linespacing=1.32, zorder=4)
        if i < len(xs) - 1:
            _draw_arrow(ax, (x + bw / 2 + 0.06, cy), (xs[i + 1] - bw / 2 - 0.06, cy), color="#475569", lw=1.6, ms=13)

    # Dashed green feedback arrow from step 5 bottom to step 1 bottom
    fb_y = 0.56
    ax.plot([xs[-1], xs[-1]], [cy - bh / 2 - 0.06, fb_y], color="#15803D", lw=1.7, ls="--", zorder=2)
    ax.plot([xs[-1], xs[0]], [fb_y, fb_y], color="#15803D", lw=1.7, ls="--", zorder=2)
    _draw_arrow(ax, (xs[0], fb_y), (xs[0], cy - bh / 2 - 0.07), color="#15803D", lw=1.7, ls="--", ms=13)
    ax.text(
        (xs[0] + xs[-1]) / 2,
        fb_y - 0.14,
        "Trả ScanResponse JSON (box, dấu vết, quick_card, cross_class_hint)",
        ha="center",
        va="top",
        fontsize=9.1,
        fontweight="bold",
        color="#15803D",
        zorder=4,
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    save_fast_jpg(fig, "fig_flow", dpi=150)


if __name__ == "__main__":
    make_fig_usecase()
    make_fig_arch()
    make_fig_flow()
    make_fig_yolo_val()
    make_fig_yolo_cm()
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
