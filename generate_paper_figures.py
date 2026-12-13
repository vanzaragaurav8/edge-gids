"""
Publication-Grade Figure Generator for Edge-GIDS
Generates:
1. edge_gids_architecture.png : System & Wide-and-Deep GATv2 Pipeline Diagram
2. pareto_tradeoff.png        : 2-Panel Accuracy-Delay Pareto Frontier & Per-Class F1 Chart
Reads directly from verified CSV deliverables in the repository.
"""

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image


def save_clean_rgb_png(fig, out_path, dpi=200):
    """Saves Matplotlib figure as a strict 8-bit baseline RGB PNG compatible with Overleaf pdflatex/libpng."""
    tmp_path = out_path + ".tmp.png"
    fig.savefig(tmp_path, format="png", dpi=dpi, bbox_inches="tight", facecolor="white", transparent=False)
    plt.close(fig)
    with Image.open(tmp_path) as im:
        rgb = Image.new("RGB", im.size, (255, 255, 255))
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            rgb.paste(rgba, mask=rgba.split()[3])
        else:
            rgb = im.convert("RGB")
        # Save without tEXt/iCCP chunks so strict libpng decoders in pdflatex never fail
        rgb.save(out_path, format="PNG", optimize=True, dpi=(300, 300))
    import os
    os.remove(tmp_path)


def parse_mean_std(val_str):
    """Parses strings like '65.18 ± 0.36' into (mean, std)."""
    s = str(val_str).strip()
    m = re.match(r"([0-9.]+)\s*[±\+\-/]+\s*([0-9.]+)", s)
    if m:
        return float(m.group(1)), float(m.group(2))
    return float(s), 0.0


def generate_architecture_diagram(out_path="edge_gids_architecture.png"):
    fig, ax = plt.subplots(figsize=(15.0, 5.6), dpi=300)
    ax.set_xlim(0, 102)
    ax.set_ylim(0, 43)
    ax.axis("off")

    # Background stage containers
    stage_a = FancyBboxPatch(
        (1.0, 3.5), 35.5, 35.5,
        boxstyle="round,pad=0.6,rounding_size=1.2",
        facecolor="#F4F7FB", edgecolor="#4A6FA5", linewidth=1.6, linestyle="--"
    )
    stage_b = FancyBboxPatch(
        (38.5, 3.5), 62.3, 35.5,
        boxstyle="round,pad=0.6,rounding_size=1.2",
        facecolor="#F7FAF7", edgecolor="#2E6F40", linewidth=1.6, linestyle="--"
    )
    ax.add_patch(stage_a)
    ax.add_patch(stage_b)

    ax.text(18.75, 37.0, "Stage A: Homophily-Filtered Window Graph Constructor",
            ha="center", va="center", fontsize=10.0, fontweight="bold", color="#1E3A5F")
    ax.text(69.65, 37.0, "Stage B: Wide & Deep GATv2 Classifier (105,928 Params | 0.41 MB FP32 / 0.33 MB INT8)",
            ha="center", va="center", fontsize=10.0, fontweight="bold", color="#1B4D2E")

    def draw_box(x, y, w, h, title, subtitle, fc="#FFFFFF", ec="#2B4C7E", title_c="#0F2537", sub_c="#334E68"):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.35,rounding_size=0.9",
            facecolor=fc, edgecolor=ec, linewidth=1.6
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center",
                fontsize=9.4, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center",
                fontsize=8.1, color=sub_c, linespacing=1.28)

    def draw_arrow(x1, y1, x2, y2, color="#2B4C7E", rad=0.0, lw=1.7, ls="-"):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=6,head_width=3.6",
            color=color, linewidth=lw, linestyle=ls
        )
        ax.add_patch(arr)

    # Stage A boxes
    draw_box(
        2.5, 22.8, 14.5, 10.5,
        "Stratified Flow Stream",
        "CICIoT2023 ($d = 39$ features)\nTrain-only StandardScaler\nSliding window $W = 128$",
        fc="#E8EFF8", ec="#3B629B"
    )
    draw_box(
        19.8, 22.8, 15.2, 10.5,
        "Cosine Homophily Graph",
        "$\\mathbf{S} = \\hat{\\mathbf{X}}_w \\hat{\\mathbf{X}}_w^\\top$\nEdge if $(S_{ij} \\geq 0.85)$\nor $|i-j|=1$ or $i=j$",
        fc="#DCE8F7", ec="#2B4C7E"
    )
    draw_box(
        6.5, 5.8, 24.5, 9.6,
        "Dynamic Window Subgraph $\\mathcal{G}_w = (\\mathcal{V}_w, \\mathcal{E}_w)$",
        "$128$ flow nodes | Homophily-filtered edges\nWindow-fill delay $t_{\\mathrm{buf}} = 12.80\\ \\mathrm{ms}$ @ $10\\mathrm{k\\ fps}$",
        fc="#FFF8E7", ec="#C27D0E", title_c="#6E4400", sub_c="#6E4400"
    )

    draw_arrow(17.4, 28.0, 19.4, 28.0, color="#2B4C7E")
    draw_arrow(27.4, 22.4, 21.5, 15.8, color="#2B4C7E")

    # Stage B: Deep GATv2 Branch (top)
    draw_box(
        40.5, 22.8, 14.0, 10.5,
        "Point Projection",
        "Linear($39 \\rightarrow 96$)\nLayerNorm + GELU\nDropout($0.15$) $\\rightarrow \\mathbf{h}^{(0)}$",
        fc="#E6F2EA", ec="#2E6F40"
    )
    draw_box(
        56.6, 22.8, 14.8, 10.5,
        "GATv2 Block 1 + Res",
        "$H = 2$ heads (concat=False)\n$\\mathbf{h}^{(1)} = \\mathrm{LN}(\\mathbf{h}^{(0)} + \\mathrm{GELU}(\\mathrm{GAT}_1))$",
        fc="#D7ECDE", ec="#245C34"
    )
    draw_box(
        73.5, 22.8, 14.8, 10.5,
        "GATv2 Block 2 + Res",
        "$H = 2$ heads (concat=False)\n$\\mathbf{h}^{(2)} \\in \\mathbb{R}^{96}$ (Relational)",
        fc="#D7ECDE", ec="#245C34"
    )

    # Stage B: Wide Raw-Feature Skip (bottom left)
    draw_box(
        43.5, 5.8, 24.0, 9.2,
        "Wide Raw-Feature Skip Connection",
        "Direct identity path: $\\mathbf{x}_i \\in \\mathbb{R}^{39}$\nPreserves sharp protocol & rate thresholds",
        fc="#FDF0EC", ec="#B84A27", title_c="#7A2A12", sub_c="#7A2A12"
    )

    # Stage B: Fusion + Head
    draw_box(
        72.0, 5.8, 14.5, 9.2,
        "Wide & Deep Fusion",
        "Concatenate:\n$\\mathbf{z}_i = [\\mathbf{x}_i \\,||\\, \\mathbf{h}_i^{(2)}] \\in \\mathbb{R}^{135}$",
        fc="#EEF2FF", ec="#3F51B5", title_c="#1A237E", sub_c="#283593"
    )
    draw_box(
        89.2, 12.2, 10.4, 14.2,
        "Classifier\nHead",
        "$135\\!\\rightarrow\\!128\\!\\rightarrow\\!64\\!\\rightarrow\\!8$\nLN + GELU\n8 IoT Classes",
        fc="#1E3A5F", ec="#0F2537", title_c="#FFFFFF", sub_c="#DCE8F7"
    )

    # Arrows: G_w feeds both Deep GATv2 (x, E_w) and Wide Skip (x)
    draw_arrow(31.4, 12.0, 40.2, 26.5, color="#1E3A5F", rad=-0.12, lw=1.7)
    draw_arrow(31.4, 10.4, 43.1, 10.4, color="#B84A27", lw=1.8)

    # Within Stage B
    draw_arrow(54.9, 28.0, 56.2, 28.0, color="#2E6F40")
    draw_arrow(71.8, 28.0, 73.1, 28.0, color="#2E6F40")
    draw_arrow(80.9, 22.4, 80.9, 15.4, color="#2E6F40", lw=1.8)
    draw_arrow(67.9, 10.4, 71.6, 10.4, color="#B84A27", lw=1.8)
    draw_arrow(86.9, 12.0, 88.9, 16.5, color="#3F51B5", lw=1.8)

    plt.tight_layout(pad=0.3)
    save_clean_rgb_png(fig, out_path, dpi=200)
    print(f"[+] Saved {out_path}")


def generate_pareto_figure(out_path="pareto_tradeoff.png"):
    df_main = pd.read_csv("table_final_comparison.csv")
    df_cls = pd.read_csv("table_per_class_f1.csv")

    model_sizes = {
        "Random Forest": 23.18,
        "XGBoost": 1.45,
        "Edge-MLP": 0.06,
        "1D-CNN": 0.10,
        "Edge-GIDS v2": 0.41,
    }

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.3), dpi=300,
                                   gridspec_kw={"width_ratios": [1.05, 1.25]})

    colors = {
        "XGBoost": "#1B7837",
        "Random Forest": "#762A83",
        "Edge-MLP": "#2166AC",
        "1D-CNN": "#6E6E6E",
        "Edge-GIDS v2": "#D6604D",
    }
    markers = {
        "XGBoost": "D",
        "Random Forest": "s",
        "Edge-MLP": "^",
        "1D-CNN": "v",
        "Edge-GIDS v2": "*",
    }

    pts = {}
    for _, row in df_main.iterrows():
        name = row["Model"]
        f1_mean, f1_std = parse_mean_std(row["Macro-F1 (%)"])
        lat_mean, _ = parse_mean_std(row["Per-Flow Latency (us)"])
        delay = float(row["End-to-End Delay (ms)"])
        size_mb = model_sizes[name]
        pts[name] = (delay, f1_mean, f1_std, size_mb, lat_mean)

        ax1.errorbar(
            delay, f1_mean, yerr=f1_std,
            fmt=markers[name], color=colors[name],
            markersize=12 if name == "Edge-GIDS v2" else 8,
            capsize=4, elinewidth=1.4, markeredgecolor="black", markeredgewidth=0.7,
            zorder=5
        )

        # Carefully tuned non-overlapping label positions
        if name == "XGBoost":
            xytext, ha = (delay * 1.32, f1_mean - 0.15), "left"
            arrow = dict(arrowstyle="-", color=colors[name], lw=0.8, alpha=0.7)
        elif name == "Random Forest":
            xytext, ha = (delay * 0.72, f1_mean - 2.35), "right"
            arrow = dict(arrowstyle="-", color=colors[name], lw=0.8, alpha=0.7)
        elif name == "Edge-GIDS v2":
            xytext, ha = (delay * 0.80, f1_mean + 1.55), "right"
            arrow = dict(arrowstyle="-", color=colors[name], lw=0.8, alpha=0.7)
        elif name == "Edge-MLP":
            xytext, ha = (delay * 1.25, f1_mean - 1.15), "left"
            arrow = None
        else:  # 1D-CNN
            xytext, ha = (delay * 0.72, f1_mean - 0.85), "right"
            arrow = dict(arrowstyle="-", color=colors[name], lw=0.8, alpha=0.7)

        ax1.annotate(
            f"{name}\n{f1_mean:.2f}% F1 | {size_mb:.2f} MB | {lat_mean:.1f} $\\mu$s",
            xy=(delay, f1_mean),
            xytext=xytext,
            ha=ha, va="center",
            fontsize=8.2,
            fontweight="bold" if name in ("XGBoost", "Edge-GIDS v2") else "normal",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=colors[name], alpha=0.94, lw=0.95),
            arrowprops=arrow,
            zorder=6
        )

    # Pareto frontier line (Edge-MLP -> XGBoost)
    p_mlp = pts["Edge-MLP"]
    p_xgb = pts["XGBoost"]
    ax1.plot([p_mlp[0], p_xgb[0]], [p_mlp[1], p_xgb[1]],
             linestyle="--", color="#2C3E50", linewidth=1.4, alpha=0.78)
    ax1.text(0.32, 69.2, "Pareto Frontier", rotation=36, color="#2C3E50",
             fontsize=8.2, fontweight="bold", ha="center", va="center")

    # Mark 12.8 ms window-buffering threshold cleanly in open right-bottom space
    ax1.axvline(12.80, color="#D6604D", linestyle=":", linewidth=1.4, alpha=0.88)
    ax1.text(14.0, 59.3, "Window Fill Delay\n(12.80 ms @ 10k fps)", color="#B23A27",
             fontsize=8.0, ha="left", va="bottom", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.2", fc="#FFF8F6", ec="#D6604D", lw=0.6, alpha=0.9))

    ax1.set_xscale("log")
    ax1.set_xlim(0.10, 62.0)
    ax1.set_ylim(58.5, 76.0)
    ax1.set_xlabel("End-to-End Detection Delay (ms, log scale; lower is faster)", fontweight="bold")
    ax1.set_ylabel("Macro-F1 Score (%, 5-Seed Mean $\\pm$ Std)", fontweight="bold")
    ax1.set_title("(a) Macro-F1 vs. End-to-End Delay & Footprint", fontweight="bold", pad=8)
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel (b): Per-Class F1 Comparison Across All 8 Classes
    # ------------------------------------------------------------------
    classes = ["Mirai", "DDoS", "DoS", "Spoofing", "Benign", "Recon", "BruteForce", "Web"]
    plot_models = ["XGBoost", "Edge-GIDS v2", "Edge-MLP", "1D-CNN"]
    bar_colors = {
        "XGBoost": "#1B7837",
        "Edge-GIDS v2": "#D6604D",
        "Edge-MLP": "#2166AC",
        "1D-CNN": "#999999",
    }

    x = np.arange(len(classes))
    width = 0.20

    for idx, mname in enumerate(plot_models):
        row = df_cls[df_cls["Model"] == mname].iloc[0]
        means = [parse_mean_std(row[c])[0] for c in classes]
        stds = [parse_mean_std(row[c])[1] for c in classes]
        offset = (idx - 1.5) * width
        ax2.bar(
            x + offset, means, width, yerr=stds, capsize=2,
            label=mname, color=bar_colors[mname], edgecolor="black", linewidth=0.5,
            error_kw=dict(lw=0.9, alpha=0.75)
        )
        for b_i, c_name in enumerate(classes):
            if c_name in ("BruteForce", "Web") and mname in ("XGBoost", "Edge-GIDS v2"):
                val = means[b_i]
                ax2.text(
                    x[b_i] + offset, val + stds[b_i] + 1.5,
                    f"{val:.0f}", ha="center", va="bottom",
                    fontsize=7.5, fontweight="bold", color=bar_colors[mname]
                )

    ax2.set_xticks(x)
    ax2.set_xticklabels(classes, rotation=28, ha="right", fontweight="bold")
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Per-Class F1-Score (%, 5-Seed Mean $\\pm$ Std)", fontweight="bold")
    ax2.set_title("(b) Per-Class F1 Breakdown (XGBoost vs. Neural Models)", fontweight="bold", pad=8)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5, ncol=2)

    plt.tight_layout(pad=1.2)
    save_clean_rgb_png(fig, out_path, dpi=200)
    print(f"[+] Saved {out_path}")


if __name__ == "__main__":
    generate_architecture_diagram()
    generate_pareto_figure()
