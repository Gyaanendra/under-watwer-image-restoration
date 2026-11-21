import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path("e:/sem5_project")
RESULTS_DIR = PROJECT_ROOT / "reports/figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Load Paper Exact results
with open(PROJECT_ROOT / "checkpoints/paper_exact/watermamba_paper/test_results.json") as f:
    wm_paper_res = json.load(f)
with open(PROJECT_ROOT / "checkpoints/paper_exact/heromamba_paper/test_results.json") as f:
    hm_paper_res = json.load(f)

grand_data = [
    # Published Papers
    {"Category": "Published Papers", "Model": "Hero-Mamba (Published Table 1)", "Params (M)": 3.37, "Test PSNR (dB)": 25.80, "Test SSIM": 0.9130},
    {"Category": "Published Papers", "Model": "WaterMamba (Published Table 1)", "Params (M)": 9.93, "Test PSNR (dB)": 23.46, "Test SSIM": 0.8770},
    {"Category": "Published Papers", "Model": "CE-VAE (WACV 2024)", "Params (M)": 14.8, "Test PSNR (dB)": 22.64, "Test SSIM": 0.8320},
    {"Category": "Published Papers", "Model": "U-Shape Transformer (TIP 2023)", "Params (M)": 23.1, "Test PSNR (dB)": 21.62, "Test SSIM": 0.8210},
    {"Category": "Published Papers", "Model": "FUnIE-GAN (RAL 2020)", "Params (M)": 7.0, "Test PSNR (dB)": 20.78, "Test SSIM": 0.7980},
    {"Category": "Published Papers", "Model": "SS-UIE (AAAI 2025)", "Params (M)": 11.4, "Test PSNR (dB)": 19.09, "Test SSIM": 0.8160},
    {"Category": "Published Papers", "Model": "U-GAN (ICRA 2018)", "Params (M)": 54.0, "Test PSNR (dB)": 19.42, "Test SSIM": 0.7720},

    # Our Paper-Exact 1D Models (Full LSUI 10 epochs)
    {"Category": "Our Paper-Exact (1D)", "Model": "WaterMamba (Paper-Exact 1D)", "Params (M)": round(wm_paper_res["params_M"], 3), "Test PSNR (dB)": round(wm_paper_res["test_psnr"], 2), "Test SSIM": round(wm_paper_res["test_ssim"], 4)},
    {"Category": "Our Paper-Exact (1D)", "Model": "Hero-Mamba (Paper-Exact 1D)", "Params (M)": round(hm_paper_res["params_M"], 3), "Test PSNR (dB)": round(hm_paper_res["test_psnr"], 2), "Test SSIM": round(hm_paper_res["test_ssim"], 4)},

    # Our Original 2D Pooled Baselines (Full LSUI 10 epochs)
    {"Category": "Our Baselines (2D Pooled)", "Model": "WaterMamba (2D Baseline)", "Params (M)": 9.929, "Test PSNR (dB)": 26.77, "Test SSIM": 0.9080},
    {"Category": "Our Baselines (2D Pooled)", "Model": "Hero-Mamba (2D Baseline)", "Params (M)": 3.368, "Test PSNR (dB)": 23.24, "Test SSIM": 0.8940},

    # Top Experimental Innovations
    {"Category": "Our Innovations", "Model": "W-1a (Simplified Channel Attn)", "Params (M)": 15.117, "Test PSNR (dB)": 24.50, "Test SSIM": 0.9080},
    {"Category": "Our Innovations", "Model": "H-1b (Row-Col Spatial Gate)", "Params (M)": 3.423, "Test PSNR (dB)": 22.67, "Test SSIM": 0.8801},
    {"Category": "Our Innovations", "Model": "H-D3-Ada (Modern Decoder)", "Params (M)": 5.153, "Test PSNR (dB)": 22.46, "Test SSIM": 0.8762},
    {"Category": "Our Innovations", "Model": "W-N1-Ada (Adaptive Gate MSFFN)", "Params (M)": 27.930, "Test PSNR (dB)": 23.38, "Test SSIM": 0.8924}
]

df_grand = pd.DataFrame(grand_data)

# Styling palette
palette = {
    "Published Papers": "#7f7f7f",
    "Our Paper-Exact (1D)": "#d62728",
    "Our Baselines (2D Pooled)": "#1f77b4",
    "Our Innovations": "#2ca02c"
}

# Create a streamlined 1x3 horizontal layout
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.5, 4.8), gridspec_kw={"width_ratios": [1.15, 1.0, 0.95]})

# -------------------------------------------------------------------------
# Panel A: PSNR Leaderboard
# -------------------------------------------------------------------------
df_plot_psnr = df_grand.sort_values(by="Test PSNR (dB)", ascending=True)
colors = [palette[cat] for cat in df_plot_psnr["Category"]]
bars = ax1.barh(df_plot_psnr["Model"], df_plot_psnr["Test PSNR (dB)"], color=colors, alpha=0.9, edgecolor="black", linewidth=0.5)
ax1.set_title("A. Benchmark PSNR Leaderboard", fontsize=11, fontweight="bold")
ax1.set_xlabel("Test PSNR (dB) - Higher is Better", fontsize=9.5)
ax1.set_xlim(18.0, 28.5)
ax1.tick_params(axis="y", labelsize=8)
ax1.tick_params(axis="x", labelsize=8.5)
for bar in bars:
    w = bar.get_width()
    ax1.text(w + 0.12, bar.get_y() + bar.get_height() / 2, f"{w:.2f} dB", va="center", ha="left", fontsize=7.5, fontweight="bold")
ax1.grid(True, linestyle="--", alpha=0.45)

# -------------------------------------------------------------------------
# Panel B: PSNR vs Parameters (Efficiency Frontier)
# -------------------------------------------------------------------------
for cat, grp in df_grand.groupby("Category"):
    ax2.scatter(grp["Params (M)"], grp["Test PSNR (dB)"], s=100, color=palette[cat], alpha=0.88, edgecolors="black", linewidth=0.6, label=cat)
    for _, row in grp.iterrows():
        lbl = row["Model"].split(" (")[0]
        if "WaterMamba (Paper" in row["Model"]:
            lbl = "WM-1D (Ours)"
        elif "Hero-Mamba (Paper" in row["Model"]:
            lbl = "HM-1D (Ours)"
        elif "WaterMamba (2D" in row["Model"]:
            lbl = "WM-2D"
        elif "Hero-Mamba (2D" in row["Model"]:
            lbl = "HM-2D"
        ax2.annotate(lbl, (row["Params (M)"], row["Test PSNR (dB)"]),
                     textcoords="offset points", xytext=(4, 3), fontsize=7.5, fontweight="bold", alpha=0.85)
ax2.set_title("B. Parameter Footprint vs. Restoration Fidelity", fontsize=11, fontweight="bold")
ax2.set_xlabel("Model Parameters (Millions)", fontsize=9.5)
ax2.set_ylabel("Test PSNR (dB)", fontsize=9.5)
ax2.set_xlim(-1, 58)
ax2.tick_params(axis="both", labelsize=8.5)
ax2.legend(loc="lower right", frameon=True, fontsize=8)
ax2.grid(True, linestyle="--", alpha=0.45)

# -------------------------------------------------------------------------
# Panel C: Scan Paradigm Efficacy & Measured Latency (Old Panel D)
# -------------------------------------------------------------------------
scan_comparisons = [
    ("WaterMamba\n(1D Baseline)", wm_paper_res["test_psnr"], 215.5, "#d62728"),
    ("WaterMamba\n(2D Pooled)", 26.77, 789.7, "#1f77b4"),
    ("Hero-Mamba\n(1D Baseline)", hm_paper_res["test_psnr"], 77.0, "#e377c2"),
    ("Hero-Mamba\n(2D Pooled)", 23.24, 245.2, "#ff7f0e"),
    ("W-R2\n(Conv)", 21.82, 180.0, "#7f7f7f")
]
sc_names = [s[0] for s in scan_comparisons]
sc_psnr = [s[1] for s in scan_comparisons]
sc_lat = [s[2] for s in scan_comparisons]
sc_col = [s[3] for s in scan_comparisons]

bars3 = ax3.bar(sc_names, sc_psnr, color=sc_col, width=0.62, alpha=0.88, edgecolor="black", linewidth=0.5)
ax3.set_title("C. Scan Mechanism Efficacy & Latency", fontsize=11, fontweight="bold")
ax3.set_ylabel("Test PSNR (dB)", fontsize=9.5)
ax3.set_ylim(20.0, 28.5)
ax3.tick_params(axis="x", labelsize=8)
ax3.tick_params(axis="y", labelsize=8.5)
for b, lat in zip(bars3, sc_lat):
    h = b.get_height()
    ax3.annotate(f"{h:.2f} dB\n({lat:.0f} ms)", (b.get_x() + b.get_width()/2, h), xytext=(0, 2),
                 textcoords="offset points", ha="center", fontsize=7.5, fontweight="bold")
ax3.grid(True, linestyle="--", alpha=0.45)

plt.tight_layout()
out_path = RESULTS_DIR / "final_grand_benchmark_overview.png"
plt.savefig(out_path, dpi=300)
plt.close()
print(f"Successfully generated streamlined 1x3 Fig 1 at: {out_path}")
