# Plot evaluation results in a grayscale, serif style.

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

BAR_FILL = "#999999"
LINE_COLOR = "#4d4d4d"
TARGET_FILL = "#e6e6e6"
PLOT_STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "font.size": 11,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "mathtext.fontset": "stix",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(LINE_COLOR)
        ax.spines[side].set_linewidth(0.8)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.6)
    ax.tick_params(direction="out", length=3, width=0.7, color=LINE_COLOR)


def spangy(ax, rows, result, reference):
    # Error bars remain sample SD relative to the reference mean.
    bands = result["bands"]
    x = np.arange(len(bands))
    means = np.asarray([band["mean_pct_reference"] for band in bands])
    sd = np.asarray([100 * band["generated_sd"] / band["reference_mean"] for band in bands])
    plot_upper = max(300, 50 * np.ceil(float((means + sd).max()) * 1.05 / 50))
    intervals = []
    for i, band in enumerate(bands):
        bounds = result["targets"].get(band["band"] + "_mean_ratio")
        if bounds is not None:
            lower = 0 if bounds["lower"] is None else 100 * bounds["lower"]
            upper = plot_upper if bounds["upper"] is None else 100 * bounds["upper"]
            intervals.append((i, lower, upper))
    # Equal targets form one continuous shaded strip.
    if len(intervals) == len(bands) and len({(lo, hi) for _, lo, hi in intervals}) == 1:
        _, lower, upper = intervals[0]
        ax.axhspan(lower, upper, color=TARGET_FILL, linewidth=0, zorder=0)
    else:
        for i, lower, upper in intervals:
            ax.fill_between([i - 0.5, i + 0.5], lower, upper, color=TARGET_FILL, linewidth=0, zorder=0)
    ax.bar(
        x,
        means,
        width=0.52,
        color=BAR_FILL,
        edgecolor=LINE_COLOR,
        linewidth=0.8,
        yerr=sd,
        error_kw=dict(ecolor=LINE_COLOR, capsize=3, elinewidth=0.9, capthick=0.9),
        zorder=2,
    )
    ax.axhline(100, color=LINE_COLOR, linestyle="--", linewidth=0.9, zorder=3)
    ax.set_xticks(x, [band["band"] for band in bands])
    ax.set_xlim(-0.6, len(bands) - 0.4)
    ax.set_ylim(0, plot_upper)
    ax.yaxis.set_major_locator(MultipleLocator(50))
    reference_name = "test-reference" if result["reference_label"].lower() == "test" else "reference"
    ax.set_ylabel(f"Band power\n(% of {reference_name} mean)")
    ax.set_xlabel("SPANGY band")
    style(ax)


def spread(ax, rows, result, reference):
    items = result["coefficient_spread"]
    if not items:
        ax.text(0.5, 0.5, "No retained modes above 600", transform=ax.transAxes, ha="center", va="center")
        ax.set_axis_off()
        return
    values = [item["ratio_to_reference"] for item in items]
    bounds = result["targets"]["xyz_sd_" + items[0]["band"]]
    ax.axhspan(bounds["lower"], bounds["upper"], color=TARGET_FILL, linewidth=0, zorder=0)
    ax.bar(
        np.arange(len(items)), values, color=BAR_FILL, edgecolor=LINE_COLOR,
        linewidth=0.8, width=0.52, zorder=2,
    )
    ax.axhline(1, color=LINE_COLOR, linestyle="--", linewidth=0.9, zorder=3)
    for i, value in enumerate(values):
        ax.text(i, value + 0.010, f"{value:.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(np.arange(len(items)), [item["band"].replace("-", "–") for item in items])
    ax.set_xlim(-0.65, len(items) - 0.35)
    ax.set_ylim(0, max(1.2, np.ceil((max(values) + 0.1) / 0.2) * 0.2))
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    reference_name = "test reference" if result["reference_label"].lower() == "test" else "reference"
    ax.set_ylabel(f"Coefficient spread ratio\n(generated / {reference_name})")
    ax.set_xlabel("Coefficient modes")
    style(ax)


def raw_power(ax, result, reference, generated):
    # Keep both cohorts on the same scale; error bars are sample SD.
    bands = result["bands"]
    means = np.asarray([b["generated_mean"] if generated else b["reference_mean"] for b in bands])
    sd = np.asarray([b["generated_sd"] if generated else b["reference_sd"] for b in bands])
    both_means = np.asarray([[b["generated_mean"], b["reference_mean"]] for b in bands])
    both_sd = np.asarray([[b["generated_sd"], b["reference_sd"]] for b in bands])
    lower, upper = both_means - both_sd, both_means + both_sd
    if bool((lower > 0).all()):
        ax.set_yscale("log")
        ax.set_ylim(float(lower.min()) * 0.45, float(upper.max()) * 2.5)
    else:
        ax.set_ylim(min(0, float(lower.min()) * 1.2), max(1, float(upper.max()) * 1.25))
    ax.bar(
        np.arange(len(bands)),
        means,
        width=0.52,
        color=BAR_FILL,
        edgecolor=LINE_COLOR,
        linewidth=0.8,
        yerr=sd,
        error_kw=dict(ecolor=LINE_COLOR, capsize=3, elinewidth=0.9, capthick=0.9),
        zorder=2,
    )
    label = "generated" if generated else result["reference_label"].lower()
    ax.set_xticks(np.arange(len(bands)), [band["band"] for band in bands])
    ax.set_xlim(-0.6, len(bands) - 0.4)
    ax.set_ylabel(f"Band power\n({label}, raw units)")
    ax.set_xlabel("SPANGY band")
    style(ax)


def generated_power(ax, rows, result, reference):
    raw_power(ax, result, reference, True)


def source_power(ax, rows, result, reference):
    raw_power(ax, result, reference, False)


def save_plots(out, rows, result, reference):
    # Save individual panels and the two-panel comparison as PNG images.
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    panels = (
        ("spangy_bands", spangy),
        ("coefficient_spread", spread),
        ("spangy_power_generated", generated_power),
        ("spangy_power_source", source_power),
    )
    with plt.rc_context(PLOT_STYLE):
        for name, draw in panels:
            fig, ax = plt.subplots(figsize=(6.4, 3.5))
            fig.subplots_adjust(left=0.17, right=0.98, bottom=0.20, top=0.96)
            draw(ax, rows, result, reference)
            fig.savefig(out / f"{name}.png", dpi=300)
            plt.close(fig)

        fig = plt.figure(figsize=(7.4, 6.4))
        top = fig.add_axes((0.21, 0.58, 0.69, 0.38))
        bottom = fig.add_axes((0.21, 0.08, 0.69, 0.38))
        spangy(top, rows, result, reference)
        spread(bottom, rows, result, reference)
        fig.savefig(out / "evaluation_dashboard.png", dpi=300)
        plt.close(fig)
