#!/usr/bin/env python3
"""Generate the manuscript forest plot from canonical feature estimates."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Polygon
from matplotlib.ticker import FixedLocator, FixedFormatter
import numpy as np
import pandas as pd

from pipeline_artifacts import latest_artifact


PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"
OUTPUT_FILE = RESULTS_DIR / "Forest_Plot_Revised.png"

LABELS = {
    "Any prior surgical treatment": "Prior surgical treatment (yes vs no)",
    "Size": "Tumor size (macroadenoma vs microadenoma)",
    "KNOSP": "Knosp grade (III–IV vs 0–II)",
    "Duration of medical treatment": "Duration of medical treatment (per category)",
    "Age": "Age (per 10-year increase)",
    "Sex": "Sex (male vs female)",
}

# Odds ratios are per one unit of the original variable. For continuous
# predictors a one-unit OR can be too close to 1.0 to be readable, so the
# estimate is rescaled to a clinically meaningful increment by raising the OR
# to the power of that increment (equivalent to multiplying the coefficient).
# Must stay consistent with the increments reported in the manuscript table.
RESCALE = {"Age": 10}

# Candidate ticks for the log-scaled OR axis; only those inside the data range
# (plus margin) are drawn.
TICK_CANDIDATES = [0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]


def add_diamond(
    ax: plt.Axes,
    x: float,
    y: float,
    *,
    ci_excludes_one: bool,
    width_factor: float = 1.035,
    half_height: float = 0.22,
) -> None:
    """Draw the point estimate as a diamond. The x half-width is multiplicative
    (x/f .. x*f) so the marker keeps a constant visual size on the log axis."""
    color = "#2166ac" if ci_excludes_one else "#8c8c8c"
    facecolor = color if ci_excludes_one else "white"
    diamond = Polygon(
        [(x / width_factor, y), (x, y + half_height), (x * width_factor, y), (x, y - half_height)],
        closed=True,
        facecolor=facecolor,
        edgecolor=color,
        linewidth=1.2,
        zorder=4,
    )
    ax.add_patch(diamond)


def main() -> None:
    source_file = latest_artifact("Feature_Interp_Unscaled_*.csv")
    if source_file is None:
        raise FileNotFoundError(
            "Missing Feature_Interp_Unscaled_*.csv in results/. "
            "Run scripts/05_feature_interpretation.py first."
        )

    df = pd.read_csv(source_file).copy()
    # The intercept row is the baseline odds, not an odds ratio -- exclude it.
    df = df[df["Feature"] != "(Intercept)"]

    or_cols = ["OR_Unscaled", "OR_Low_Unscaled", "OR_High_Unscaled"]
    for feature, increment in RESCALE.items():
        mask = df["Feature"] == feature
        df.loc[mask, or_cols] = df.loc[mask, or_cols] ** increment

    df = df.sort_values("OR_Unscaled", ascending=True).reset_index(drop=True)
    df["Label"] = df["Feature"].map(LABELS)

    unlabelled = df.loc[df["Label"].isna(), "Feature"].tolist()
    if unlabelled:
        raise KeyError(f"Missing display labels for features: {unlabelled}")

    blue = "#2166ac"
    gray = "#8c8c8c"
    band = "#f4f7fb"

    fig, ax = plt.subplots(figsize=(14.48, 8.58))
    ax.set_xscale("log")
    y_positions = list(range(len(df) - 1, -1, -1))

    for row_index, (y, row) in enumerate(zip(y_positions, df.itertuples(index=False))):
        if row_index % 2 == 0:
            ax.axhspan(y - 0.49, y + 0.49, color=band, zorder=0)

        # Purely descriptive shading: whether the bootstrap percentile interval
        # crosses OR = 1.0. These are penalised (shrunk) coefficients, so the
        # intervals do not support null-hypothesis testing and must NOT be
        # presented as statistical significance.
        ci_excludes_one = bool(row.CI_Excludes_1)
        color = blue if ci_excludes_one else gray
        lower_error = row.OR_Unscaled - row.OR_Low_Unscaled
        upper_error = row.OR_High_Unscaled - row.OR_Unscaled

        ax.errorbar(
            row.OR_Unscaled,
            y,
            xerr=[[lower_error], [upper_error]],
            fmt="none",
            ecolor=color,
            elinewidth=1.8,
            capsize=6,
            capthick=1.8,
            zorder=2,
        )
        add_diamond(ax, row.OR_Unscaled, y, ci_excludes_one=ci_excludes_one)
        # OR text sits in its own column to the right of the axes: x is in axes
        # fraction, y in data coordinates.
        ax.text(
            1.02,
            y,
            f"{row.OR_Unscaled:.3f} ({row.OR_Low_Unscaled:.3f}–{row.OR_High_Unscaled:.3f})",
            transform=ax.get_yaxis_transform(),
            va="center",
            ha="left",
            fontsize=12,
            color=color,
        )

    # Axis limits derived from the actual CI span (log-symmetric margin), so the
    # plot adapts to whatever effect sizes the current feature set produces.
    lo = float(df["OR_Low_Unscaled"].min())
    hi = float(df["OR_High_Unscaled"].max())
    margin = (np.log10(hi) - np.log10(lo)) * 0.08
    x_min = 10 ** (np.log10(lo) - margin)
    x_max = 10 ** (np.log10(hi) + margin)

    ax.axvline(1.0, color="#4d4d4d", linestyle="--", linewidth=1.4, zorder=1)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(df["Label"], fontsize=14)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=13)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(-1.8, len(df) + 0.2)

    ticks = [t for t in TICK_CANDIDATES if x_min <= t <= x_max]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
    ax.xaxis.set_minor_locator(FixedLocator([]))

    ax.set_xlabel(
        "Odds Ratio (95% bootstrap percentile interval), log scale",
        fontsize=14,
        labelpad=14,
    )
    # The methodological caveat (penalised estimates; intervals are descriptive
    # and not hypothesis tests) is carried by the manuscript figure caption
    # rather than printed on the panel.
    ax.text(
        1.02, len(df) - 0.1, "OR (95% CI)",
        transform=ax.get_yaxis_transform(),
        ha="left", va="center", fontsize=15, weight="bold",
    )
    left_mid = 10 ** ((np.log10(x_min) + np.log10(1.0)) / 2)
    right_mid = 10 ** ((np.log10(1.0) + np.log10(x_max)) / 2)
    # Positive class = biochemical remission, so OR > 1 favours remission and
    # OR < 1 argues against it (the pre-existing script had these swapped).
    ax.text(left_mid, -1.25, "← Against remission", ha="center", va="center", fontsize=12, style="italic", color="#5f5f5f")
    ax.text(right_mid, -1.25, "Favours remission →", ha="center", va="center", fontsize=12, style="italic", color="#5f5f5f")

    legend_handles = [
        Patch(facecolor=blue, edgecolor=blue, label="95% CI excludes 1.0"),
        Patch(facecolor="white", edgecolor=gray, label="95% CI includes 1.0"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=12, frameon=True)

    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#aaaaaa")
    ax.grid(False)

    fig.subplots_adjust(left=0.13, right=0.72, bottom=0.1, top=0.98)
    fig.savefig(OUTPUT_FILE, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Source: {source_file.name}")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
