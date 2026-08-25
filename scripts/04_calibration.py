#!/usr/bin/env python3
"""
Step 04: Calibration assessment
===============================
Calibration metrics computed directly from canonical OOF predictions generated
by scripts/02_nested_cv.py (no model refit, no Platt scaling).

The figure is a flexible calibration curve: rather than binning predictions
into deciles, a loess smoother estimates the observed event rate as a
continuous function of predicted risk, with a percentile bootstrap band. The
lower panel shows where the predictions actually lie, which is what makes the
width of the band interpretable.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from scipy import stats
from sklearn.metrics import brier_score_loss, roc_auc_score
from statsmodels.nonparametric.smoothers_lowess import lowess

from pipeline_artifacts import (
    RESULTS_DIR,
    bootstrap_calibration_metrics,
    load_canonical_oof,
    load_config,
    rel_project,
    sd_linear_predictor,
)


# Ordered most-specific-prefix-first: several new labels below share a prefix
# with an older, shorter label (e.g. "Brier Skill Score..." vs "Brier"), so
# the longer/more specific prefixes must be checked first.
_METRIC_LINE_PREFIXES = [
    ("Calibration slope", "slope", 0),
    ("Calibration-in-the-large (CITL)", "citl", 0),
    ("O:E ratio", "oe_ratio", 0),
    ("Brier Skill Score", "brier_skill_score", 0),
    ("SD(linear predictor)", "sd_linear_predictor", 0),
    ("ECE", "ece", -1),
    ("Brier", "brier", -1),
    ("H-L p-value", "hl_p", -1),
    ("AUC", "auc", -1),
]


def parse_previous_metrics(report_path: Path) -> Optional[Dict[str, float]]:
    if not report_path.exists():
        return None
    metrics: Dict[str, float] = {}
    with open(report_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            for prefix, key, idx in _METRIC_LINE_PREFIXES:
                if line.startswith(prefix):
                    nums = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", line)
                    if nums:
                        metrics[key] = float(nums[idx])
                    break
    return metrics if metrics else None


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    metrics: Dict[str, float] = {
        "brier": float(brier_score_loss(y_true, y_prob)),
        "auc": float(roc_auc_score(y_true, y_prob)),
        "prevalence": float(np.mean(y_true)),
        "prob_min": float(np.min(y_prob)),
        "prob_mean": float(np.mean(y_prob)),
        "prob_max": float(np.max(y_prob)),
    }

    # Quantile bins keep group sizes comparable when predictions occupy a
    # narrow probability range.
    bins = np.quantile(y_prob, np.linspace(0, 1, n_bins + 1))
    bin_indices = np.searchsorted(bins[1:-1], y_prob, side="left")

    ece = 0.0
    chi2 = 0.0
    n = len(y_true)

    for i in range(n_bins):
        mask = bin_indices == i
        n_bin = int(np.sum(mask))
        if n_bin == 0:
            continue

        observed_freq = float(np.mean(y_true[mask]))
        predicted_prob = float(np.mean(y_prob[mask]))
        ece += (n_bin / n) * abs(observed_freq - predicted_prob)

        obs_pos = float(np.sum(y_true[mask]))
        exp_pos = float(np.sum(y_prob[mask]))
        obs_neg = n_bin - obs_pos
        exp_neg = n_bin - exp_pos

        if exp_pos > 0.1 and exp_neg > 0.1:
            chi2 += ((obs_pos - exp_pos) ** 2 / exp_pos) + ((obs_neg - exp_neg) ** 2 / exp_neg)

    df_hl = max(1, n_bins - 2)
    metrics["ece"] = float(ece)
    metrics["hl_chi2"] = float(chi2)
    metrics["hl_p"] = float(1 - stats.chi2.cdf(chi2, df_hl))

    # Steyerberg / Van Calster calibration hierarchy: mean calibration (CITL)
    # -> weak calibration (slope) -> O:E ratio -> Brier Skill Score, all with
    # a joint percentile bootstrap for slope/CITL CIs.
    metrics["sd_linear_predictor"] = sd_linear_predictor(y_prob)
    metrics.update(bootstrap_calibration_metrics(y_true, y_prob, n_boot=n_boot, seed=seed))

    return metrics


LOESS_SPAN = 2 / 3  # statsmodels/R default smoothing span
LOESS_GRID_POINTS = 200


def _loess_fit(y_true: np.ndarray, y_prob: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Observed event rate as a smooth function of predicted risk.

    `it=0` disables the robustifying iterations: with a binary outcome those
    iterations treat the minority class as outliers and collapse the curve onto
    the majority class.
    """
    fit = lowess(y_true, y_prob, frac=LOESS_SPAN, it=0, return_sorted=True)
    return np.interp(grid, fit[:, 0], fit[:, 1])


def plot_calibration_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metrics: Dict[str, float],
    save_path: Path,
    n_boot: int = 1000,
    seed: int = 42,
) -> None:
    grid = np.linspace(float(np.min(y_prob)), float(np.max(y_prob)), LOESS_GRID_POINTS)
    curve = _loess_fit(y_true, y_prob, grid)

    rng = np.random.default_rng(seed)
    replicates = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        # A resample containing a single outcome class carries no calibration
        # information and would drag the band to a constant.
        if len(np.unique(y_true[idx])) < 2:
            continue
        replicates.append(_loess_fit(y_true[idx], y_prob[idx], grid))
    band_low, band_high = np.percentile(np.array(replicates), [2.5, 97.5], axis=0)

    fig = plt.figure(figsize=(4.7, 5.5))
    gs = GridSpec(2, 1, height_ratios=[4, 1], hspace=0.06, figure=fig)
    ax = fig.add_subplot(gs[0])
    ax_hist = fig.add_subplot(gs[1], sharex=ax)

    ax.plot([0, 1], [0, 1], "k--", lw=1.0, zorder=1, label="Ideal calibration")
    ax.fill_between(
        grid, band_low, band_high, color="#4C72B0", alpha=0.20, lw=0, zorder=2,
        label="95% CI (bootstrap)",
    )
    ax.plot(grid, curve, color="#1f4e96", lw=2.0, zorder=3,
            label="Flexible calibration (loess)")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Observed remission rate")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25, lw=0.5)
    ax.tick_params(labelbottom=False)
    ax.legend(loc="upper left", frameon=False, fontsize=7.5, handlelength=1.8)

    summary = (
        f"Calibration slope  {metrics['slope']:.3f} "
        f"({metrics['slope_ci_low']:.3f}–{metrics['slope_ci_high']:.3f})\n"
        f"CITL  {metrics['citl']:.3f} "
        f"({metrics['citl_ci_low']:.3f}–{metrics['citl_ci_high']:.3f})\n"
        f"O:E ratio  {metrics['oe_ratio']:.3f}\n"
        f"Brier score  {metrics['brier']:.3f}\n"
        f"ECE  {metrics['ece']:.3f}"
    )
    ax.text(
        0.97, 0.03, summary, transform=ax.transAxes, ha="right", va="bottom",
        fontsize=7.2, linespacing=1.5,
        bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="#bbbbbb", lw=0.6),
    )

    ax_hist.hist(y_prob, bins=np.linspace(0, 1, 51), color="#9fb4d4",
                 edgecolor="#5b7aa8", lw=0.3)
    ax_hist.set_xlim(0, 1)
    ax_hist.set_xlabel("Predicted probability of remission")
    ax_hist.set_ylabel("Patients", fontsize=8)
    ax_hist.grid(axis="y", alpha=0.25, lw=0.5)
    for spine in ("top", "right"):
        ax_hist.spines[spine].set_visible(False)

    fig.savefig(save_path, dpi=600, bbox_inches="tight")
    fig.savefig(save_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    print("=" * 80)
    print("STEP 04: CALIBRATION ASSESSMENT")
    print("=" * 80)

    print("\n1. LOADING CANONICAL OOF PREDICTIONS FROM NESTED CV...")
    df_oof, oof_path = load_canonical_oof(required=True)
    y_true = df_oof["y_true"].astype(int).values
    y_prob = df_oof["y_prob"].astype(float).values

    print(f"   OOF source: {oof_path}")
    print(f"   N predictions: {len(df_oof)}")

    config = load_config()
    n_boot = int(config["bootstrap"]["n_iterations"])
    seed = int(config["project"]["random_seed"])

    print(f"\n2. COMPUTING CALIBRATION METRICS (bootstrap: {n_boot} iterations)...")
    metrics = compute_calibration_metrics(y_true, y_prob, n_boot=n_boot, seed=seed)

    print("\n" + "-" * 80)
    print("CALIBRATION REPORT (CANONICAL OOF)")
    print("-" * 80)
    print(f"ECE:         {metrics['ece']:.4f}")
    print(f"Brier Score: {metrics['brier']:.4f}")
    print(f"H-L p-value: {metrics['hl_p']:.4f}")
    print(f"AUC:         {metrics['auc']:.4f}")
    print(f"Prevalence:  {metrics['prevalence']:.4f}")
    print(
        f"Pred prob:   min={metrics['prob_min']:.4f}  "
        f"mean={metrics['prob_mean']:.4f}  max={metrics['prob_max']:.4f}"
    )
    print(
        f"Cal. slope:  {metrics['slope']:.4f}  "
        f"(95% CI {metrics['slope_ci_low']:.4f} - {metrics['slope_ci_high']:.4f}) [ideal: 1]"
    )
    print(
        f"CITL:        {metrics['citl']:.4f}  "
        f"(95% CI {metrics['citl_ci_low']:.4f} - {metrics['citl_ci_high']:.4f}) [ideal: 0]"
    )
    print(f"O:E ratio:   {metrics['oe_ratio']:.4f}  [ideal: 1]")
    print(f"Brier Skill Score (vs prevalence): {metrics['brier_skill_score']:.4f}  [ideal: >0]")
    print(f"SD(linear predictor): {metrics['sd_linear_predictor']:.4f}  (discrimination-adjacent, not a calibration metric)")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")

    previous_reports = sorted(RESULTS_DIR.glob("Calibration_Report_*.txt"))
    previous_report = previous_reports[-1] if previous_reports else None

    plot_path = RESULTS_DIR / f"Calibration_Plot_{timestamp}.png"
    plot_calibration_curve(y_true, y_prob, metrics, plot_path, n_boot=n_boot, seed=seed)

    report = f"""CALIBRATION REPORT (CANONICAL OOF)
==========================
Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

METRICS:
--------
ECE           {metrics['ece']:.4f}
Brier         {metrics['brier']:.4f}
H-L p-value   {metrics['hl_p']:.4f}
AUC           {metrics['auc']:.4f}
Prevalence    {metrics['prevalence']:.4f}
Prob min      {metrics['prob_min']:.4f}
Prob mean     {metrics['prob_mean']:.4f}
Prob max      {metrics['prob_max']:.4f}

Calibration slope   {metrics['slope']:.4f}  (95% CI {metrics['slope_ci_low']:.4f} - {metrics['slope_ci_high']:.4f})  [ideal: 1]
Calibration-in-the-large (CITL)  {metrics['citl']:.4f}  (95% CI {metrics['citl_ci_low']:.4f} - {metrics['citl_ci_high']:.4f})  [ideal: 0]
O:E ratio           {metrics['oe_ratio']:.4f}  [ideal: 1]
Brier Skill Score (vs prevalence)  {metrics['brier_skill_score']:.4f}  [ideal: >0]
SD(linear predictor)  {metrics['sd_linear_predictor']:.4f}  (discrimination-adjacent, not a calibration metric)

OOF source: {rel_project(oof_path)}
"""

    txt_path = RESULTS_DIR / f"Calibration_Report_{timestamp}.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\n   Plot saved: {plot_path}")
    print(f"   Report saved: {txt_path}")

    print("\n3. COMPARISON WITH THE MOST RECENT PREVIOUS ARTIFACT:")
    if previous_report:
        prev = parse_previous_metrics(previous_report)
        if prev:
            print(f"   Previous file: {previous_report.name}")
            for key in (
                "ece", "brier", "hl_p", "auc",
                "slope", "citl", "oe_ratio", "brier_skill_score", "sd_linear_predictor",
            ):
                if key in prev:
                    print(f"   Delta {key.upper()}: {metrics[key] - prev[key]:+0.4f}")
                else:
                    print(f"   Delta {key.upper()}: n/a")
        else:
            print("   Previous artifact found but could not be parsed")
    else:
        print("   No previous artifact available")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
