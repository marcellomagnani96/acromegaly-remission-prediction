#!/usr/bin/env python3
"""
ML_ACROMEGALY: COMPLETE PIPELINE RUNNER
===========================================
Executes the full project pipeline with logging and artifact-based summary.

"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from glob import glob
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
RESULTS_DIR = PROJECT_DIR / "results"
LOG_DIR = RESULTS_DIR / "_run_logs"

CORE_STEPS = [
    "01_data_validation.py",
    "02_nested_cv.py",
    "03_benchmark.py",
    "04_calibration.py",
    "05_feature_interpretation.py",
    "06_forest_plot.py",
]

FINAL_MODEL_STEPS = [
    "07_train_final_model.py",
    "08_export_model_json.py",
]


def latest_artifact(pattern: str) -> Optional[Path]:
    files = sorted(glob(str(RESULTS_DIR / pattern)))
    return Path(files[-1]) if files else None


def rel(path: Optional[Path]) -> Optional[str]:
    if path is None:
        return None
    try:
        return str(path.relative_to(PROJECT_DIR))
    except ValueError:
        return str(path)


def parse_nested_cv(path: Optional[Path]) -> Optional[Dict]:
    if path is None or not path.exists():
        return None
    df = pd.read_csv(path)
    if "AUC" not in df.columns or len(df) == 0:
        return None
    mean_auc = float(df["AUC"].mean())
    std_auc = float(df["AUC"].std(ddof=1)) if len(df) > 1 else 0.0
    ci_low = mean_auc - 1.96 * std_auc
    ci_high = mean_auc + 1.96 * std_auc
    return {
        "source_file": rel(path),
        "n_folds": int(len(df)),
        "auc_mean": mean_auc,
        "auc_std": std_auc,
        "auc_95ci": [ci_low, ci_high],
    }


def parse_benchmark(path: Optional[Path]) -> Optional[Dict]:
    if path is None or not path.exists():
        return None
    df = pd.read_csv(path)
    if len(df) == 0 or "Mean_AUC" not in df.columns:
        return None
    best_idx = df["Mean_AUC"].idxmax()
    best_row = df.loc[best_idx]
    return {
        "source_file": rel(path),
        "best_model": str(best_row["Model"]),
        "best_auc": float(best_row["Mean_AUC"]),
        "best_auc_std": float(best_row["Std_AUC"]),
    }


def _parse_metric_line(line: str) -> Optional[Tuple[str, float]]:
    stripped = line.strip()
    keys = ("ECE", "Brier", "H-L p-value", "AUC")
    if not stripped.startswith(keys):
        return None
    nums = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", stripped)
    if len(nums) < 1:
        return None
    if stripped.startswith("H-L p-value"):
        key = "hl_p"
    elif stripped.startswith("Brier"):
        key = "brier"
    elif stripped.startswith("ECE"):
        key = "ece"
    else:
        key = "auc"
    return key, float(nums[-1])


def parse_calibration(path: Optional[Path]) -> Optional[Dict]:
    if path is None or not path.exists():
        return None
    out: Dict[str, object] = {"source_file": rel(path)}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parsed = _parse_metric_line(line)
            if not parsed:
                continue
            key, value = parsed
            out[key] = value
    return out if len(out) > 1 else None


def stream_step(script_name: str, run_id: str) -> Dict[str, object]:
    script_path = SCRIPT_DIR / script_name
    log_path = LOG_DIR / f"{Path(script_name).stem}_{run_id}.log"

    print("\n" + "=" * 90)
    print(f"RUN STEP: {script_name}")
    print("=" * 90)

    cmd = [sys.executable, str(script_path)]
    started_at = datetime.now().isoformat(timespec="seconds")

    with open(log_path, "w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        try:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="")
                log_file.write(line)
            process.wait()
        except KeyboardInterrupt:
            process.kill()
            raise

    ended_at = datetime.now().isoformat(timespec="seconds")
    success = process.returncode == 0
    print(f"\nSTEP {'OK' if success else 'FAILED'}: {script_name} (exit={process.returncode})")

    return {
        "step": script_name,
        "success": success,
        "exit_code": process.returncode,
        "started_at": started_at,
        "ended_at": ended_at,
        "log_file": rel(log_path),
    }


def collect_artifact_summary() -> Dict[str, object]:
    nested = latest_artifact("NestedCV_Audit_*.csv")
    benchmark = latest_artifact("Benchmark_Audit_*.csv")
    calibration = latest_artifact("Calibration_Report_*.txt")

    return {
        "nested_cv": parse_nested_cv(nested),
        "benchmark": parse_benchmark(benchmark),
        "calibration": parse_calibration(calibration),
    }


def build_markdown(summary: Dict[str, object]) -> str:
    lines: List[str] = []
    lines.append("# Complete Pipeline Summary")
    lines.append("")
    lines.append(f"- Run ID: `{summary['run_id']}`")
    lines.append(f"- Timestamp: `{summary['timestamp']}`")
    lines.append("")

    lines.append("## Steps")
    lines.append("| Step | Status | Exit | Log |")
    lines.append("|------|--------|------|-----|")
    for s in summary["steps"]:
        status = "OK" if s["success"] else "FAILED"
        lines.append(f"| `{s['step']}` | {status} | `{s['exit_code']}` | `{s['log_file']}` |")
    lines.append("")

    artifacts = summary["artifacts"]
    lines.append("## Parsed Metrics (from artifacts)")
    lines.append("")

    if artifacts.get("nested_cv"):
        ncv = artifacts["nested_cv"]
        lines.append(
            f"- Nested CV AUC: `{ncv['auc_mean']:.4f} ± {ncv['auc_std']:.4f}` "
            f"(source: `{ncv['source_file']}`)"
        )
    if artifacts.get("benchmark"):
        b = artifacts["benchmark"]
        lines.append(
            f"- Benchmark best model: `{b['best_model']}` "
            f"(AUC `{b['best_auc']:.4f}`, source: `{b['source_file']}`)"
        )
    if artifacts.get("calibration"):
        c = artifacts["calibration"]
        if "ece" in c:
            lines.append(
                f"- Calibration (canonical OOF): ECE `{c['ece']:.4f}`, "
                f"Brier `{c['brier']:.4f}`, H-L p `{c['hl_p']:.4f}`, AUC `{c['auc']:.4f}` "
                f"(source: `{c['source_file']}`)"
            )

    lines.append("")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run complete ML_acromegaly pipeline and summarize artifact metrics."
    )
    parser.add_argument(
        "--skip-final-models",
        action="store_true",
        help="Skip steps 07-08 (final model training/export).",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue remaining steps even if one step fails.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    timestamp = datetime.now().isoformat(timespec="seconds")

    steps = list(CORE_STEPS)
    if not args.skip_final_models:
        steps.extend(FINAL_MODEL_STEPS)

    print("=" * 90)
    print("ML_ACROMEGALY_DEF - COMPLETE PIPELINE")
    print("=" * 90)
    print(f"Project dir: {PROJECT_DIR}")
    print(f"Run ID: {run_id}")
    print(f"Steps: {', '.join(steps)}")
    print("=" * 90)

    step_statuses: List[Dict[str, object]] = []
    all_ok = True

    for step in steps:
        status = stream_step(step, run_id)
        step_statuses.append(status)
        if not status["success"]:
            all_ok = False
            if not args.continue_on_error:
                break

    artifact_summary = collect_artifact_summary()
    summary = {
        "run_id": run_id,
        "timestamp": timestamp,
        "project_dir": str(PROJECT_DIR),
        "steps": step_statuses,
        "artifacts": artifact_summary,
    }

    json_path = RESULTS_DIR / f"Pipeline_Summary_{run_id}.json"
    md_path = RESULTS_DIR / f"Pipeline_Summary_{run_id}.md"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(build_markdown(summary))

    print("\n" + "=" * 90)
    print("PIPELINE SUMMARY SAVED")
    print(f"- {rel(json_path)}")
    print(f"- {rel(md_path)}")
    print("=" * 90)

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
