#!/usr/bin/env python3
"""
Summarize keyframe reconstruction metrics (PSNR, SSIM, LPIPS) from
`mapping_metrics_before_refine.csv` and `mapping_metrics_after_refine.csv`
across all datasets under an output directory.

Usage:
    python scripts_run/summarize_mapping_eval.py
    python scripts_run/summarize_mapping_eval.py --output_dir ./output
    python scripts_run/summarize_mapping_eval.py --output_dir ../WildGS-SLAM/output
"""

import argparse
import csv
import math
import os
from typing import Any, Dict, List, Optional, Tuple


def _read_metric_csv(filepath: str) -> Optional[Tuple[float, float, float]]:
    if not os.path.isfile(filepath):
        return None
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            row = next(reader, None)
            if not row or len(row) < 3:
                return None
            # Support header-based lookup as well as positional PSNR,SSIM,LPIPS
            if header:
                cols = {h.strip().upper(): i for i, h in enumerate(header)}
                if {"PSNR", "SSIM", "LPIPS"}.issubset(cols.keys()):
                    return (
                        float(row[cols["PSNR"]]),
                        float(row[cols["SSIM"]]),
                        float(row[cols["LPIPS"]]),
                    )
            return float(row[0]), float(row[1]), float(row[2])
    except Exception:
        return None


def _mean(vals: List[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return sum(clean) / len(clean) if clean else None


def _fmt(val: Optional[float], digits: int = 4, signed: bool = False) -> str:
    if val is None or not math.isfinite(float(val)):
        return "N/A"
    if signed:
        return f"{val:+.{digits}f}"
    return f"{val:.{digits}f}"


def parse_scene_mapping_metrics(scene_dir: str, scene_name: str) -> Optional[Dict[str, Any]]:
    before = _read_metric_csv(os.path.join(scene_dir, "mapping_metrics_before_refine.csv"))
    after = _read_metric_csv(os.path.join(scene_dir, "mapping_metrics_after_refine.csv"))
    if after is None:
        after = _read_metric_csv(os.path.join(scene_dir, "mapping_metrics.csv"))

    if before is None and after is None:
        return None

    b_psnr, b_ssim, b_lpips = before if before is not None else (None, None, None)
    a_psnr, a_ssim, a_lpips = after if after is not None else (None, None, None)
    d_psnr = (a_psnr - b_psnr) if (a_psnr is not None and b_psnr is not None) else None

    return {
        "scene": scene_name,
        "before_psnr": b_psnr,
        "before_ssim": b_ssim,
        "before_lpips": b_lpips,
        "after_psnr": a_psnr,
        "after_ssim": a_ssim,
        "after_lpips": a_lpips,
        "delta_psnr": d_psnr,
    }


def build_mean_row(records: List[Dict[str, Any]], label: str = "Mean") -> Dict[str, Any]:
    b_psnr = _mean([r["before_psnr"] for r in records])
    b_ssim = _mean([r["before_ssim"] for r in records])
    b_lpips = _mean([r["before_lpips"] for r in records])
    a_psnr = _mean([r["after_psnr"] for r in records])
    a_ssim = _mean([r["after_ssim"] for r in records])
    a_lpips = _mean([r["after_lpips"] for r in records])
    d_psnr = _mean([r["delta_psnr"] for r in records])
    return {
        "scene": label,
        "before_psnr": b_psnr,
        "before_ssim": b_ssim,
        "before_lpips": b_lpips,
        "after_psnr": a_psnr,
        "after_ssim": a_ssim,
        "after_lpips": a_lpips,
        "delta_psnr": d_psnr,
    }


CSV_COLUMNS = [
    ("scene", "Scene", 0, False),
    ("before_psnr", "Before_PSNR", 4, False),
    ("before_ssim", "Before_SSIM", 4, False),
    ("before_lpips", "Before_LPIPS", 4, False),
    ("after_psnr", "After_PSNR", 4, False),
    ("after_ssim", "After_SSIM", 4, False),
    ("after_lpips", "After_LPIPS", 4, False),
    ("delta_psnr", "Delta_PSNR", 4, True),
]


def write_dataset_csv(csv_path: str, rows: List[Dict[str, Any]]) -> None:
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([hdr for _, hdr, _, _ in CSV_COLUMNS])
        for r in rows:
            out = []
            for key, _, digits, signed in CSV_COLUMNS:
                val = r.get(key)
                if key == "scene":
                    out.append(str(val))
                else:
                    out.append(_fmt(val, digits, signed=signed))
            writer.writerow(out)


def print_dataset_table(dataset_name: str, scene_rows: List[Dict[str, Any]], mean_row: Dict[str, Any]) -> None:
    has_before = any(r["before_psnr"] is not None for r in scene_rows)
    if has_before:
        cols = [
            ("scene", "Scene", 0, "<", False),
            ("before_psnr", "Pre PSNR", 2, ">", False),
            ("before_ssim", "Pre SSIM", 4, ">", False),
            ("before_lpips", "Pre LPIPS", 4, ">", False),
            ("after_psnr", "PSNR", 2, ">", False),
            ("after_ssim", "SSIM", 4, ">", False),
            ("after_lpips", "LPIPS", 4, ">", False),
            ("delta_psnr", "dPSNR", 2, ">", True),
        ]
    else:
        cols = [
            ("scene", "Scene", 0, "<", False),
            ("after_psnr", "PSNR", 2, ">", False),
            ("after_ssim", "SSIM", 4, ">", False),
            ("after_lpips", "LPIPS", 4, ">", False),
        ]

    def _format_row(r: Dict[str, Any]) -> List[str]:
        return [
            str(r["scene"]) if k == "scene" else _fmt(r.get(k), d, signed=s)
            for k, _, d, _, s in cols
        ]

    f_scenes = [_format_row(r) for r in scene_rows]
    f_mean = _format_row(mean_row)
    headers = [h for _, h, _, _, _ in cols]

    widths = [
        max(len(headers[i]), len(f_mean[i]), *(len(row[i]) for row in f_scenes))
        for i in range(len(cols))
    ]

    def _line(vals: List[str]) -> str:
        return " | ".join(f"{v:{cols[i][3]}{widths[i]}}" for i, v in enumerate(vals))

    sep = "-+-".join("-" * w for w in widths)
    print(f"\n=== Dataset: {dataset_name} ({len(scene_rows)} scenes) ===")
    print(_line(headers))
    print(sep)
    for row in f_scenes:
        print(_line(row))
    print(sep)
    print(_line(f_mean))


def summarize_output_dir(output_dir: str) -> None:
    if not os.path.isdir(output_dir):
        raise FileNotFoundError(f"Output directory not found: {output_dir}")

    datasets = sorted(
        d for d in os.listdir(output_dir) if os.path.isdir(os.path.join(output_dir, d))
    )

    dataset_summary_rows: List[Dict[str, Any]] = []
    found_any = False

    for dataset in datasets:
        dataset_path = os.path.join(output_dir, dataset)
        scenes = sorted(
            s for s in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, s))
        )

        scene_rows: List[Dict[str, Any]] = []
        for scene in scenes:
            rec = parse_scene_mapping_metrics(os.path.join(dataset_path, scene), scene)
            if rec is not None:
                scene_rows.append(rec)

        if not scene_rows:
            continue

        found_any = True
        mean_row = build_mean_row(scene_rows, label="Mean")
        print_dataset_table(dataset, scene_rows, mean_row)

        csv_path = os.path.join(output_dir, f"{dataset}_mapping_eval.csv")
        write_dataset_csv(csv_path, scene_rows + [mean_row])
        print(f"Saved: {csv_path}")

        summary_row = dict(mean_row)
        summary_row["scene"] = f"{dataset} (mean, n={len(scene_rows)})"
        dataset_summary_rows.append(summary_row)

    if not found_any:
        print(f"No mapping_metrics_*.csv files found under {output_dir}/<dataset>/<scene>/")
        return

    if len(dataset_summary_rows) > 1:
        overall_csv = os.path.join(output_dir, "all_datasets_mapping_summary.csv")
        write_dataset_csv(overall_csv, dataset_summary_rows)
        print(f"\nSaved cross-dataset summary: {overall_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize mapping reconstruction metrics (PSNR/SSIM/LPIPS) per dataset."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./output",
        help="Path to the output directory containing <dataset>/<scene>/mapping_metrics_*.csv (default: ./output)",
    )
    args = parser.parse_args()
    summarize_output_dir(args.output_dir)


if __name__ == "__main__":
    main()
