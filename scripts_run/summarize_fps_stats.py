#!/usr/bin/env python3
"""
Summarize online FPS, per-frame latency, peak GPU VRAM, and offline refinement
statistics from `fps_stats.txt` across all datasets under an output directory.

Usage:
    python scripts_run/summarize_fps_stats.py
    python scripts_run/summarize_fps_stats.py --output_dir ./output
"""

import argparse
import csv
import math
import os
import re
from typing import Any, Dict, List, Optional


def _search_float(pattern: str, text: str) -> Optional[float]:
    m = re.search(pattern, text)
    return float(m.group(1)) if m else None


def _search_int(pattern: str, text: str) -> Optional[int]:
    m = re.search(pattern, text)
    return int(m.group(1)) if m else None


def parse_fps_stats(filepath: str, scene_fallback: str) -> Dict[str, Any]:
    """Parse both main_opt structured fps_stats.txt and legacy main format."""
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    # If legacy runs appended multiple times, parse the final section
    if "=== Online SLAM Runtime & Memory Summary ===" in text:
        text = text.split("=== Online SLAM Runtime & Memory Summary ===")[-1]

    rec: Dict[str, Any] = {
        "scene": scene_fallback,
        "frames": None,
        "keyframes": None,
        "gui": None,
        "overall_fps": None,
        "overall_ms_frame": None,
        "online_wall_s": None,
        "track_fps": None,
        "track_ms_frame": None,
        "track_ms_kf": None,
        "track_active_s": None,
        "map_fps": None,
        "map_ms_frame": None,
        "map_ms_kf": None,
        "map_active_s": None,
        "track_alloc_gib": None,
        "track_res_gib": None,
        "map_alloc_gib": None,
        "map_res_gib": None,
        "combined_alloc_gib": None,
        "combined_res_gib": None,
        "final_ba_s": None,
        "final_refine_s": None,
        "final_gaussians": None,
        "post_refine_alloc_gib": None,
    }

    m_scene = re.search(r"Scene:\s*([^\n]+)", text)
    if m_scene:
        rec["scene"] = m_scene.group(1).strip()

    rec["frames"] = _search_int(r"Frames:\s*(\d+)", text)
    rec["keyframes"] = _search_int(r"Keyframes:\s*(\d+)", text)
    m_gui = re.search(r"GUI:\s*(True|False)", text)
    if m_gui:
        rec["gui"] = m_gui.group(1) == "True"

    # New structured format
    rec["overall_fps"] = _search_float(r"Overall FPS:\s*([0-9.]+)", text)
    rec["overall_ms_frame"] = _search_float(r"Overall Latency:\s*([0-9.]+)\s*ms/frame", text)
    rec["online_wall_s"] = _search_float(r"Online Wall Time:\s*([0-9.]+)\s*s", text)

    rec["track_fps"] = _search_float(r"Tracking FPS:\s*([0-9.]+)", text)
    rec["track_ms_kf"] = _search_float(r"Tracking FPS:[^\n]*?([0-9.]+)\s*ms/KF", text)
    rec["track_active_s"] = _search_float(r"Tracking FPS:[^\n]*?Active Time:\s*([0-9.]+)\s*s", text)

    rec["map_fps"] = _search_float(r"Mapping FPS:\s*([0-9.]+)", text)
    rec["map_ms_kf"] = _search_float(r"Mapping FPS:[^\n]*?([0-9.]+)\s*ms/KF", text)
    rec["map_active_s"] = _search_float(r"Mapping FPS:[^\n]*?Active Time:\s*([0-9.]+)\s*s", text)

    # VRAM (prefer GiB, fallback to MB / 1024)
    def _parse_vram_pair(prefix: str):
        alloc_gib = _search_float(rf"{prefix}:\s*[0-9.]+\s*MB\s*\(([0-9.]+)\s*GiB\)", text)
        if alloc_gib is None:
            alloc_mb = _search_float(rf"{prefix}:\s*([0-9.]+)\s*MB", text)
            if alloc_mb is not None:
                alloc_gib = alloc_mb / 1024.0
        res_gib = _search_float(rf"{prefix}:[^\n]*?Reserved:\s*[0-9.]+\s*MB\s*\(([0-9.]+)\s*GiB\)", text)
        if res_gib is None:
            res_mb = _search_float(rf"{prefix}:[^\n]*?Reserved:\s*([0-9.]+)\s*MB", text)
            if res_mb is not None:
                res_gib = res_mb / 1024.0
        return alloc_gib, res_gib

    rec["track_alloc_gib"], rec["track_res_gib"] = _parse_vram_pair("Tracking Peak VRAM")
    rec["map_alloc_gib"], rec["map_res_gib"] = _parse_vram_pair("Mapping Peak VRAM")
    rec["combined_alloc_gib"], _ = _parse_vram_pair("Combined Peak Allocated VRAM")
    rec["combined_res_gib"], _ = _parse_vram_pair("Combined Peak Reserved VRAM")
    rec["post_refine_alloc_gib"], _ = _parse_vram_pair("Post-Refine Mapper Peak VRAM")

    # Offline post-processing
    rec["final_ba_s"] = _search_float(r"Final Global BA Time:\s*([0-9.]+)\s*s", text)
    rec["final_refine_s"] = _search_float(r"Final Refinement Time[^:]*:\s*([0-9.]+)\s*s", text)
    rec["final_gaussians"] = _search_int(r"Final Gaussians Count:\s*(\d+)", text)

    # Legacy main format fallback (take last occurrence if appended multiple times)
    if rec["overall_fps"] is None:
        m_all = re.findall(
            r"Whole Pipeline\s*-\s*Frames:\s*(\d+),\s*Time:\s*([0-9.]+)s,\s*FPS:\s*([0-9.]+)",
            text,
        )
        if m_all:
            fr, tm, fps = m_all[-1]
            rec["frames"] = int(fr)
            rec["online_wall_s"] = float(tm)
            rec["overall_fps"] = float(fps)

    if rec["track_fps"] is None:
        m_tr = re.findall(
            r"Tracking Thread\s*-\s*Frames:\s*(\d+),\s*Time:\s*([0-9.]+)s,\s*FPS:\s*([0-9.]+)",
            text,
        )
        if m_tr:
            fr, tm, fps = m_tr[-1]
            if rec["frames"] is None:
                rec["frames"] = int(fr)
            rec["track_active_s"] = float(tm)
            rec["track_fps"] = float(fps)

    if rec["map_fps"] is None:
        m_mp = re.findall(
            r"Mapping Thread\s*-\s*Frames:\s*(\d+),\s*Time:\s*([0-9.]+)s,\s*FPS:\s*([0-9.]+)",
            text,
        )
        if m_mp:
            fr, tm, fps = m_mp[-1]
            if rec["frames"] is None:
                rec["frames"] = int(fr)
            rec["map_active_s"] = float(tm)
            rec["map_fps"] = float(fps)

    # Derive consistent per-frame latencies & FPS when time + frames exist
    n_f = rec["frames"]
    if n_f and n_f > 0:
        if rec["online_wall_s"] is not None and rec["online_wall_s"] > 0:
            rec["overall_fps"] = n_f / rec["online_wall_s"]
            rec["overall_ms_frame"] = (rec["online_wall_s"] * 1000.0) / n_f
        elif rec["overall_fps"] is not None and rec["overall_fps"] > 0:
            rec["overall_ms_frame"] = 1000.0 / rec["overall_fps"]

        if rec["track_active_s"] is not None and rec["track_active_s"] > 0:
            rec["track_fps"] = n_f / rec["track_active_s"]
            rec["track_ms_frame"] = (rec["track_active_s"] * 1000.0) / n_f
        elif rec["track_fps"] is not None and rec["track_fps"] > 0:
            rec["track_ms_frame"] = 1000.0 / rec["track_fps"]

        if rec["map_active_s"] is not None and rec["map_active_s"] > 0:
            rec["map_fps"] = n_f / rec["map_active_s"]
            rec["map_ms_frame"] = (rec["map_active_s"] * 1000.0) / n_f
        elif rec["map_fps"] is not None and rec["map_fps"] > 0:
            rec["map_ms_frame"] = 1000.0 / rec["map_fps"]

    return rec


def _mean(vals: List[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return sum(clean) / len(clean) if clean else None


def _sum(vals: List[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return sum(clean) if clean else None


def _fmt(val: Optional[float], digits: int = 2) -> str:
    if val is None or not math.isfinite(float(val)):
        return "N/A"
    if digits == 0:
        return f"{int(round(val))}"
    return f"{val:.{digits}f}"


def build_aggregate_rows(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Build unweighted per-scene Mean and frame-weighted Total rows."""
    mean_row: Dict[str, Any] = {
        "scene": "Mean (per-scene)",
        "frames": _mean([r["frames"] for r in records]),
        "keyframes": _mean([r["keyframes"] for r in records]),
        "overall_fps": _mean([r["overall_fps"] for r in records]),
        "overall_ms_frame": _mean([r["overall_ms_frame"] for r in records]),
        "online_wall_s": _mean([r["online_wall_s"] for r in records]),
        "track_fps": _mean([r["track_fps"] for r in records]),
        "track_ms_frame": _mean([r["track_ms_frame"] for r in records]),
        "track_ms_kf": _mean([r["track_ms_kf"] for r in records]),
        "track_active_s": _mean([r["track_active_s"] for r in records]),
        "map_fps": _mean([r["map_fps"] for r in records]),
        "map_ms_frame": _mean([r["map_ms_frame"] for r in records]),
        "map_ms_kf": _mean([r["map_ms_kf"] for r in records]),
        "map_active_s": _mean([r["map_active_s"] for r in records]),
        "track_alloc_gib": _mean([r["track_alloc_gib"] for r in records]),
        "track_res_gib": _mean([r["track_res_gib"] for r in records]),
        "map_alloc_gib": _mean([r["map_alloc_gib"] for r in records]),
        "map_res_gib": _mean([r["map_res_gib"] for r in records]),
        "combined_alloc_gib": _mean([r["combined_alloc_gib"] for r in records]),
        "combined_res_gib": _mean([r["combined_res_gib"] for r in records]),
        "final_ba_s": _mean([r["final_ba_s"] for r in records]),
        "final_refine_s": _mean([r["final_refine_s"] for r in records]),
        "final_gaussians": _mean([r["final_gaussians"] for r in records]),
        "post_refine_alloc_gib": _mean([r["post_refine_alloc_gib"] for r in records]),
    }

    # Frame-weighted throughput across all scenes with both frames & timing
    tot_f_all = sum(r["frames"] for r in records if r["frames"] and r["online_wall_s"])
    tot_wall = sum(r["online_wall_s"] for r in records if r["frames"] and r["online_wall_s"])
    tot_f_tr = sum(r["frames"] for r in records if r["frames"] and r["track_active_s"])
    tot_tr = sum(r["track_active_s"] for r in records if r["frames"] and r["track_active_s"])
    tot_f_mp = sum(r["frames"] for r in records if r["frames"] and r["map_active_s"])
    tot_mp = sum(r["map_active_s"] for r in records if r["frames"] and r["map_active_s"])
    tot_kfs = sum(r["keyframes"] for r in records if r["keyframes"])

    weighted_row: Dict[str, Any] = {
        "scene": "Weighted (all frames)",
        "frames": _sum([r["frames"] for r in records]),
        "keyframes": tot_kfs if tot_kfs > 0 else None,
        "overall_fps": (tot_f_all / tot_wall) if tot_wall > 0 else None,
        "overall_ms_frame": (tot_wall * 1000.0 / tot_f_all) if tot_f_all > 0 else None,
        "online_wall_s": tot_wall if tot_wall > 0 else None,
        "track_fps": (tot_f_tr / tot_tr) if tot_tr > 0 else None,
        "track_ms_frame": (tot_tr * 1000.0 / tot_f_tr) if tot_f_tr > 0 else None,
        "track_ms_kf": (tot_tr * 1000.0 / tot_kfs) if (tot_tr > 0 and tot_kfs > 0) else None,
        "track_active_s": tot_tr if tot_tr > 0 else None,
        "map_fps": (tot_f_mp / tot_mp) if tot_mp > 0 else None,
        "map_ms_frame": (tot_mp * 1000.0 / tot_f_mp) if tot_f_mp > 0 else None,
        "map_ms_kf": (tot_mp * 1000.0 / tot_kfs) if (tot_mp > 0 and tot_kfs > 0) else None,
        "map_active_s": tot_mp if tot_mp > 0 else None,
        "track_alloc_gib": max((r["track_alloc_gib"] for r in records if r["track_alloc_gib"] is not None), default=None),
        "track_res_gib": max((r["track_res_gib"] for r in records if r["track_res_gib"] is not None), default=None),
        "map_alloc_gib": max((r["map_alloc_gib"] for r in records if r["map_alloc_gib"] is not None), default=None),
        "map_res_gib": max((r["map_res_gib"] for r in records if r["map_res_gib"] is not None), default=None),
        "combined_alloc_gib": max((r["combined_alloc_gib"] for r in records if r["combined_alloc_gib"] is not None), default=None),
        "combined_res_gib": max((r["combined_res_gib"] for r in records if r["combined_res_gib"] is not None), default=None),
        "final_ba_s": _sum([r["final_ba_s"] for r in records]),
        "final_refine_s": _sum([r["final_refine_s"] for r in records]),
        "final_gaussians": _mean([r["final_gaussians"] for r in records]),
        "post_refine_alloc_gib": max((r["post_refine_alloc_gib"] for r in records if r["post_refine_alloc_gib"] is not None), default=None),
    }
    return [mean_row, weighted_row]


CSV_COLUMNS = [
    ("scene", "Scene", 0),
    ("frames", "Frames", 0),
    ("keyframes", "Keyframes", 0),
    ("overall_fps", "Overall_FPS", 2),
    ("overall_ms_frame", "Overall_ms_per_frame", 2),
    ("online_wall_s", "Online_Wall_s", 2),
    ("track_fps", "Tracking_FPS", 2),
    ("track_ms_frame", "Tracking_ms_per_frame", 2),
    ("track_ms_kf", "Tracking_ms_per_KF", 1),
    ("track_active_s", "Tracking_Active_s", 2),
    ("map_fps", "Mapping_FPS", 2),
    ("map_ms_frame", "Mapping_ms_per_frame", 2),
    ("map_ms_kf", "Mapping_ms_per_KF", 1),
    ("map_active_s", "Mapping_Active_s", 2),
    ("track_alloc_gib", "Track_Peak_Alloc_GiB", 2),
    ("map_alloc_gib", "Map_Peak_Alloc_GiB", 2),
    ("combined_alloc_gib", "Combined_Peak_Alloc_GiB", 2),
    ("combined_res_gib", "Combined_Peak_Res_GiB", 2),
    ("final_ba_s", "Final_BA_s", 2),
    ("final_refine_s", "Final_Refine_s", 2),
    ("final_gaussians", "Final_Gaussians", 0),
    ("post_refine_alloc_gib", "PostRefine_Peak_Alloc_GiB", 2),
]


def write_dataset_csv(csv_path: str, rows: List[Dict[str, Any]]) -> None:
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([hdr for _, hdr, _ in CSV_COLUMNS])
        for r in rows:
            out = []
            for key, _, digits in CSV_COLUMNS:
                val = r.get(key)
                if key == "scene":
                    out.append(str(val))
                else:
                    out.append(_fmt(val, digits))
            writer.writerow(out)


def print_dataset_table(dataset_name: str, scene_rows: List[Dict[str, Any]], agg_rows: List[Dict[str, Any]]) -> None:
    cols = [
        ("scene", "Scene", 0, "<"),
        ("frames", "Frames", 0, ">"),
        ("keyframes", "KFs", 0, ">"),
        ("overall_fps", "FPS", 2, ">"),
        ("overall_ms_frame", "ms/f", 1, ">"),
        ("track_fps", "Trk FPS", 2, ">"),
        ("track_ms_frame", "Trk ms/f", 1, ">"),
        ("map_fps", "Map FPS", 2, ">"),
        ("map_ms_frame", "Map ms/f", 1, ">"),
        ("combined_alloc_gib", "Alloc GiB", 2, ">"),
        ("combined_res_gib", "Res GiB", 2, ">"),
        ("final_gaussians", "Gaussians", 0, ">"),
    ]

    def _format_row(r: Dict[str, Any]) -> List[str]:
        return [str(r["scene"]) if k == "scene" else _fmt(r.get(k), d) for k, _, d, _ in cols]

    formatted_scenes = [_format_row(r) for r in scene_rows]
    formatted_aggs = [_format_row(r) for r in agg_rows]
    headers = [h for _, h, _, _ in cols]

    widths = [
        max(len(headers[i]), *(len(row[i]) for row in formatted_scenes + formatted_aggs))
        for i in range(len(cols))
    ]

    def _line(vals: List[str]) -> str:
        parts = []
        for i, v in enumerate(vals):
            align = cols[i][3]
            parts.append(f"{v:{align}{widths[i]}}")
        return " | ".join(parts)

    sep = "-+-".join("-" * w for w in widths)
    print(f"\n=== Dataset: {dataset_name} ({len(scene_rows)} scenes) ===")
    print(_line(headers))
    print(sep)
    for row in formatted_scenes:
        print(_line(row))
    print(sep)
    for row in formatted_aggs:
        print(_line(row))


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
            stats_file = os.path.join(dataset_path, scene, "fps_stats.txt")
            if os.path.isfile(stats_file):
                scene_rows.append(parse_fps_stats(stats_file, scene_fallback=scene))

        if not scene_rows:
            continue

        found_any = True
        agg_rows = build_aggregate_rows(scene_rows)
        print_dataset_table(dataset, scene_rows, agg_rows)

        csv_path = os.path.join(output_dir, f"{dataset}_fps_stats.csv")
        write_dataset_csv(csv_path, scene_rows + agg_rows)
        print(f"Saved: {csv_path}")

        mean_copy = dict(agg_rows[0])
        mean_copy["scene"] = f"{dataset} (mean, n={len(scene_rows)})"
        dataset_summary_rows.append(mean_copy)

    if not found_any:
        print(f"No fps_stats.txt files found under {output_dir}/<dataset>/<scene>/")
        return

    if len(dataset_summary_rows) > 1:
        overall_csv = os.path.join(output_dir, "all_datasets_fps_summary.csv")
        write_dataset_csv(overall_csv, dataset_summary_rows)
        print(f"\nSaved cross-dataset summary: {overall_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize fps_stats.txt metrics per dataset under the output directory."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./output",
        help="Path to the output directory containing <dataset>/<scene>/fps_stats.txt (default: ./output)",
    )
    args = parser.parse_args()
    summarize_output_dir(args.output_dir)


if __name__ == "__main__":
    main()
