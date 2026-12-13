"""Evaluation report from rollout logs with per-episode metrics (``exp_tool eval-report``, docs/TODO_eval.md).

Three columns: the official evaluation's episodes inside and beyond the dataset's coverage (from
``store.py compare``), and the stress test. Rows: success rate with a 95% confidence interval, mean
stage reached, median final distance of each object, median time to success, and the count of each
failure reason. Writes ``report.txt``, ``report.json`` and two figures (stage funnel, end positions).
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

FAILURE_REASONS = ("wrong_side", "never_grasped", "dropped", "imprecise", "timeout")
MAX_STAGE = 4
COLUMNS = ("inside coverage", "beyond coverage", "stress test")


def read_log(path: str | Path) -> tuple[dict, list[dict]]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    header = next((r for r in rows if r.get("type") == "header"), {})
    episodes = [r for r in rows if r.get("type") == "episode" and r.get("status") != "aborted"]
    return header, episodes


def inside_episodes(compare: dict | None) -> set[int] | None:
    """Episodes of the official run inside the dataset's coverage on every axis; None without a compare."""
    if not compare:
        return None
    combined = [c for c in compare.get("combined", []) if len(c.get("specs", [])) > 1]
    if combined:
        return {int(e) for e in combined[0].get("inside_runs", [])}
    inside = None
    for c in compare.get("comparisons", []):
        for axis in c.get("axes", []):
            covered = {int(e) for e, ok in axis.get("run_covered", {}).items() if ok}
            inside = covered if inside is None else inside & covered
    return inside


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% Wilson score interval of a success rate."""
    if n == 0:
        return None
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def summarize(episodes: list[dict]) -> dict:
    n = len(episodes)
    ok = sum(e["status"] == "succeeded" for e in episodes)
    with_metrics = [e["metrics"] for e in episodes if e.get("metrics")]
    stages = [m["stage"] for m in with_metrics]
    objects = sorted({o for m in with_metrics for o in m.get("final_distance_cm", {})})
    times = [m["time_to_success_s"] for m in with_metrics if m.get("time_to_success_s") is not None]
    reasons = {r: sum(m.get("failure_reason") == r for m in with_metrics) for r in FAILURE_REASONS}
    return {
        "episodes": n,
        "successes": ok,
        "success_rate": ok / n if n else None,
        "success_ci95": wilson(ok, n),
        "mean_stage": statistics.fmean(stages) if stages else None,
        "stage_counts": [sum(s >= k for s in stages) for k in range(MAX_STAGE + 1)],  # reached at least k
        "median_final_distance_cm": {o: statistics.median(m["final_distance_cm"][o] for m in with_metrics
                                                          if o in m.get("final_distance_cm", {}))
                                     for o in objects},
        "median_time_to_success_s": statistics.median(times) if times else None,
        "failure_reasons": reasons,
    }


def build_report(official: list[dict], inside: set[int] | None, stress: list[dict] | None) -> dict:
    columns: dict[str, dict | None] = {}
    if inside is None:
        columns["all (no compare)"] = summarize(official)
    else:
        columns["inside coverage"] = summarize([e for e in official if e["episode"] in inside])
        columns["beyond coverage"] = summarize([e for e in official if e["episode"] not in inside])
    columns["stress test"] = summarize(stress) if stress is not None else None
    if stress is not None:
        by_condition: dict[str, list[dict]] = {}
        for e in stress:
            by_condition.setdefault(e.get("beyond") or "?", []).append(e)
        columns["stress test"]["by_condition"] = {c: summarize(eps) for c, eps in sorted(by_condition.items())}
    return {"official_episodes": len(official), "columns": columns}


def _fmt(value, kind: str) -> str:
    if value is None:
        return "-"
    if kind == "rate":
        return f"{100 * value:.0f}%"
    if kind == "ci":
        return f"{100 * value[0]:.0f}-{100 * value[1]:.0f}%"
    return f"{value:.1f}" if isinstance(value, float) else str(value)


def report_text(report: dict, title: str = "") -> str:
    cols = {k: v for k, v in report["columns"].items() if v is not None}
    names = list(cols)
    objects = sorted({o for c in cols.values() for o in c["median_final_distance_cm"]})
    rows = [("episodes", [c["episodes"] for c in cols.values()], ""),
            ("successes", [c["successes"] for c in cols.values()], ""),
            ("success rate", [c["success_rate"] for c in cols.values()], "rate"),
            ("  95% interval", [c["success_ci95"] for c in cols.values()], "ci"),
            ("mean stage (0-4)", [c["mean_stage"] for c in cols.values()], ""),
            *[(f"median final dist {o} (cm)", [c["median_final_distance_cm"].get(o) for c in cols.values()], "")
              for o in objects],
            ("median time to success (s)", [c["median_time_to_success_s"] for c in cols.values()], ""),
            ("failure reasons", ["" for _ in cols], "")]
    rows += [(f"  {r}", [c["failure_reasons"][r] for c in cols.values()], "") for r in FAILURE_REASONS]
    width = max(len(r[0]) for r in rows) + 2
    colw = max(16, *(len(n) + 2 for n in names))
    lines = [title] if title else []
    lines.append("".ljust(width) + "".join(n.rjust(colw) for n in names))
    for label, values, kind in rows:
        lines.append(label.ljust(width) + "".join(_fmt(v, kind).rjust(colw) for v in values))
    stress = cols.get("stress test")
    if stress and stress.get("by_condition"):
        lines += ["", "stress test by condition beyond the recording range:"]
        for cond, s in stress["by_condition"].items():
            lines.append(f"  {cond:<10} {s['successes']}/{s['episodes']} succeeded, mean stage {_fmt(s['mean_stage'], '')}")
    lines += ["", "stage: 0 nothing lifted, 1 an object lifted, 2 one placed, 3 one placed + other lifted, 4 both placed",
              "failure reasons (first that applies): wrong_side, never_grasped, dropped, imprecise, timeout"]
    return "\n".join(lines) + "\n"


def stage_funnel(report: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = {k: v for k, v in report["columns"].items() if v is not None and v["episodes"]}
    fig, ax = plt.subplots(figsize=(7, 3.6))
    width = 0.8 / max(1, len(cols))
    for i, (name, c) in enumerate(cols.items()):
        share = [100 * k / c["episodes"] for k in c["stage_counts"]]
        ax.bar([s + (i - (len(cols) - 1) / 2) * width for s in range(MAX_STAGE + 1)], share, width,
               label=f"{name} (n={c['episodes']})")
    ax.set_xticks(range(MAX_STAGE + 1), ["started", "lifted 1", "placed 1", "lifted 2", "placed 2"])
    ax.set_ylabel("episodes reaching the stage (%)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def end_positions(sets: dict[str, list[dict]], path: Path, side_offset: float = 0.12,
                  half_size: float = 0.05) -> None:
    """Final object positions relative to the plate, with the target squares."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(6, 4.2))
    for x, label in ((-side_offset, "fork"), (side_offset, "knife")):
        ax.add_patch(Rectangle((x - half_size, -half_size), 2 * half_size, 2 * half_size, fill=False, lw=1.2, ls="--"))
        ax.text(x, half_size + 0.01, f"{label} target", ha="center", fontsize=8)
    ax.plot([0], [0], "+", color="grey", ms=10)
    ax.text(0, -0.015, "plate centre", ha="center", va="top", fontsize=8, color="grey")
    markers = {"fork": "o", "knife": "^"}
    for name, eps in sets.items():
        for obj, marker in markers.items():
            pts = [e["metrics"]["final_offset_m"][obj] for e in eps
                   if e.get("metrics", {}).get("final_offset_m", {}).get(obj) is not None]
            if pts:
                ax.scatter([p[0] for p in pts], [p[1] for p in pts], marker=marker, s=18, alpha=0.7,
                           label=f"{obj}, {name}")
    ax.set_aspect("equal")
    ax.set_xlabel("x from plate centre (m)")
    ax.set_ylabel("y from plate centre (m)")
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_report(out_dir: Path, official_log: Path, compare_json: Path | None = None,
                 stress_log: Path | None = None, title: str = "") -> dict:
    _, official = read_log(official_log)
    compare = json.loads(compare_json.read_text()) if compare_json and compare_json.exists() else None
    stress = None
    if stress_log is not None:
        _, stress = read_log(stress_log)
        starts = {}
        starts_path = _stress_starts_path(stress_log)
        if starts_path is not None:
            starts = {k: s for k, s in enumerate(json.loads(line) for line in starts_path.read_text().splitlines()
                                                 if line.strip())}
        for e in stress:
            e["beyond"] = starts.get(e["episode"], {}).get("beyond")
    report = build_report(official, inside_episodes(compare), stress)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    text = report_text(report, title)
    (out_dir / "report.txt").write_text(text)
    figures = out_dir / "figures"
    figures.mkdir(exist_ok=True)
    stage_funnel(report, figures / "stage_funnel.png")
    sets = {"official": official, **({"stress": stress} if stress is not None else {})}
    end_positions(sets, figures / "end_positions.png")
    return report


def _stress_starts_path(stress_log: Path) -> Path | None:
    header, _ = read_log(stress_log)
    path = header.get("starts")
    return Path(path) if path and Path(path).is_file() else None


def failure_videos(log_path: Path, videos_dir: Path | None, successes: int = 2) -> list[Path]:
    """One video per failure reason (the first episode of each) and up to ``successes`` successes."""
    if not videos_dir or not Path(videos_dir).is_dir():
        return []
    files = {int(p.stem.split("_")[1]): p for p in Path(videos_dir).glob("episode_*.mp4")
             if p.stem.split("_")[1].isdigit()}
    _, episodes = read_log(log_path)
    picked, seen = [], set()
    for e in episodes:
        reason = (e.get("metrics") or {}).get("failure_reason")
        if e["status"] == "failed" and reason and reason not in seen and e["episode"] in files:
            seen.add(reason)
            picked.append(files[e["episode"]])
    ok = [files[e["episode"]] for e in episodes if e["status"] == "succeeded" and e["episode"] in files]
    return sorted(picked + ok[:successes])
