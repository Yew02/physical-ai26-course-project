"""Helper of the team workflow scripts (scripts/exp/*.sh). Runs in the general environment.

Subcommands (called by the shell scripts; see docs/team_workflow.md):

  finalize-contrib  write meta/provenance.jsonl and a dataset card into a freshly recorded contribution
  card-coverage     copy coverage figures (inspect.sh) into a dataset and show them in its card
  publish           check contributions, drop failed episodes, merge with the base version, write
                    provenance, card and preview images into a new local release
  upload            upload a local dataset folder to the Hub (optionally mirror it and tag it)
  tag-exists        exit 0 if the repo has the tag
  fetch             download a dataset revision, print the commit sha
  repo-sha          print the commit sha of a repo revision
  wandb-annotate    add tags and exp.* config to the W&B run of a finished training
  wandb-eval        log a rollout (and its compare result) to the W&B run of the checkpoint
  eval-report       report.txt, report.json and figures of an evaluation (official and stress test)
  rollout-summary   success counts of a rollout log
  policy-type       policy type of a checkpoint (config.json)

Provenance (meta/provenance.jsonl), one line per episode, in episode order:
  {"episode_index", "method": "state_machine"|"teleop", "who", "source_repo", "source_revision",
   "source_episode_index", "auto_success": true|false|null, "length_s", "seed", "git_commit", "recorded_at"}
``auto_success`` is the task's own success term at the end of the episode (simulator.utils.success_log).
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import os
import random
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROVENANCE = "meta/provenance.jsonl"


# ---------------------------------------------------------------- dataset reading (pandas only)


def _read_parquets(pattern: str):
    import pandas as pd

    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no parquet files match {pattern}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def dataset_info(root: Path) -> dict:
    return json.loads((root / "meta" / "info.json").read_text())


def episode_lengths(root: Path) -> dict[int, int]:
    eps = _read_parquets(str(root / "meta" / "episodes" / "*" / "*.parquet"))
    return {int(e): int(n) for e, n in zip(eps["episode_index"], eps["length"])}


def last_frame_positions(root: Path) -> dict[int, dict[str, list[float]]]:
    """Per episode, the object_position.<name> values of its last frame."""
    info = dataset_info(root)
    cols = [k for k in info["features"] if k.startswith("object_position.")]
    data = _read_parquets(str(root / "data" / "*" / "*.parquet"))[["episode_index", "frame_index", *cols]]
    last = data.sort_values("frame_index").groupby("episode_index").tail(1)
    out = {}
    for _, row in last.iterrows():
        out[int(row["episode_index"])] = {c.split(".", 1)[1]: [float(v) for v in row[c]] for c in cols}
    return out


def read_jsonl(path: Path) -> list[dict]:
    if not path or not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _max_diff(a: dict, b: dict) -> float:
    keys = set(a) & set(b)
    if not keys:
        return float("inf")
    return max(abs(x - y) for k in keys for x, y in zip(a[k], b[k]))


def match_success_log(episodes: dict[int, dict], log: list[dict], tol: float = 0.01) -> dict[int, dict]:
    """Map dataset episode -> success-log line. In order when the last-frame positions agree, else nearest."""
    log = [r for r in log if r.get("type") == "episode"]
    ep_ids = sorted(episodes)
    if len(log) == len(ep_ids) and all(
        _max_diff(episodes[e], r.get("final_positions", {})) <= tol for e, r in zip(ep_ids, log)
    ):
        return dict(zip(ep_ids, log))
    matched, free = {}, list(range(len(log)))
    for e in ep_ids:
        best = min(free, key=lambda i: _max_diff(episodes[e], log[i].get("final_positions", {})), default=None)
        if best is not None and _max_diff(episodes[e], log[best].get("final_positions", {})) <= 2 * tol:
            matched[e] = log[best]
            free.remove(best)
    return matched


# ---------------------------------------------------------------- hub helpers


def hf_api():
    from huggingface_hub import HfApi

    return HfApi(token=os.environ.get("HF_TOKEN"))


def tag_exists(repo: str, tag: str, repo_type: str = "dataset") -> bool:
    from huggingface_hub.utils import RepositoryNotFoundError

    try:
        refs = hf_api().list_repo_refs(repo, repo_type=repo_type)
    except RepositoryNotFoundError:
        return False
    return any(t.name == tag for t in refs.tags)


def repo_sha(repo: str, revision: str | None, repo_type: str = "dataset") -> str:
    api = hf_api()
    info = api.dataset_info(repo, revision=revision) if repo_type == "dataset" else api.model_info(repo, revision=revision)
    return info.sha


def fetch(repo: str, revision: str | None, dest: Path, repo_type: str = "dataset", tables_only: bool = False) -> str:
    """Download a repo revision; tables_only: only meta/ and data/ (no videos), enough for the verification store."""
    from huggingface_hub import snapshot_download

    sha = repo_sha(repo, revision, repo_type)
    snapshot_download(repo, repo_type=repo_type, revision=sha, local_dir=str(dest), token=os.environ.get("HF_TOKEN"),
                      allow_patterns=["meta/*", "data/*"] if tables_only else None)
    (dest / ".exp_source.json").write_text(json.dumps({"repo": repo, "revision": revision, "sha": sha}))
    return sha


def upload(folder: Path, repo: str, private: bool, tag: str | None, mirror: bool, message: str, repo_type="dataset"):
    api = hf_api()
    if tag and tag_exists(repo, tag, repo_type):
        raise SystemExit(f"{repo} already has tag {tag}: a released version is never overwritten; choose a new version")
    api.create_repo(repo, repo_type=repo_type, private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(folder),
        repo_id=repo,
        repo_type=repo_type,
        commit_message=message,
        ignore_patterns=[".exp_source.json", ".exp_repo_id", ".cache/**"],
        delete_patterns=["*"] if mirror else None,
    )
    sha = repo_sha(repo, None, repo_type)
    if tag:
        api.create_tag(repo, tag=tag, revision=sha, repo_type=repo_type, tag_message=message)
    print(f"uploaded {folder} -> https://huggingface.co/{'datasets/' if repo_type == 'dataset' else ''}{repo}"
          f" @ {sha}{' tag ' + tag if tag else ''}")
    return sha


# ---------------------------------------------------------------- dataset card


def _summary_table(prov: list[dict]) -> list[str]:
    from collections import Counter

    total = len(prov)
    lines = ["| Method | Episodes | Share |", "|---|---|---|"]
    for m, n in sorted(Counter(p["method"] for p in prov).items()):
        lines.append(f"| {m} | {n} | {100 * n / max(total, 1):.1f}% |")
    lines += ["", "| Who | Episodes |", "|---|---|"]
    for w, n in sorted(Counter(p.get("who", "?") for p in prov).items()):
        lines.append(f"| {w} | {n} |")
    return lines


def write_card(root: Path, title: str, body: list[str], private_note: bool = True) -> None:
    front = ["---", "tags:", "- LeRobot", "- phy-ai-11", "configs:", "- config_name: default",
             "  data_files: data/*/*.parquet", "---", ""]
    text = front + [f"# {title}", ""] + body
    if private_note:
        text += ["", "_Generated by scripts/exp (see docs/team_workflow.md). Do not edit by hand._"]
    (root / "README.md").write_text("\n".join(text) + "\n")


# ---------------------------------------------------------------- subcommands


def cmd_finalize_contrib(a) -> None:
    root = Path(a.dataset)
    lengths = episode_lengths(root)
    fps = dataset_info(root)["fps"]
    log = read_jsonl(Path(a.success_log)) if a.success_log else []
    matched = match_success_log(last_frame_positions(root), log) if log else {}
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    prov = []
    for e in sorted(lengths):
        m = matched.get(e)
        prov.append({
            "episode_index": e, "method": a.method, "who": a.who, "source_repo": a.repo,
            "source_revision": None, "source_episode_index": e,
            "auto_success": None if m is None else m.get("auto_success"),
            "length_s": round(lengths[e] / fps, 2), "seed": a.seed, "git_commit": a.git_commit,
            "recorded_at": stamp,
        })
    write_jsonl(root / PROVENANCE, prov)
    diff_text = Path(a.collection_diff).read_text() if a.collection_diff and Path(a.collection_diff).exists() else ""
    (root / "meta" / "collection_config.diff").write_text(diff_text)
    n_ok = sum(p["auto_success"] is True for p in prov)
    n_bad = sum(p["auto_success"] is False for p in prov)
    n_unk = sum(p["auto_success"] is None for p in prov)
    long_eps = [p["episode_index"] for p in prov if p["length_s"] > a.max_length_s]
    attempts = read_jsonl(Path(a.attempt_log)) if getattr(a, "attempt_log", None) else []
    attempt_rows = []
    if attempts:
        # Every attempt, saved or not (generate.py --attempt_log): failures are not in the dataset.
        shutil.copyfile(a.attempt_log, root / "meta" / "attempt_log.jsonl")
        n_saved = sum(bool(r.get("success")) for r in attempts)
        attempt_rows = [f"| State-machine attempts / saved | {len(attempts)} / {n_saved} "
                        f"({100 * n_saved / len(attempts):.0f}%; every attempt in `meta/attempt_log.jsonl`) |"]
    body = [
        f"Contribution recorded with **{a.method}** by **{a.who}** for task `{a.task_id}`.", "",
        "| Field | Value |", "|---|---|",
        *attempt_rows,
        f"| Episodes | {len(prov)} |",
        f"| Task success check passed / failed / unknown | {n_ok} / {n_bad} / {n_unk} |",
        f"| Episodes longer than {a.max_length_s:g} s (evaluation limit) | {len(long_eps)} |",
        f"| Seed | {a.seed} |", f"| Git commit | `{a.git_commit}` |", f"| Recorded at (UTC) | {stamp} |",
        f"| Note | {a.note or '-'} |", "",
        "Changes to the collection settings against upstream (`meta/collection_config.diff`):", "",
        "```", (diff_text.split("\n\n")[0] if diff_text else "none (upstream settings)")[:3000], "```",
    ]
    write_card(root, f"{a.repo} (contribution)", body)
    print(json.dumps({"episodes": len(prov), "auto_success_true": n_ok, "auto_success_false": n_bad,
                      "auto_success_unknown": n_unk, "longer_than_limit": long_eps}))
    if n_bad:
        print(f"WARNING: {n_bad} episode(s) fail the task's own success check; publish will drop them.", file=sys.stderr)


COVERAGE_DIR = "coverage"
COVERAGE_HEADING = "## Coverage"
CARD_FOOTER = "_Generated by scripts/exp"


def card_with_coverage(card: str, figures: list[str], spec_note: str) -> str:
    """The card text with a Coverage section (one image per figure, relative paths) before its footer.
    A section from an earlier call is replaced, so the step can be repeated."""
    lines = card.rstrip("\n").split("\n")
    if COVERAGE_HEADING in lines:  # drop the old section, up to the next heading or the footer
        start = lines.index(COVERAGE_HEADING)
        end = next((i for i in range(start + 1, len(lines))
                    if lines[i].startswith("## ") or lines[i].startswith(CARD_FOOTER)), len(lines))
        lines = lines[:start] + lines[end:]
    footer = next((i for i, line in enumerate(lines) if line.startswith(CARD_FOOTER)), len(lines))
    section = [COVERAGE_HEADING, "", spec_note, ""]
    for f in figures:
        section += [f"![{Path(f).stem}]({COVERAGE_DIR}/{Path(f).name})", ""]
    out = lines[:footer] + [""] + section + lines[footer:]
    text = "\n".join(out)
    while "\n\n\n" in text:  # one blank line between blocks
        text = text.replace("\n\n\n", "\n\n")
    return text.rstrip("\n") + "\n"


def cmd_card_coverage(a) -> None:
    """Copy coverage figures into <dataset>/coverage/ and show them in its README card."""
    root = Path(a.dataset)
    figs = sorted(glob.glob(str(Path(a.figures) / "*.png")))
    if not figs:
        print(f"no coverage figures in {a.figures}; card unchanged", file=sys.stderr)
        return
    (root / COVERAGE_DIR).mkdir(exist_ok=True)
    for f in figs:
        shutil.copyfile(f, root / COVERAGE_DIR / Path(f).name)
    note = (f"Episodes per cell of the team's coverage specs (`{a.spec_dir}`), from `scripts/exp/inspect.sh`. "
            "Pink cells have fewer episodes than the spec asks for.")
    card = root / "README.md"
    card.write_text(card_with_coverage(card.read_text() if card.exists() else "", figs, note))
    print(f"coverage figures in {root / COVERAGE_DIR}: {', '.join(Path(f).name for f in figs)}")


def _preview(root: Path, repo_id: str, episodes: list[int], out_dir: Path) -> list[Path]:
    """Save first/last frame of front and wrist cameras for each episode as one PNG."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from PIL import Image, ImageDraw

    ds = LeRobotDataset(repo_id, root=root)
    eps = _read_parquets(str(root / "meta" / "episodes" / "*" / "*.parquet")).set_index("episode_index")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for e in episodes:
        start, end = int(eps.loc[e, "dataset_from_index"]), int(eps.loc[e, "dataset_to_index"]) - 1
        tiles = []
        for idx in (start, end):
            item = ds[idx]
            for cam in ("observation.images.front", "observation.images.wrist"):
                img = (item[cam].permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype("uint8")
                tiles.append(Image.fromarray(img).resize((320, 240)))
        sheet = Image.new("RGB", (640, 500), "white")
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % 2) * 320, 20 + (i // 2) * 240))
        ImageDraw.Draw(sheet).text((5, 3), f"episode {e}: first frame (top), last frame (bottom); front | wrist", fill="black")
        p = out_dir / f"episode_{e:05d}.png"
        sheet.save(p)
        paths.append(p)
    return paths


def cmd_publish(a) -> None:
    from lerobot.datasets.aggregate import aggregate_datasets
    from lerobot.datasets.dataset_tools import delete_episodes
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    work = ROOT / "datasets" / "_publish" / f"{a.task}_{a.version}"
    out = ROOT / "datasets" / f"{a.dataset_repo}@{a.version}"
    if out.exists():
        raise SystemExit(f"{out} exists; delete it to rebuild the release")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    sources = []  # (repo, revision, local root, provenance rows)
    if a.base and a.base != "none":
        root = work / "base"
        sha = fetch(a.dataset_repo, a.base, root)
        prov = read_jsonl(root / PROVENANCE)
        if not prov:
            raise SystemExit(f"base {a.dataset_repo}@{a.base} has no {PROVENANCE}")
        sources.append((a.dataset_repo, a.base, sha, root, prov, False))
    for i, repo in enumerate(a.add):
        root = work / f"contrib_{i}"
        sha = fetch(repo, None, root)
        prov = read_jsonl(root / PROVENANCE)
        if not prov:
            raise SystemExit(f"{repo} has no {PROVENANCE}: record it with scripts/exp/record.sh")
        sources.append((repo, "main", sha, root, prov, True))
    if not sources:
        raise SystemExit("nothing to publish: give --base and/or --add")

    features = None
    report, roots, all_prov, new_eps = [], [], [], []
    for repo, rev, sha, root, prov, is_new in sources:
        info = dataset_info(root)
        if features is None:
            features = info["features"]
        elif info["features"] != features:
            raise SystemExit(f"{repo}: features differ from the other sources (recorded with other settings or "
                             "without --use_lerobot_recorder); it cannot be merged")
        drop = [p["episode_index"] for p in prov if is_new and p.get("auto_success") is False]
        unknown = [p["episode_index"] for p in prov if is_new and p.get("auto_success") is None]
        long_eps = [p["episode_index"] for p in prov if p.get("length_s", 0) > a.max_length_s]
        keep = [p for p in prov if p["episode_index"] not in drop]
        if drop:
            ds = LeRobotDataset(repo, root=root)
            clean = work / f"{root.name}_clean"
            delete_episodes(ds, drop, output_dir=clean, repo_id=repo)
            root = clean
        roots.append((repo, root))
        for p in keep:
            row = dict(p)
            if is_new:
                row.update(source_repo=repo, source_revision=sha, source_episode_index=p["episode_index"])
            row["episode_index"] = len(all_prov)
            all_prov.append(row)
            if is_new:
                new_eps.append(row["episode_index"])
        report.append({"repo": repo, "revision": rev, "sha": sha, "episodes": len(prov), "kept": len(keep),
                       "dropped_failed_success_check": drop, "unknown_success": unknown,
                       "longer_than_limit": long_eps})

    aggregate_datasets(repo_ids=[r for r, _ in roots], aggr_repo_id=a.dataset_repo,
                       roots=[p for _, p in roots], aggr_root=out)
    total = dataset_info(out)["total_episodes"]
    if total != len(all_prov):
        raise SystemExit(f"merged dataset has {total} episodes but provenance has {len(all_prov)}; aborting")
    write_jsonl(out / PROVENANCE, all_prov)

    body = [f"Release **{a.version}** of the `{a.task}` dataset (task `{a.task_id}`).", "",
            f"Base: `{a.base or 'none'}`. Total episodes: **{total}**.", "", "## Sources", "",
            "| Source | Revision | Episodes | Kept | Dropped (failed success check) | Unknown success | Longer than limit |",
            "|---|---|---|---|---|---|---|"]
    for r in report:
        body.append(f"| `{r['repo']}` | `{r['revision']}` `{r['sha'][:10]}` | {r['episodes']} | {r['kept']} | "
                    f"{len(r['dropped_failed_success_check'])} | {len(r['unknown_success'])} | {len(r['longer_than_limit'])} |")
    body += ["", "## Episodes per collection method and person", ""] + _summary_table(all_prov)
    body += ["", f"Published by {a.who} at {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}, "
             f"git commit `{a.git_commit}`. Per-episode origin: `{PROVENANCE}`."]
    write_card(out, f"{a.dataset_repo} {a.version}", body)

    preview_dir = ROOT / "outputs" / "publish" / a.task / a.version / "preview"
    rng = random.Random(0)
    pick = sorted(rng.sample(new_eps, min(a.preview, len(new_eps)))) if new_eps else []
    previews = _preview(out, a.dataset_repo, pick, preview_dir) if pick else []
    summary = {"version": a.version, "local_dir": str(out), "total_episodes": total, "sources": report,
               "preview": [str(p) for p in previews]}
    (preview_dir.parent / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def _wandb_run_id(output_dir: Path) -> str:
    runs = glob.glob(str(output_dir / "wandb" / "latest-run" / "run-*.wandb"))
    if not runs:
        raise SystemExit(f"no W&B run under {output_dir}/wandb (was --wandb.enable=true?)")
    return Path(runs[0]).stem.split("run-", 1)[1]


def cmd_wandb_annotate(a) -> None:
    import wandb

    manifest_path = Path(a.output_dir) / "exp_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    run_id = _wandb_run_id(Path(a.output_dir))
    manifest["wandb_run_id"] = run_id
    manifest_path.write_text(json.dumps(manifest, indent=2))
    run = wandb.Api().run(f"{a.entity}/{a.project}/{run_id}")
    run.tags = sorted(set(run.tags) | set(a.tags))
    run.config.update({"exp": manifest})
    run.update()
    print(f"W&B run {a.entity}/{a.project}/{run_id}: tags {run.tags}")


def rollout_counts(log_path: Path) -> dict:
    rows = read_jsonl(log_path)
    eps = [r for r in rows if r.get("type") == "episode"]
    done = [r for r in eps if r.get("status") != "aborted"]
    ok = sum(r.get("status") == "succeeded" for r in done)
    header = next((r for r in rows if r.get("type") == "header"), {})
    return {"runs": len(done), "successes": ok, "success_rate": ok / len(done) if done else None,
            "aborted": len(eps) - len(done), "seed": header.get("seed"), "eval_file": header.get("eval_file"),
            "eval_sha256": header.get("eval_sha256")}


EVAL_TABLE_COLUMNS = ["scope", "split", "runs", "successes", "success_rate"]


def _rate(ok: int, n: int) -> float | None:
    return ok / n if n else None


def eval_split_rows(counts: dict, comp: dict | None) -> list[list]:
    """Rows of the eval summary table: all runs, then each spec and the combined block, inside and
    outside the dataset's coverage (store.py compare)."""
    rows = [["all", "all", counts["runs"], counts["successes"], counts["success_rate"]]]
    blocks = [(Path(c["spec"]).stem, c) for c in (comp or {}).get("comparisons", [])]
    blocks += [("combined", c) for c in (comp or {}).get("combined", []) if len(c.get("specs", [])) > 1]
    for name, c in blocks:
        n, ok = c.get("runs", 0), c.get("successes", 0)
        n_in, ok_in = c.get("runs_in_distribution", 0), c.get("successes_in_distribution", 0)
        rows.append([name, "in_coverage", n_in, ok_in, _rate(ok_in, n_in)])
        rows.append([name, "out_of_coverage", n - n_in, ok - ok_in, _rate(ok - ok_in, n - n_in)])
    return rows


def _flatten(prefix: str, value, out: dict) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            _flatten(f"{prefix}.{k}" if prefix else str(k), v, out)
    elif isinstance(value, (list, tuple)) and all(isinstance(v, (int, float)) for v in value):
        for i, v in enumerate(value):
            out[f"{prefix}[{i}]"] = round(float(v), 4)
    else:
        out[prefix] = value


EPISODE_METRIC_KEYS = ("stage", "failure_reason", "time_to_success_s", "final_distance_cm")


def episode_rows(log_path: Path) -> tuple[list[str], list[list]]:
    """One row per episode of a rollout log: index, status, instruction, its metrics (stage, failure
    reason, time to success, final distances) and every starting factor."""
    eps = [r for r in read_jsonl(log_path) if r.get("type") == "episode"]
    flat = []
    for r in eps:
        f: dict = {}
        metrics = r.get("metrics") or {}
        _flatten("", {k: metrics[k] for k in EPISODE_METRIC_KEYS if k in metrics}, f)
        _flatten("", r.get("factors", {}), f)
        flat.append(f)
    metric_cols = [k for k in sorted({k for f in flat for k in f}) if k.startswith(EPISODE_METRIC_KEYS)]
    metric_cols.sort(key=lambda k: next(i for i, m in enumerate(EPISODE_METRIC_KEYS) if k.startswith(m)))
    factor_cols = sorted({k for f in flat for k in f} - set(metric_cols))
    factor_cols = metric_cols + factor_cols
    cols = ["episode", "status", "instruction"] + factor_cols
    rows = [[r.get("episode"), r.get("status"), r.get("instruction")] + [f.get(k) for k in factor_cols]
            for r, f in zip(eps, flat)]
    return cols, rows


def pick_videos(videos_dir: str | None, limit: int) -> list[Path]:
    """Videos of the rollout (episode_<n>_<status>.mp4), failures and successes interleaved, at most
    ``limit``, so a run with both shows some of each."""
    if not videos_dir or limit <= 0 or not Path(videos_dir).is_dir():
        return []
    files = sorted(Path(videos_dir).glob("*.mp4"))
    ok = [f for f in files if "succeeded" in f.stem]
    bad = [f for f in files if "succeeded" not in f.stem]
    picked = []
    while (ok or bad) and len(picked) < limit:
        for group in (bad, ok):
            if group and len(picked) < limit:
                picked.append(group.pop(0))
    return sorted(picked)


def _eval_report_module():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import eval_report

    return eval_report


def cmd_eval_report(a) -> None:
    er = _eval_report_module()
    er.write_report(Path(a.out), Path(a.rollout_log), Path(a.compare_json) if a.compare_json else None,
                    Path(a.stress_log) if a.stress_log else None, title=a.title)
    print((Path(a.out) / "report.txt").read_text(), end="")


def action_horizon(rollout_log: Path) -> int | None:
    """n_action_steps that rollout.py used, from the rollout.out beside the log ("[SyncPolicy] ... n_action_steps=N")."""
    out = rollout_log.with_name("rollout.out")
    if not out.exists():
        return None
    m = re.search(r"\[SyncPolicy\].*?\bn_action_steps=(\d+)", out.read_text(errors="replace"))
    return int(m.group(1)) if m else None


METRICS_COLUMNS = ["group", "episodes", "successes", "success_rate", "ci95_low", "ci95_high", "mean_stage",
                   "median_dist_fork_cm", "median_dist_knife_cm", "median_time_to_success_s", "wrong_side",
                   "never_grasped", "dropped", "imprecise", "timeout", "action_horizon"]


def metrics_rows(groups: dict[str, dict | None], horizon: int | None) -> list[list]:
    """One row per group of eval-report columns (report.json), in METRICS_COLUMNS order; empty groups skipped."""
    rows = []
    for name, col in groups.items():
        if not col or not col.get("episodes"):
            continue
        ci = col.get("success_ci95") or [None, None]
        dist = col.get("median_final_distance_cm") or {}
        fail = col.get("failure_reasons") or {}
        rows.append([name, col.get("episodes"), col.get("successes"), col.get("success_rate"), ci[0], ci[1],
                     col.get("mean_stage"), dist.get("fork"), dist.get("knife"), col.get("median_time_to_success_s"),
                     *(fail.get(r, 0) for r in ("wrong_side", "never_grasped", "dropped", "imprecise", "timeout")),
                     horizon])
    return [[round(v, 3) if isinstance(v, float) else v for v in row] for row in rows]


def eval_sections(label: str, test: str = "eval_stress") -> tuple[str, str]:
    """W&B section prefixes (official, start-list test) of an evaluation label; ``test`` is the test's section
    (eval_stress, or eval_gen for the generalization test). ..._h<N> (eval.sh with another action horizon)
    gets its own sections eval_h<N>/ and <test>_h<N>/."""
    m = re.fullmatch(r"(.+)_h(\d+)", label)
    if m is None:
        return f"eval/{label}", f"{test}/{label}"
    return f"eval_h{m.group(2)}/{m.group(1)}", f"{test}_h{m.group(2)}/{m.group(1)}"


def video_title(video: Path, rollout_log: Path) -> tuple[str, str]:
    """W&B key and caption of an episode video (episode_<n>_<status>.mp4): the outcome and, for a failure, its
    reason, e.g. ("ep030_failed_dropped", "episode 30: failed (dropped), fork lifted, knife lifted")."""
    parts = video.stem.split("_")
    if len(parts) < 3 or not parts[1].isdigit():
        return video.stem, video.stem
    ep, status = int(parts[1]), "_".join(parts[2:])
    _, episodes = _eval_report_module().read_log(rollout_log)
    m = next((e.get("metrics") or {} for e in episodes if e.get("episode") == ep), {})
    reason = m.get("failure_reason")
    name = f"ep{ep:03d}_{status}" + (f"_{reason}" if reason else "")
    caption = f"episode {ep}: {status}" + (f" ({reason})" if reason else "")
    objects = m.get("objects") or {}
    states = [f"{o} " + ("placed" if s.get("placed") else "lifted" if s.get("lifted") else "not lifted")
              for o, s in sorted(objects.items())]
    if m.get("time_to_success_s") is not None:
        states.append(f"{m['time_to_success_s']:.1f} s")
    return name, caption + (", " + ", ".join(states) if states else "")


def cmd_wandb_eval(a) -> None:
    import wandb

    manifest = json.loads(Path(a.manifest).read_text())
    counts = rollout_counts(Path(a.rollout_log))
    comp = json.loads(Path(a.compare_json).read_text()) if a.compare_json and Path(a.compare_json).exists() else None
    report = json.loads(Path(a.report_json).read_text()) if a.report_json and Path(a.report_json).exists() else None
    stress_counts = rollout_counts(Path(a.stress_log)) if a.stress_log else None
    official, stress = eval_sections(a.label, a.stress_section)
    cols = (report or {}).get("columns") or {}
    h_off = action_horizon(Path(a.rollout_log))
    h_str = action_horizon(Path(a.stress_log)) if a.stress_log else None

    # Panels: tables, figures and videos only. Single numbers are not logged to the history (W&B would draw a
    # one-point line chart for each); they are table cells, and the headline ones also go to the summary so the
    # runs table can compare runs.
    data: dict = {}
    if not a.skip_official:
        data[f"{official}/metrics"] = wandb.Table(
            columns=METRICS_COLUMNS,
            data=metrics_rows({"inside coverage": cols.get("inside coverage"),
                               "beyond coverage": cols.get("beyond coverage")}, h_off))
        data[f"{official}/success_table"] = wandb.Table(columns=EVAL_TABLE_COLUMNS,
                                                        data=eval_split_rows(counts, comp))
        names, rows = episode_rows(Path(a.rollout_log))
        data[f"{official}/episodes"] = wandb.Table(columns=names, data=rows)
    st = cols.get("stress test")
    if a.stress_log:
        groups = {"all": st, **{f"beyond: {c}": v for c, v in ((st or {}).get("by_condition") or {}).items()}}
        data[f"{stress}/metrics"] = wandb.Table(columns=METRICS_COLUMNS, data=metrics_rows(groups, h_str))
        names, rows = episode_rows(Path(a.stress_log))
        data[f"{stress}/episodes"] = wandb.Table(columns=names, data=rows)
    fig_dirs = () if a.skip_official else (a.figures_dir, a.report_figures_dir)
    for fig_dir in dict.fromkeys(str(Path(d).resolve()) for d in fig_dirs if d):
        for fig in sorted(glob.glob(str(Path(fig_dir) / "*.png")))[:12]:
            data[f"{official}/figures/{Path(fig).stem}"] = wandb.Image(fig)
    # Videos: one per failure reason and 1-2 successes when the log has metrics, else failures and successes mixed.
    er = _eval_report_module()
    videos = [] if a.skip_official else [
        (official, a.rollout_log, v) for v in (er.failure_videos(Path(a.rollout_log), a.videos_dir)
                                               or pick_videos(a.videos_dir, a.max_videos))]
    if a.stress_log:
        videos += [(stress, a.stress_log, v) for v in er.failure_videos(Path(a.stress_log), a.stress_videos_dir)]
    for section, log, vid in videos:
        name, caption = video_title(vid, Path(log))
        data[f"{section}/videos/{name}"] = wandb.Video(str(vid), caption=caption, format="mp4")

    summary = {f"{official}/success_rate": counts["success_rate"], f"{official}/runs": counts["runs"],
               f"{official}/seed": counts["seed"], f"{official}/action_horizon": h_off,
               f"{official}/git_commit": a.git_commit,  # the evaluating code; can differ from the training commit
               f"{official}/eval_file": counts["eval_file"], f"{official}/eval_sha256": counts["eval_sha256"]}
    if a.skip_official:
        summary = {}
    if stress_counts is not None:
        summary.update({f"{stress}/success_rate": stress_counts["success_rate"],
                        f"{stress}/runs": stress_counts["runs"], f"{stress}/action_horizon": h_str})
    summary = {k: v for k, v in summary.items() if v is not None}

    # disable_git: resuming the training run must not replace its git commit (the training code) with
    # the commit of the evaluation; that one goes to <section>/git_commit above.
    run = wandb.init(entity=a.entity, project=a.project, id=manifest["wandb_run_id"], resume="allow",
                     settings=wandb.Settings(disable_git=True))
    run.log(data)
    for k, v in summary.items():
        run.summary[k] = v
    # Files keep their path under the evaluation's output folder (<label>_<time>/rollout.jsonl,
    # <label>_<time>/stress/rollout.jsonl, ...), so evaluations and the stress log never replace each other.
    base = str(Path(a.rollout_log).resolve().parent.parent)
    official_files = () if a.skip_official else (a.rollout_log, a.compare_json if comp is not None else None)
    for f in (*official_files, a.stress_log, a.report_json):
        if f and Path(f).exists():
            run.save(str(Path(f).resolve()), base_path=base, policy="now")
    run.finish()
    print(json.dumps({"label": a.label, **summary}, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    cc = sub.add_parser("card-coverage")
    cc.add_argument("--dataset", required=True)
    cc.add_argument("--figures", required=True)
    cc.add_argument("--spec-dir", default="my_specs")

    f = sub.add_parser("finalize-contrib")
    f.add_argument("--attempt-log")
    for k in ("dataset", "repo", "method", "who", "task-id", "git-commit"):
        f.add_argument(f"--{k}", required=True)
    f.add_argument("--success-log")
    f.add_argument("--collection-diff")
    f.add_argument("--seed", type=int)
    f.add_argument("--note", default="")
    f.add_argument("--max-length-s", type=float, default=1e9)

    pb = sub.add_parser("publish")
    for k in ("task", "task-id", "dataset-repo", "version", "who", "git-commit"):
        pb.add_argument(f"--{k}", required=True)
    pb.add_argument("--base")
    pb.add_argument("--add", nargs="*", default=[])
    pb.add_argument("--max-length-s", type=float, default=1e9)
    pb.add_argument("--preview", type=int, default=6)

    u = sub.add_parser("upload")
    u.add_argument("--folder", required=True)
    u.add_argument("--repo", required=True)
    u.add_argument("--tag")
    u.add_argument("--mirror", action="store_true")
    u.add_argument("--private", type=int, default=1)
    u.add_argument("--message", default="upload")
    u.add_argument("--repo-type", default="dataset")

    t = sub.add_parser("tag-exists")
    t.add_argument("--repo", required=True)
    t.add_argument("--tag", required=True)

    fe = sub.add_parser("fetch")
    fe.add_argument("--repo", required=True)
    fe.add_argument("--revision", required=True)
    fe.add_argument("--dest", required=True)
    fe.add_argument("--tables-only", action="store_true", help="only meta/ and data/ (no videos)")

    rs = sub.add_parser("repo-sha")
    rs.add_argument("--repo", required=True)
    rs.add_argument("--revision")
    rs.add_argument("--repo-type", default="dataset")

    wa = sub.add_parser("wandb-annotate")
    wa.add_argument("--output-dir", required=True)
    wa.add_argument("--entity", required=True)
    wa.add_argument("--project", required=True)
    wa.add_argument("--tags", nargs="*", default=[])

    we = sub.add_parser("wandb-eval")
    for k in ("manifest", "rollout-log", "entity", "project", "label"):
        we.add_argument(f"--{k}", required=True)
    we.add_argument("--git-commit", required=True)
    we.add_argument("--compare-json")
    we.add_argument("--figures-dir")
    we.add_argument("--videos-dir")
    we.add_argument("--max-videos", type=int, default=6)
    we.add_argument("--stress-log")
    we.add_argument("--stress-videos-dir")
    we.add_argument("--stress-section", default="eval_stress",
                    help="W&B section of the start-list test: eval_stress, or eval_gen (generalization test)")
    we.add_argument("--skip-official", action="store_true",
                    help="log only the start-list test (no new official rollout: --stress-only, --gen --reuse)")
    we.add_argument("--report-json")
    we.add_argument("--report-figures-dir")

    rep = sub.add_parser("eval-report")
    rep.add_argument("--rollout-log", required=True)
    rep.add_argument("--out", required=True)
    rep.add_argument("--compare-json")
    rep.add_argument("--stress-log")
    rep.add_argument("--title", default="")

    rsum = sub.add_parser("rollout-summary")
    rsum.add_argument("--log", required=True)

    pt = sub.add_parser("policy-type")
    pt.add_argument("--checkpoint", required=True)

    a = p.parse_args()
    if a.cmd == "finalize-contrib":
        cmd_finalize_contrib(a)
    elif a.cmd == "card-coverage":
        cmd_card_coverage(a)
    elif a.cmd == "publish":
        cmd_publish(a)
    elif a.cmd == "upload":
        upload(Path(a.folder), a.repo, bool(a.private), a.tag, a.mirror, a.message, a.repo_type)
    elif a.cmd == "tag-exists":
        sys.exit(0 if tag_exists(a.repo, a.tag) else 1)
    elif a.cmd == "fetch":
        print(fetch(a.repo, a.revision, Path(a.dest), tables_only=a.tables_only))
    elif a.cmd == "repo-sha":
        print(repo_sha(a.repo, a.revision, a.repo_type))
    elif a.cmd == "wandb-annotate":
        cmd_wandb_annotate(a)
    elif a.cmd == "wandb-eval":
        cmd_wandb_eval(a)
    elif a.cmd == "eval-report":
        cmd_eval_report(a)
    elif a.cmd == "rollout-summary":
        print(json.dumps(rollout_counts(Path(a.log)), indent=2))
    elif a.cmd == "policy-type":
        print(json.loads((Path(a.checkpoint) / "config.json").read_text())["type"])


if __name__ == "__main__":
    main()
