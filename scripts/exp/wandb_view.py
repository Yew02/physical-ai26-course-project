"""Build (or rebuild) the curated W&B workspace view of one training run: its training curves and every
evaluation that scripts/exp/eval.sh logged to it (official eval, stress test, generalization test, and the
action-horizon variants), one section each.

    uv run --no-project --with wandb-workspaces python scripts/exp/wandb_view.py --run-id hh84lvg3 \\
        --view-url "https://wandb.ai/phy-ai-11/cutlery-arrangement?nw=t8qnazqfaun"   # update that view
    uv run --no-project --with wandb-workspaces python scripts/exp/wandb_view.py --run-id <id> --name "Evaluation (diffusion)"
    ... --dry-run                                                                     # print the sections only

Needs WANDB_API_KEY. Sections come from the run's summary keys (<section>/<label>/...), so a new evaluation
appears after rerunning this script. The view is always built from scratch: loading a saved view and saving
it again resets the layout of its table panels (wandb-workspaces round trip), so --view-url only reuses the
view's identity.
"""

from __future__ import annotations

import argparse
import os
import re
from collections import defaultdict

TITLES = {"eval": "Official eval", "eval_stress": "Stress test", "eval_gen": "Generalization test"}
ORDER = {"eval": 0, "eval_stress": 1, "eval_gen": 2}
VIDEOS_TITLE = "videos (outcome and failure reason in the name and caption)"


def eval_groups(summary_keys) -> dict[tuple[str, str], list[str]]:
    """{(section, label): [keys]} for the evaluation keys of a run summary, e.g. ("eval_gen", "last_seed42_n50")."""
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for key in summary_keys:
        parts = key.split("/")
        if len(parts) >= 3 and re.fullmatch(r"eval(_stress|_gen)?(_h\d+)?", parts[0]):
            groups[(parts[0], parts[1])].append(key)
    return dict(groups)


def section_title(section: str, label: str, several_labels: bool) -> tuple[str, bool]:
    """(title, open?) of a section: the checkpoint's own horizon first and open, other horizons collapsed."""
    m = re.fullmatch(r"(eval(?:_stress|_gen)?)(?:_h(\d+))?", section)
    kind, horizon = m.group(1), m.group(2)
    title = TITLES[kind] + (f", horizon {horizon}" if horizon else " (horizon = checkpoint default)")
    if several_labels:
        title += f" [{label}]"
    return title, horizon is None


def sort_key(item) -> tuple:
    (section, label), _ = item
    m = re.fullmatch(r"(eval(?:_stress|_gen)?)(?:_h(\d+))?", section)
    horizon = int(m.group(2)) if m.group(2) else 10**6  # default horizon first, then larger before smaller
    return (-horizon, ORDER[m.group(1)], label)


def build_sections(run, ws, wr) -> list:
    summary = list(run.summary.keys())
    sections = []
    train = sorted(k for k in summary if k.startswith("train/") and k != "train/steps")
    plots = [wr.LinePlot(title=k.split("/", 1)[1], x="train/steps", y=[k],
                         layout=wr.Layout(x=8 * (i % 3), y=6 * (i // 3), w=8, h=6)) for i, k in enumerate(train)]
    sections.append(ws.Section(name="Training", panels=plots, is_open=True))
    groups = eval_groups(summary)
    labels_per_section = defaultdict(set)
    for section, label in groups:
        labels_per_section[section].add(label)
    for (section, label), keys in sorted(groups.items(), key=sort_key):
        prefix = f"{section}/{label}"
        title, is_open = section_title(section, label, len(labels_per_section[section]) > 1)
        videos = sorted(k for k in keys if k.startswith(f"{prefix}/videos/"))
        figures = sorted(k for k in keys if k.startswith(f"{prefix}/figures/"))
        panels, y = [], 0
        if f"{prefix}/metrics" in keys:
            panels.append(wr.WeavePanelSummaryTable(table_name=f"{prefix}/metrics", layout=wr.Layout(x=0, y=y, w=24, h=6)))
            y += 6
        row = []
        if f"{prefix}/success_table" in keys:
            row.append(wr.WeavePanelSummaryTable(table_name=f"{prefix}/success_table", layout=wr.Layout(x=0, y=y, w=10, h=9)))
        if figures:
            x = 10 if row else 0
            row.append(wr.MediaBrowser(title="figures", media_keys=figures, num_columns=1,
                                       layout=wr.Layout(x=x, y=y, w=24 - x, h=9)))
        if row:
            panels += row
            y += 9
        if videos:
            panels.append(wr.MediaBrowser(title=VIDEOS_TITLE, media_keys=videos, num_columns=3,
                                          layout=wr.Layout(x=0, y=y, w=24, h=8)))
            y += 8
        if f"{prefix}/episodes" in keys:
            panels.append(wr.WeavePanelSummaryTable(table_name=f"{prefix}/episodes", layout=wr.Layout(x=0, y=y, w=24, h=9)))
        sections.append(ws.Section(name=title, panels=panels, is_open=is_open))
    return sections


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--entity", default=os.environ.get("WANDB_ENTITY", "phy-ai-11"))
    p.add_argument("--project", default=os.environ.get("WANDB_PROJECT", "cutlery-arrangement"))
    p.add_argument("--run-id", required=True, help="W&B run id (not the display name), e.g. hh84lvg3")
    p.add_argument("--view-url", help="saved view to replace (keeps its URL); else a new view is created")
    p.add_argument("--name", default="Evaluation", help="name of a new view")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    import wandb
    import wandb_workspaces.reports.v2 as wr
    import wandb_workspaces.workspaces as ws

    run = wandb.Api().run(f"{a.entity}/{a.project}/{a.run_id}")
    sections = build_sections(run, ws, wr)
    for s in sections:
        print(f"{'+' if s.is_open else '-'} {s.name}: {len(s.panels)} panels")
    if a.dry_run:
        return
    name = a.name
    old = None
    if a.view_url:
        old = ws.Workspace.from_url(a.view_url)
        name = old.name
    view = ws.Workspace(entity=a.entity, project=a.project, name=name, sections=sections,
                        settings=ws.WorkspaceSettings(sort_panels_alphabetically=False, group_by_prefix="last"),
                        runset_settings=ws.RunsetSettings(filters=[ws.Metric("ID") == a.run_id]))
    if old is not None:
        for attr in ("_internal_name", "_internal_id", "_internal_updated_at"):
            setattr(view, attr, getattr(old, attr))
    view.save()
    print(view.url)


if __name__ == "__main__":
    main()
