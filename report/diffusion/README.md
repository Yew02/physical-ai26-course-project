# Diffusion Policy sections of the report

Each file is `\input` into `../main.tex` at its place in the report. Edit only these files;
`main.tex` does not need to change. Text in `\todo{...}` shows in red and must be replaced or
removed before submission.

| File | Where it appears |
|---|---|
| `numbers.tex` | All Diffusion cells of the three tables (training configuration, official evaluation, generalization test) |
| `abstract.tex` | Last sentence of the abstract |
| `method.tex` | 3 Policy Training: model architecture |
| `training.tex` | 4 Results: training loss paragraph |
| `results.tex` | 4 Results: after the official evaluation table |
| `gentest.tex` | 4 Results: generalization test, after the ACT v2 results |

## Where the numbers come from

1. Official evaluation:
   `scripts/exp/eval.sh --task cutlery_arrangement --run <diffusion run> --num_envs 4`
   writes `outputs/eval/<run>/<label>/report.md` (success, 95% CI, failure reasons). It also logs to W&B
   (section `eval/<label>`).
2. Generalization test: the same command with `--gen` (add `--reuse` if the official eval was already run).
   Per-group results are in `<label>/gen/report.md` and in W&B (section `eval_gen/<label>`).
   Groups: G1 near, G2 far (split knife -x / fork +x / fork -y), G3 lighting, G4 swapped.
   G5 (instruction) is read from the official run: success by name / by colour.
3. Figures (`../scripts/make_figures.py`):
   - Generalization bars: put the five (successes, runs) pairs into `POLICIES["Diffusion v2"]`,
     in the order Control, G1, G2, G3, G4.
   - Loss curve: add the run's training loss to `../figures/train_history.json`
     (same format as the ACT entries) and add a panel for it; Diffusion loss is on a different scale.
   Run: `uv run --with matplotlib python report/scripts/make_figures.py`.
   Then remove the `\todo` in the two figure captions in `main.tex`, or ask whoever maintains `main.tex`.

Build: `latexmk -pdf main.tex` in `report/`, or download the PDF that GitHub Actions builds for every push.
The whole report must fit in 15 pages.
