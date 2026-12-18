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

## Results in this draft

The run is `cutlery_diffusion_v2_381eps_20261217_222437`, checkpoint 100000.
Training settings come from the checkpoint's `pretrained_model/train_config.json`.
The loss and training duration come from the training run's W&B output log.

`Script/eval_after_381.sh` recorded 50 official and 80 fixed generalization episodes.
Under `outputs/eval/<run>/100000_seed42/`, the inputs are `official/rollout.jsonl`
and `gen/rollout.jsonl`. G5 groups the official episodes by instruction wording.
The combined `report.txt` and `report.json` include the coverage comparison.

Coverage was computed separately with `scripts/store.py` (ingest, verify, compare)
using `my_specs/cutlery_arrangement/*.ttl` and the checkpoint's dataset root
`datasets/phy-ai-11/cutlery-arrangement@v2_backup_381eps_20261215_101410` (381 episodes).
The verifier checks the directory suffix against the repo ID
`phy-ai-11/cutlery-arrangement`, so the backup suffix triggers a warning.
The local path matches the training configuration. See `official/compare.txt`
and `official/verify.txt`. The three plots in `diffusion/figures/` are copies
of the official comparison plots. Fork x counts use the three equal bins
between 6.98 and 7.12 m specified by the position grid.

The shared ACT loss and generalization charts in `main.tex` still have pending
Diffusion panels. The Diffusion results appear in the tables and text.

Build: `latexmk -pdf main.tex` in `report/`, or download the PDF that GitHub Actions builds for every push.
The whole report must fit in 15 pages.
