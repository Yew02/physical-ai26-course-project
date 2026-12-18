# Team Workflow (group phy-ai-11)

[中文版](team_workflow.zh-TW.md)

This page is the group's agreement on how datasets, trainings and evaluations are
made, so that several people can update one dataset without mixing up
experiments. The rules are enforced by the scripts in `scripts/exp/`: use them
instead of calling `generate.py`, `teleop.py`, `lerobot-train` or `rollout.py`
directly. Each script stops with a message when a rule is broken.

The course pipeline itself is described in [Getting Started](getting_started.md);
this page only adds the team layer on top of it.

## 1. The loop

```text
 record (anyone)  ──▶  publish vN (maintainer)  ──▶  train (anyone)  ──▶  eval + compare (anyone)
 contribution repo     check, merge, review,         on the tag vN         rollout, coverage,
 sm or teleop          upload, tag vN                W&B run               W&B summary
        ▲                                                                        │
        └──────────── decide what to record next (team, from compare) ◀─────────┘
```

| Step | Script | Who | Runs in |
|---|---|---|---|
| Check a task is ready | `scripts/exp/check_task.sh --task <t>` | whoever adds or changes a task | simulator env |
| Record | `scripts/exp/record.sh --task <t> --method sm\|teleop --num N` | anyone | simulator env (sm: Colab, Brev or a Linux PC with an RTX GPU; teleop: a desktop with the Isaac Sim window) |
| Inspect coverage | `scripts/exp/inspect.sh --task <t> --data vN\|--repo <id>\|--dataset <dir>` | anyone | general env, any computer (no GPU) |
| Publish a version | `scripts/exp/publish.sh --task <t> --version vN --base vM --add <repos>` then `--push` | dataset maintainer only | general env |
| Train | `scripts/exp/train.sh --task <t> --data vN --policy <p>` | anyone | general env |
| Evaluate | `scripts/exp/eval.sh --task <t> --run <job>` | anyone | simulator env + general env |

## 2. Rules and how they are enforced

| Rule | Why | Enforced by |
|---|---|---|
| Nobody writes into a released dataset. Recordings go to a new contribution repo `phy-ai-11/<task>-contrib-<who>-<method>-<time>`. | Two people appending to one dataset at once corrupts it, and old results stop being reproducible. | `record.sh` always creates a new repo; HF org roles (only the maintainer can write the release repo). |
| A release is a tag `v1`, `v2`, ... and is never changed. | Every training points at fixed data. | `publish.sh` refuses an existing tag. |
| Training uses a tag, never `main`. | The data cannot change under a running experiment. | `train.sh --data` accepts only `vN`. |
| No result from uncommitted or unpushed code. | Every dataset, checkpoint and evaluation records the git commit it came from; others can only reproduce it if the commit is on GitHub. | `record.sh`, `publish.sh`, `train.sh`, `eval.sh` refuse uncommitted changes to tracked files and commits that are not on `origin`. W&B keeps the training commit of a run; each evaluation adds its own as `eval/<label>/git_commit`. |
| Pushed history is never rewritten (no force-push, no squash or rebase of pushed commits). | Datasets, checkpoints and W&B runs point to commits; a rewritten history removes them and the results can no longer be reproduced. | Agreement; on `main` also branch protection. Merge pull requests with **Create a merge commit**. |
| Every episode records how it was made (method, person, seed, commit) and whether the task's own success check passed. | The report needs the share of each collection method; teleop episodes are saved by the operator, the state machine uses its own looser check. | `record.sh` writes `meta/provenance.jsonl`; `publish.sh` drops episodes that fail the success check. |
| A new version is looked at before it is released. | Coverage numbers do not show a bad grasp or a wrong camera. | `publish.sh` builds locally and renders previews; `--push` is a separate step. |
| All runs log to W&B team `phy-ai-11`, project per task, with fixed names and tags. | Runs of different people and data versions stay comparable. | `train.sh` sets entity, project, name, tags, notes; `eval.sh` writes the results into the same run. |
| Evaluation uses the course eval file, a fixed seed and episode count. | Checkpoints are compared on the same scenes. | `eval.sh` takes `EVAL_FILE`, `EVAL_SEED`, `EVAL_ROUNDS` from the task registry. |
| Tokens never enter the repository. | Course rule; the repository is shared. | Tokens live in `~/.config/phy-ai-11/secrets.env` (chmod 600), read by the scripts. |

## 3. Branches

Roles are enforced by permissions (HF org roles, GitHub branch protection), not by branches:
every script is needed by every role, and splitting them over branches would make them drift.
Branches follow the **change**:

| Branch | Use |
|---|---|
| `main` | Stable workflow, configs and filled-in specs. Protected: changes only through a reviewed pull request. Record, train and evaluate from here. |
| `data/<version>-<topic>`, e.g. `data/v2-left-side` | Changed collection settings (ranges, light, state machine constants). Record from it (the card stores the commit), merge it before the version is published. |
| `task/<slug>` | A new (Advanced Level) task, merged after `check_task.sh` prints `TASK_READY`. |
| `fix/...`, `feat/...` | Changes to the scripts. |

Commit **and push** before recording or training: the scripts refuse a commit that is not on `origin`.

## 4. One-time setup per person

1. Accept the invitations to the HF organization `phy-ai-11` and the W&B team `phy-ai-11`.
2. Create the secrets file (never commit it):

   ```bash
   mkdir -p ~/.config/phy-ai-11 && chmod 700 ~/.config/phy-ai-11
   cat > ~/.config/phy-ai-11/secrets.env <<'EOF'
   export HF_TOKEN=<your HF token with write access>
   export WANDB_API_KEY=<your W&B API key>
   EOF
   chmod 600 ~/.config/phy-ai-11/secrets.env
   ```

3. Pick where you run the simulator (recording, evaluation) and set it up there once:

   | Machine | Record (sm) | Teleop | Evaluate | Train | Setup |
   |---|---|---|---|---|---|
   | Colab L4 VM (tested) | yes | no (no window) | yes | yes | from your own computer, see below |
   | Brev VM with an RTX-class GPU (L4, L40S, A10, A6000) | yes | yes (noVNC desktop) | yes | yes | `GIT_NAME=<name> scripts/exp/setup.sh` in the VM's SSH shell |
   | Your own Linux PC (Ubuntu 22.04+, RTX GPU with 8 GB or more) | yes | yes | yes | yes | `GIT_NAME=<name> scripts/exp/setup.sh` |
   | Windows / WSL, or a GPU under 8 GB | no | no | no | no | `make install-gen` only: publish, verify, look at data, drive the VMs |

   Isaac Sim renders with ray tracing, so A100 and H100 (no RT cores) cannot run it, and it
   does not run under WSL. `scripts/exp/setup.sh` checks this and stops with the reason.
   It is idempotent (re-run it after a failure) and ends with `SETUP_OK`; `--smoke` also
   records 2 attempts and saves camera frames to `outputs/smoke/` to look at.

   Colab VM, from your own computer (the `colab` CLI; nothing to type on the VM):

   ```bash
   colab new -s <session> --gpu L4
   colab upload -s <session> ~/.config/phy-ai-11/secrets.env /content/secrets.env
   scripts/colab/vm_run.sh -s <session> -e GIT_NAME=<name> -e REPO_BRANCH=<branch> \
       -e SECRETS_SRC=/content/secrets.env scripts/colab/setup_vm.sh
   scripts/colab/vm_run.sh -s <session> --log setup_vm      # until SETUP_VM_OK (~25 min)
   ```

   Long jobs on the VM go through `vm_run.sh` as well (a script file, run with nohup, log in
   `/content/logs/`), because `colab exec` drops the connection after 30 s without output.
   The VM bills compute units while it runs, also when idle: `colab stop -s <session>` when
   you are done for the day.

## 5. Recording

State machine (headless; Colab, Brev or a Linux PC):

```bash
scripts/exp/record.sh --task cutlery_arrangement --method sm --num 200 \
    --note "v2: cover the evaluation area"
```

`--num_envs` defaults to `auto`: the number of parallel environments this machine can hold
(GPU memory and free memory, at most 4; printed at the start). The state machine runs without
the real-time limit, camera frames stay in memory and the videos are encoded in parallel, so
nothing else needs tuning. On a Colab L4, 4 environments record about 4 episodes in 3 to 4
minutes. With little free memory the frames go to disk and recording is slower, not wrong.

Before a long recording with new settings, record a few episodes locally and check them, so a
wrong range costs minutes and not a day of recording, training and evaluation (v1 lost that):

```bash
scripts/exp/record.sh --task cutlery_arrangement --method sm --num 8 --no-upload --note "pilot"
scripts/exp/inspect.sh --task cutlery_arrangement --dataset datasets/<repo id>
```

Eight episodes cannot fill the cells; they show whether the start positions and the light land
inside the spec areas at all. Check that, and in the log (`[Data Usage] x/y success`) that most
attempts succeeded. Then record the full set.

### Inspecting the coverage of a dataset

`inspect.sh` shows what a dataset covers, without training or evaluating: per axis, how many
episodes started in each cell of the spec area (object positions, light intensity and color
temperature, name or color references), the empty cells, and figures. It downloads only the
tables (a few tens of MB, no videos) and runs on any computer with the general environment.

```bash
scripts/exp/inspect.sh --task cutlery_arrangement --data v1                     # a released version
scripts/exp/inspect.sh --task cutlery_arrangement --repo phy-ai-11/<contribution>  # someone's recording
scripts/exp/inspect.sh --task cutlery_arrangement --dataset datasets/<repo id>   # a local recording
```

Figures: `stores/inspect-<name>/figures/`, one per object and one for the light. Each cell is
colored by its number of episodes (pink: below the spec's minimum, green: at or above it).

Use it after every recording, on the contributions before a version is published, and on a version
before training on it. A gap seen here costs nothing to fix; found after training and evaluation it
costs a day (v1: 0 of 9 cells per object and 2 of 12 light cells, visible right after recording).
The spec areas are the ranges the team wants covered (`SPEC_DIR`, chosen from the evaluation file
plus a margin); the minimum per cell only says that data exists there, not that it is enough.

Keyboard teleoperation (needs the Isaac Sim window, so a desktop machine or the Brev noVNC desktop):

```bash
scripts/exp/record.sh --task cutlery_arrangement --method teleop --num 20 --note "hard poses near the edge"
```

Changing the collection (randomization ranges, light ranges, state machine constants) means:
edit, **commit**, then record. The dataset card shows the diff of the task's collection files
against the course repository, so nobody has to remember what was changed. It also shows the
coverage figures of the recording (`coverage/*.png`, from `inspect.sh`) and, for the state machine, how
many attempts were made and saved: failed attempts are not in the dataset, but every attempt is listed
in `meta/attempt_log.jsonl`. Every failed attempt is also filmed (front | wrist) into
`datasets/<repo id>.exp/failed_videos/episode_<n>_failed.mp4` on the machine that recorded, outside the
dataset and never uploaded; `<n>` matches the `[Data Usage]` lines of the log. Add `--no-failed-videos`
to `record.sh` to skip the filming.

During teleoperation the terminal warns when the task's success check is false at the moment
**N** is pressed; such episodes are dropped at publish time.

## 6. Publishing a version (maintainer)

```bash
scripts/exp/publish.sh --task cutlery_arrangement --version v2 --base v1 \
    --add phy-ai-11/cutlery-arrangement-contrib-alice-sm-20261205-0310 \
          phy-ai-11/cutlery-arrangement-contrib-bob-teleop-20261205-1122
```

This downloads the sources, checks that their features match, drops episodes that failed the
success check, merges, writes the card and `meta/provenance.jsonl`, and renders previews to
`outputs/publish/<task>/<version>/preview/`. Nothing is uploaded yet. Look at the previews, run
`verify` (the command is printed), share them with the team, then:

```bash
scripts/exp/publish.sh --task cutlery_arrangement --version v2 --push
```

The first version uses `--base none`.

## 7. Training

```bash
scripts/exp/train.sh --task cutlery_arrangement --data v2 --policy act
scripts/exp/train.sh --task cutlery_arrangement --data v2 --policy diffusion --steps 100000
```

`--policy` is one of `act`, `diffusion`, `smolvla`, `groot`, `xvla`, with presets that fit a
24 GB GPU (L4, RTX 4090). Extra `lerobot-train` flags go after `--`.

**Retrain or fine-tune after a new version?** The result reported for a version is trained
**from scratch** on that version, so the before/after comparison measures the data and not the
extra training steps. `--finetune-from <job>` (start from an earlier run, full new dataset, fewer
steps) is allowed as a quick probe and is tagged `finetune` in W&B. LeRobot recomputes the
normalization statistics from the new dataset in both cases.

Run name: `<task>_<policy>_<vN>_s<seed>[_ft-<vM>]_<UTC time>`. The checkpoint is pushed to
`phy-ai-11/<run name>` together with `exp_manifest.json` (dataset sha, git commit, command).

**Interrupted run** (spot VM preempted, Colab disconnected): `scripts/exp/train.sh --resume <run name>`
continues from the last checkpoint on the same machine, in the same W&B run and Hub repo. LeRobot saves
a checkpoint every 20000 steps; on a machine that can be interrupted, start with `-- --save_freq=10000`.

## 8. Evaluation

```bash
scripts/exp/eval.sh --task cutlery_arrangement --run <run name>
```

Runs the rollout with the course eval file, then `store.py compare` against the store of the
exact dataset version the run was trained on, using the filled-in specs in `SPEC_DIR`
(`my_specs/<task>/`, committed to git). Results go to `outputs/eval/<run>/...` and into the W&B
run's summary: `eval/<label>/success_rate` and, per spec, the success rate inside and outside
the dataset's coverage. The coverage figures are attached as images.

Every episode also gets metrics in `rollout.jsonl` (read from the simulator, never shown to the
policy): the stage reached (0 nothing lifted, 1 an object lifted, 2 one placed, 3 one placed and the
other lifted, 4 both placed), each object's final distance from its target square, a failure reason
(wrong_side, never_grasped, dropped, imprecise, timeout; thresholds in
`packages/simulator/src/simulator/utils/eval_metrics.py`) and the time to success.
`outputs/eval/<run>/<label>/report.txt` sums them up in three columns (inside coverage, beyond
coverage, stress test), with `figures/stage_funnel.png` and `figures/end_positions.png`. Every episode
is filmed (`videos/`, about 2 MB each); W&B gets one video per failure reason and 1–2 successes.

```bash
# The best 1-2 candidates of a round: add the stress test (30 fixed starts beyond the recording range)
scripts/exp/eval.sh --task cutlery_arrangement --run <run name> --stress
# Trying the evaluation code: results stay local, uncommitted code allowed
scripts/exp/eval.sh --task cutlery_arrangement --run <run name> --rounds 4 --no-wandb
```

The stress-test starts are in `exp/stress/cutlery_arrangement.jsonl` (`scripts/exp/make_stress_starts.py`).
**Never record data in the stress-test range**: it would no longer measure how the model generalizes.

### Generalization test (compare policies)

A fixed list of 80 starts, each moving **one** condition beyond the v2 recording range: an object 0.5–4 cm
(G1) or 4–8 cm (G2) beyond it (knife −x, fork +x, fork −y), lighting outside it (G3), or knife and fork
swapped (G4). Every policy in the report is run on the same list:

```bash
# A new run: official eval + generalization test
scripts/exp/eval.sh --task cutlery_arrangement --run <run name> --gen --num_envs 4
# A run whose official eval is done: only the test (needs that eval folder on this machine)
scripts/exp/eval.sh --task cutlery_arrangement --run <run name> --gen --reuse outputs/eval/<run>/<label>_<time> --num_envs 4
```

The starts are `exp/generalization/cutlery_arrangement.jsonl` (`scripts/exp/make_generalization_starts.py`,
groups in `CUTLERY_GENERALIZATION`); line *k* is episode *k*, and its `beyond` field names the group.
Results: `outputs/eval/<run>/<label>_<time>/gen/` (`rollout.jsonl`, `report.txt` with one line per group,
`videos/`) and the W&B section `eval_gen/<label>/`. **Never record data in these ranges.**

### Reading evaluation results

| Symptom | Likely cause | Next step |
|---|---|---|
| Poor beyond coverage, good inside | Data coverage | Record the missing cells (never in the stress-test range) |
| Poor inside coverage too, loss still falling | Undertrained | Train longer |
| Poor inside coverage, mostly `never_grasped` | Too few grasp demonstrations, or imprecise positions | More grasp data; check the images |
| Poor inside coverage, mostly `dropped` | Gripper actions not learned | Tune chunk size or temporal ensembling |
| First object placed, second fails (stage 2-3) | Errors accumulate over the long task | Teleoperated recovery demonstrations |
| Mostly `imprecise`, 2–3 cm off | Not precise enough | More data near the targets, or train longer |
| Poor inside coverage, hesitating or jittery motion | The model averages different ways of doing the task | Consider another policy (e.g. Diffusion Policy) |
| Poor stress test, good official | Weak generalization beyond the data | Image augmentation or another policy, not more data |

## 9. W&B

- Entity `phy-ai-11`, one project per task (`WANDB_PROJECT` in the task registry).
- Group or filter the runs table by the tags `data:vN`, `policy:<p>`, `scratch`/`finetune`,
  `who:<name>`, and add the column `eval/.../success_rate`.
- The run config contains `dataset.revision` and an `exp` block (dataset sha, git commit, command).
- Checkpoints are stored on the HF Hub, not as W&B artifacts.

### Evaluation results on W&B (for people and agents)

Each evaluation is logged into its training run, one section per kind: `eval/<label>/` (official),
`eval_stress/<label>/`, `eval_gen/<label>/` (generalization test), and `eval_hN/`, `eval_stress_hN/`, `eval_gen_hN/`
for another action horizon. Each section has a `metrics` table (per group: successes, 95% interval, stage,
failure reasons), an `episodes` table (one row per episode) and videos.

- **Browse:** the saved view "Evaluation" of a run shows all of them. Rebuild it after a new evaluation:
  `uv run --no-project --with wandb-workspaces python scripts/exp/wandb_view.py --run-id <run id> --view-url <view url>`
  (or `--name "<new view>"` for another run). Never edit a view by loading and saving it: that resets the table layouts.
- **Fetch the numbers:** the summary has `<section>/<label>/success_rate` and `/runs`; the raw per-episode logs
  are run files, e.g. `<label>_<time>/gen/rollout.jsonl` and `<label>_<time>/gen/report.json`:

```python
import json, wandb
run = wandb.Api().run("phy-ai-11/cutlery-arrangement/<run id>")
print(run.summary["eval_gen/last_seed42_n50/success_rate"])
f = next(f for f in run.files() if f.name.endswith("gen/rollout.jsonl"))
f.download(root="wandb_files", replace=True)
episodes = [r for r in map(json.loads, open(f"wandb_files/{f.name}")) if r.get("type") == "episode"]
```

Each episode row has `status`, `factors` (start positions, lighting), `instruction` and `metrics` (stage,
failure reason, final distance per object). For the generalization test, the group of episode *k* is the
`beyond` field of line *k* of the start list.

## 10. Adding a task (Advanced Level)

1. Write the task as in [Adding a New Task](adding_new_task.md): own USD assets (the Entry Level
   USD files must not be reused), its own eval file, its specs in `specs/<task>/`.
2. Copy `exp/tasks/_template.env` to `exp/tasks/<task>.env` and fill it in.
3. `scripts/exp/check_task.sh --task <task>` must print `TASK_READY`.
4. Without a state machine, record with `--method teleop`. Everything else works unchanged:
   the success record uses the task's own `success` term.

## 11. Before the report

- Make the datasets and the best checkpoint **public** on the Hub (the report needs public links);
  the repos are private while the project runs (`HF_PRIVATE=1` in `exp/config.env`).
- Episode counts per collection method: the "Episodes per collection method" table in the card of
  the final version.
- Commit hashes of datasets and checkpoints: dataset cards and `exp_manifest.json`.

## 12. Editing the report

The report is LaTeX in `report/` on the branch `main`. Each part has its own files, so people
rarely edit the same lines:

| Part | Files | Who |
|---|---|---|
| Entry Level, ACT, overall structure | `report/main.tex` | one maintainer |
| Diffusion Policy | `report/diffusion/*.tex` (see its `README.md`) | Diffusion owner |
| Advanced Level task | `report/advanced/*.tex` (see its `README.md`) | Advanced owner |
| Figures | `report/figures/` (Advanced: `adv_` prefix), plots made by `report/scripts/make_figures.py` | whoever adds them |

1. Branch from `main`: `git switch main && git pull && git switch -c report/<part>`.
2. Edit only your files. Text in `\todo{...}` shows in red; replace it or delete it.
   If you need a change in `main.tex`, ask the maintainer or say so in the pull request.
3. Push and open a pull request into `main`. GitHub Actions ("Report PDF") compiles the report
   for every push that touches `report/`; download the PDF from the run's page under Artifacts
   (`report-pdf`). The run also prints the page count and the number of TODOs left.
   The latest PDF of `main` is always on the release **report-latest** (repository page → Releases)
   as `11_cp_report.pdf`.
4. To build locally (optional): `latexmk -pdf main.tex` in `report/` (TeX Live or MiKTeX).
   `main.pdf` and the build files are not committed.

Limits: English, at most **15 pages** including references and appendices; submitted as
`<group-id>_cp_report.pdf` on E3. Numbers in the report must come from `outputs/eval/.../report.md`
or the W&B project, not be copied by hand from chat.
