# TODO: new evaluation items (under discussion)

中文版：[TODO_eval.zh-TW.md](TODO_eval.zh-TW.md)

Status: **decided, being implemented** (see Decisions).
Comment by editing this file, or on the PR or in the group chat.

## Why

Today's evaluation records only "succeeded or failed" per episode:

- Two models that both score 0 cannot be compared. For example, v1 scored 0/50: the videos show it grasping the knife, but the numbers do not.
- The cause of a failure is not visible, so it is unclear whether to record more data, train longer, or change the model.
- The report asks for failure analysis and for "success rates within and beyond the dataset's coverage" (spec section 6.3). v2's recording range covers the evaluation range, so the official evaluation has almost no episodes beyond coverage.

## Recording the dataset is not affected

- The changes touch only evaluation code: `scripts/rollout.py`, `scripts/exp/eval.sh`, `scripts/exp/exp_tool.py`.
- Recording (`generate.py`, the task configuration, the recorder) does not change.
- The starting conditions the evaluation needs (object positions, light, instruction) are already recorded.
- **The one constraint:** the stress-test range must lie outside the recording range. If someone later widens the recording range, the stress-test range has to move with it.

## The rollout contract is kept

The rollout contract (spec section 5.7, [rollout.md §4](rollout.md#4-policy-input-and-output-contract)) defines the policy's inputs, outputs and control settings. The new evaluation:

- only *reads* the simulator's true object and gripper state to compute metrics; the policy never sees it.
- adds no simulation steps and changes no reset, camera, control or evaluation file.
- writes its metrics as extra fields of `rollout.jsonl`. The course's `store.py compare` reads only the fields it needs and is unaffected.
- gets a unit test: the policy's inputs are identical with the new metrics on and off.

## Items to add

### 1. Per-episode metrics (in `rollout.jsonl`)

| Metric | Definition |
|---|---|
| Stage reached, 0–4 | 0 = nothing grasped; 1 = first object lifted; 2 = first object in its target square; 3 = second object lifted; 4 = both placed (= success). Either object may go first |
| Final distance | Distance in cm of the knife and of the fork from the centre of its target square at the end |
| Failure reason (6 kinds) | Checked in order, the first match wins: wrong side → never grasped → dropped → imprecise → timeout. A failed marker episode that ends at rest in the tray slot area is misaligned instead of timeout |
| Time to success | Seconds a successful episode took (recorded only, no figure) |

Failure reasons:

| Kind | Rule (thresholds to be checked) |
|---|---|
| Wrong side | The knife ends in the fork's square, or the fork in the knife's |
| Never grasped | Never lifted more than 2 cm (includes objects that were only pushed) |
| Dropped | Lifted, then released more than 5 cm from its target square |
| Imprecise | Released near the target but ends outside the square |
| Timeout | Still holding an object, or still moving, when time runs out |
| Misaligned | Marker task only: the marker ends at rest in the tray slot area, but the success check fails because it does not lie flat in the slot (tilted, or resting on the tray walls) |

The thresholds live in one setting. At the first evaluation on a VM, a few videos of each kind are checked by hand; a kind that is always 0 or hard to tell apart gets merged.

### 2. Evaluation sets

| Set | Starts | Episodes | L4 time | When |
|---|---|---|---|---|
| Official | `eval/cutlery_arrangement_eval.py`, seed 42 | 50 | about 95 min | every model we report |
| Stress test | a fixed list of starts in the repo | 30 | about 57 min | only the best 1–2 candidates of a round |

Stress-test starts:
- the knife to the left (−x), the fork to the right (+x) and nearer (−y), each up to 4 cm beyond the v2 recording range.
- light: intensity 1500–2000 and 9000–10000, colour temperature 2500–2800 and 6800–7200.
- every start has at least one condition beyond the recording range.
- starts the arm cannot reach (more than 0.79 m from the base), starts on the plate (the grasp point within 5 cm of the plate centre; the plate is 7.3 cm across), starts already inside a target square, and knife and fork too close together are left out.
- the knife is **not** moved farther away (+y): the evaluation's knife range already reaches the arm's limit (about 0.81 m).

Needs a new option: `rollout.py --starts <list.jsonl>`, which sets the start of each episode.

**Rule:** never record data in the stress-test range. The stress test measures how well a model generalizes within the same task to conditions it has not seen, which is what the private test checks. Data recorded there would make those conditions seen, and the stress test would no longer measure generalization, the same as training on a test set. A low stress-test score is improved through the model and training (for example image augmentation or another policy), not by recording more data.

### 3. Presentation

1. **`outputs/eval/<label>/report.txt`**: one table with three columns (inside coverage, beyond coverage, stress test) listing
   - success rate with a 95% confidence interval
   - mean stage reached
   - median final distance of knife and fork
   - count of each failure reason
2. **2 new figures**, next to the course's compare coverage figures:
   - stage funnel: how many episodes of each set reached each stage
   - end-position scatter: the final knife and fork positions, drawn with the plate and target squares
3. **W&B**:
   - the success table adds the stress test, mean stage and final distance.
   - the episode table adds stage, failure reason and final distance.
   - videos: one per failure reason plus 1–2 successes. Every episode is recorded during evaluation; only the chosen ones are uploaded.
4. **Docs**: a section "Reading evaluation results" in `team_workflow.md` with the table below.

### Reading the results

| Symptom | Likely cause | Next step |
|---|---|---|
| Poor beyond coverage, good inside | Data coverage | Record the missing cells |
| Poor inside coverage too, loss still falling | Undertrained | Train longer |
| Poor inside coverage, mostly "never grasped" | Too few grasp demonstrations, or imprecise positions | More grasp data; check the images |
| Poor inside coverage, mostly "dropped" | Gripper actions not learned | Tune chunk size or temporal ensembling |
| First object placed, second fails | Errors accumulate over the long task | Teleoperated recovery demonstrations |
| Mostly "imprecise", 2–3 cm off | Not precise enough | More data near the targets, or train longer |
| Poor inside coverage, hesitating or jittery motion | The model averages different ways of doing the task | Consider another policy (e.g. Diffusion Policy) |

## Discussed and dropped

| Item | Reason |
|---|---|
| Distance to the nearest training start | v2 is recorded densely and uniformly, so most distances would be small and say little; overlaps with the course's coverage check |
| Start map coloured by stage | The course's compare figures already show the success rate per cell |
| Success rate vs distance figure | Depends on the dropped distance metric |
| Automatic "next step" hint | Simple rules can point the wrong way; the table above replaces it |
| "Seen starts" evaluation (starts taken from the training data) | Needed only when the model fails inside coverage too. Cheap to add later with `--starts` |
| Object rotation, overlapping knife and fork | Neither the course environment nor the private test has them (spec sections 3.5 and 5.3: rotation is fixed) |

## Decisions (2026-12-13)

- [x] Stress test: 30 episodes. The knife 4 cm to the left (−x), the fork 4 cm to the right (+x) and nearer (−y); the inner sides (x = 7.00, y = 3.10) and the knife's far side (+y) are not widened. Starts more than 0.79 m from the base are left out, which removes about a quarter of the knife's −x strip (its far end, y above about 3.17).
- [x] The 5 failure reasons and their thresholds as above.
- [x] Every episode's video is recorded during evaluation; only a few are uploaded.
- [x] The stress test runs only for the best 1–2 candidates of a round.

## Implementation order (after the discussion)

- [x] Metrics module and its hook in `rollout.py`, plus `--starts`, plus the unit test that the policy's inputs are unchanged
- [x] Generator of the stress-test start list (leaving out unreachable starts, starts on the plate, knife and fork too close)
- [x] `report.txt`, the 2 figures, the W&B columns and the video choice
- [x] `eval.sh` running the official and stress sets, and the `team_workflow.md` section
- [ ] Check the failure labels at the first evaluation on a VM
