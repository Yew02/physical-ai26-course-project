# State machine changes for dataset v2 (cutlery arrangement)

中文版：[README.zh-TW.md](README.zh-TW.md)

Notes for the technical report (section 2, Data Collection: "self-implemented changes"). Everything
below was measured in simulation on a Colab L4 on 2026-12-08, branch `data/v2-eval-range`.

## 1. Why the state machine had to change

Dataset v1 was recorded with the course's default object ranges, which do not overlap the evaluation's
ranges: no evaluation start fell inside v1's coverage, and the v1 ACT policy scored 0/50.
For v2 the recording ranges were moved onto the evaluation's ranges (`eval/cutlery_arrangement_eval.py`)
plus a margin:

| | v1 recording | v2 recording | Evaluation |
|---|---|---|---|
| Knife x / y (m) | 6.75–6.85 / 3.00–3.10 | 6.88–7.00 / 3.10–3.20 | 6.90–7.00 / 3.10–3.20 |
| Fork x / y (m) | 7.12–7.15 / 3.02–3.05 | 7.00–7.12 / 2.98–3.10 | 7.00–7.10 / 3.00–3.10 |
| Light intensity / temperature | course default | 2000–9000 / 2800–6800 K | 2500–8000 / 3000–6500 K |

Two consequences of the evaluation's geometry:

- **The knife is near the arm's reach.** The robot base is at (7.00, 2.40). The evaluation's far knife
  corner (6.90, 3.20) is 0.806 m away, and a Franka hand pointing down reaches about 0.81 m (computed from
  the Panda kinematics and joint limits). The v2 knife range is therefore not widened on its far side.
- **Knife and fork lie next to each other.** The evaluation's ranges meet at x = 7.00, so the two pieces
  can start side by side, 1–2 cm apart.

With the unchanged (v1) state machine, an 8-attempt pilot at the v2 positions kept only 2 episodes.

## 2. Method

`scripts/datagen/generate.py` normally logs only saved episodes, so failures were invisible. Two
opt-in options were added; neither changes what is recorded:

- `--attempt_log FILE`: one JSON line per attempt (saved or not) with the start and final position of
  every object, including the plate, and the highest lift of each piece.
- `--attempt_video_dir DIR`: an MP4 of each attempt (front | wrist camera), named `..._succeeded` or
  `..._failed`.

Every version below ran the same 16 starts (seed 7, 4 parallel environments). Success is counted with the
**task's own rule**: each piece inside its 10 × 10 cm square, 12 cm left or right of the plate centre.
The raw logs are in [`attempt_logs/`](attempt_logs/).

## 3. Failures found and fixes

### 3.1 The arm stalls or flails (inverse kinematics)

The state machine moves the hand with differential inverse kinematics (damped least squares).

- **Stall:** with the knife far away the arm is almost stretched (near a singular pose). With little
  damping (λ = 0.01) the joint steps blow up and the arm gets stuck holding the knife
  ([figure 1](figures/1_stall_far_knife.jpg)).
- **Flail:** the Franka has one joint more than the hand's pose needs. Over the long trajectory this
  redundant joint drifted into folded poses, and on the way to the fork the arm flailed
  ([figure 2](figures/2_flail_to_fork.jpg)).

v1's objects were 7–13 cm closer to the robot, so neither showed up there.

**Fix:**
- damping that rises only near a singular pose: λ goes from 0.01 up to 0.1 as the Jacobian's smallest
  singular value drops below 0.04.
- a null-space term that pulls the posture toward the rest pose without moving the hand (gain 0.01, exact
  pseudo-inverse projection).

### 3.2 The knife was placed on the fork

The state machine picked the knife first. The knife's target (right of the plate) lies on the fork's
handle when the fork starts near it, so the knife landed on the fork and was then carried away with it.

**Fix:** pick the **fork first**. Its target (left of the plate) never touches the knife, and the knife's
target is free by the time the knife is placed.

Top view at the moment the fork is placed (y grows away from the robot; extents from the USD bounding
boxes):

```
   y
 3.20 ┤         ┌─────┐
      │         │knife│  ← still at its start, waiting to be picked second
 2.97 ┤         └─────┘  ← the knife's end nearest the robot
      │            ↕ about 2 cm gap
 2.95 ┤   ┌────┐
      │   │fork│   (plate)   ← fork just placed left of the plate
 2.75 ┤   └────┘
      └──────────────────── x
         6.83 … 6.93   (knife x: 6.88 … 7.00)
```

The placed fork and the waiting knife overlap in x, so only their y extents keep them apart: the fork
reaches y 2.95, the knife's near end is at y ≥ 2.97 (its root is at y ≥ 3.10 and the blade extends
12.6 cm toward the robot). Then the knife goes to the right of the plate, where nothing lies any more.

### 3.3 Placing with the hand instead of the piece

Where the fingers hold a piece varies; at far starts the hand grips the knife nearer the robot.
**Fix:** while carrying and lowering, the hand is aimed so that the **piece** lands on the target. The
hand-to-piece offset is measured every step. The target is the centre of the task's square (12 cm from
the plate; it was 10 cm).

### 3.4 The knife was released from too high

The lowering phase lasted only 15 control steps (0.25 s), and the gripper opened at the next phase
whether or not the hand had arrived. A team member noticed in the videos that the fork was released near the
table but the knife was dropped from height ([figure 3](figures/3_knife_released_high.jpg)). It bounced
and slid 6–10 cm out of its square.

An ablation on 8 starts separated the two IK changes tried at that point:

| Variant | Successes | Knife y error |
|---|---|---|
| null-space on, per-step joint cap (0.05 rad) on | 0/8 | 5–12 cm |
| null-space on, joint cap off | 7/8 | < 1 cm |
| both off | 7/8 | < 1 cm |

The per-step joint cap, an extra safeguard first added with fix 3.1, slowed the hand so much that it had
not come down when the gripper opened. **Fix:** remove the joint cap and lower for 60 steps (1 s) before
releasing.

### 3.5 Grabbing both pieces at once

Knife and fork lie parallel to y, and the fingers close along x. When they lie side by side (x distance
under 6 cm), a finger lands on the knife and the fork is grabbed together with it, or not at all
([figure 4a](figures/4a_side_by_side_before.jpg)).

**Fix:** in that case the fork is gripped farther down its handle (toward the robot), past the knife's
near end. In the v2 range the knife never reaches that part of the handle
([figure 4b](figures/4b_side_by_side_after.jpg)). Since 3.3 aims the piece, not the hand, the fork still
lands in its square.

### 3.6 Keep only flat placements

Gripped near the handle's end, a fork can turn in the fingers and land tilted. The task's success term
checks x and y only, so it would count it. As a demonstration it is poor, so the state machine keeps an
attempt only if both pieces also lie flat (root height within 6 mm of the flat height). This does not
change the evaluation.

## 4. Results

Same 16 starts (seed 7) unless noted; "in square" uses the task's rule.

| Version | Both in square | Fork lifted | Fork in square | Knife in square | Far knife (> 0.76 m) in square |
|---|---|---|---|---|---|
| v1 state machine | 5/16 | 5/16 | 5/16 | 5/16 | 0/8 |
| + IK fixes (with joint cap) | 2/16 | 14/16 | 14/16 | 2/16 | 0/8 |
| + fork first, task's squares | 1/16 | 15/16 | 15/16 | 1/16 | 0/8 |
| + aim the piece | 1/16 | 15/16 | 15/16 | 1/16 | 0/8 |
| **final** (no joint cap, 60-step lowering) | **15/16** | 15/16 | 15/16 | **16/16** | **8/8** |

Side-by-side starts (knife x 6.97–7.00, fork x 7.00–7.03, seed 11, 16 starts):

| Version | Both in square | Both in square and flat |
|---|---|---|
| final, without 3.5 | 11/16 | 11/16 |
| final, with 3.5 | 16/16 | 15/16 |

First full recording with the final state machine (commit `b4eace3`, 72 attempts, contribution
`phy-ai-11/cutlery-arrangement-contrib-yew02-sm-20261208-2120`): **69/72 saved (96%)**. One failure grasped
nothing; in two the fork ended tilted and the flat check (3.6) rejected them. Log:
`attempt_logs/attempts_record_v2_contrib1.jsonl`.

In the final version both pieces land about 1 cm from their square centres, and the plate does not move.
One attempt in 16 still fails at random starts: knife and fork side by side, recorded before fix 3.5.
An episode now takes about 26 s (v1: 24 s), well inside the 40 s evaluation limit.

## 5. What this means for the dataset

- The state machine now succeeds over the whole evaluation range, including the far knife corner. With
  the v1 state machine that corner got no demonstrations at all, a gap that `inspect.sh` would have shown
  as empty cells.
- The demonstrations change style: fork first, then knife. A policy trained on v1 and one trained on v2
  learn different orders. Both satisfy the task, which does not fix an order.
- Saved episodes now pass the task's own success check by construction, so `publish.sh` does not drop
  any of them.

## 6. Code

| Commit | Change |
|---|---|
| `02a3d49` | `generate.py --attempt_log` |
| `04bb252` | IK (adaptive damping, null-space posture), fork first, aim the piece, task's squares, 60-step lowering; `--attempt_video_dir` |
| `cd41dae` | grip the fork clear of a knife beside it |
| `0d75bcd` | keep only flat placements |

Files: `packages/simulator/src/simulator/datagen/state_machine/cutlery_arrangement.py`,
`scripts/datagen/generate.py`. The videos are in `outputs/diag/` on the machine that ran the tests
(not in git); the figures here are frames from them.

## 7. Limitations

- Each version was measured on 16 starts, so a success rate has an uncertainty of roughly ±10 percentage
  points. The final rate will be measured on the full v2 recording.
- The constants (object extents, flat heights, clearances) are measured for these USD assets and this
  task. Other objects need new values.
- Fork first relies on a gap of about 2 cm (computed from the USD bounding boxes) between the placed fork
  (y up to 2.95) and the knife's near end (y from 2.97 in the v2 range). Widening the knife's range toward
  the robot (smaller y) closes the gap and needs a new check.
- The state machine still uses fixed phase durations. It does not react to a failed grasp; such
  attempts are simply not saved.
