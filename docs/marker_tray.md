# Marker task (Advanced Level)

The robot picks up a marker that starts rotated and puts it into a narrow tray. The scene, robot and cameras are
the cutlery task's. The marker is a 12 x 2 x 2 cm cuboid that starts within 5 cm of a fixed point, rotated up to 90
degrees either way. The tray is fixed and its slot is 16 x 4 cm, so the marker has to be lined up before it fits.
An episode succeeds when the marker lies in the slot, within 15 degrees of the tray's direction.

| What | Where |
|---|---|
| Task `HCIS-MarkerTray-SingleArm-v0` | `packages/simulator/src/simulator/tasks/marker_tray/` |
| State machine | `packages/simulator/src/simulator/datagen/state_machine/marker_tray.py` |
| Evaluation file | `eval/marker_tray_eval.py` (rotation up to 90 degrees, fixed seed) |
| Orientation check | `packages/data_verification/src/data_verification/axes/object_orientation/` |
| Spec template / our spec | `specs/marker_tray/object_orientation.ttl` / `my_specs/marker_tray/object_orientation.ttl` |

## Recording

The recorder writes the marker's rotation about the world z axis (degrees) on every frame, in the column
`factor.yaw.marker`; the verifier reads each episode's first frame. `MARKER_YAW_DEG` sets the largest start
rotation, 90 by default. A narrow recording (up to 20 degrees) and a full one:

```bash
MARKER_YAW_DEG=20 python scripts/datagen/generate.py \
    --task HCIS-MarkerTray-SingleArm-v0 --num_demos 40 --seed 11 \
    --device cuda --enable_cameras --headless \
    --record --use_lerobot_recorder --lerobot_dataset_repo_id ${HF_USER}/marker-r1

MARKER_YAW_DEG=90 python scripts/datagen/generate.py \
    --task HCIS-MarkerTray-SingleArm-v0 --num_demos 40 --seed 12 \
    --device cuda --enable_cameras --headless \
    --record --use_lerobot_recorder --lerobot_dataset_repo_id ${HF_USER}/marker-r2
```

To train on both, merge them into one dataset:

```bash
uv run python -c "
from pathlib import Path
from lerobot.datasets.aggregate import aggregate_datasets
roots = [Path('datasets/${HF_USER}/marker-r1'), Path('datasets/${HF_USER}/marker-r2')]
aggregate_datasets(repo_ids=['${HF_USER}/marker-r1', '${HF_USER}/marker-r2'], aggr_repo_id='${HF_USER}/marker-r12',
                   roots=roots, aggr_root=Path('datasets/${HF_USER}/marker-r12'))
"
```

## Checking the rotations

The orientation axis splits the start rotation into bins and counts the episodes in each, like the lighting axis
does for intensity. `my_specs/marker_tray/object_orientation.ttl` uses six bins of 30 degrees from -90 to 90 and
needs at least 5 episodes per bin. The other three axes have spec templates in `specs/marker_tray/` as for the Entry
tasks. The verifier draws no coverage figure for this axis; the report table lists the bins.

One quantity, four names: the dataset column `factor.yaw.<obj>`, the rollout log factor `object_yaw`, the ontology
class `cp:ObjectYaw` and the verifier axis `object_orientation` (`cp:ObjectOrientationAxis`).

```bash
uv run python scripts/store.py ingest --dataset datasets/${HF_USER}/marker-r12
uv run python scripts/store.py verify --store stores/marker-r12 --spec my_specs/marker_tray/object_orientation.ttl
```

With a rollout log, `compare` also gives the success rate in each bin:

```bash
uv run python scripts/store.py compare --store stores/marker-r12 \
    --spec my_specs/marker_tray/object_orientation.ttl --rollout-log outputs/rollout/<timestamp>.jsonl
```

## Training and evaluation

Training with the settings used so far (for the merged dataset, use `marker-r12` in the names):

```bash
uv run lerobot-train --dataset.repo_id=${HF_USER}/marker-r1 --dataset.root=datasets/${HF_USER}/marker-r1 \
    --policy.type=act --policy.device=cuda \
    --policy.chunk_size=100 --policy.n_action_steps=100 --policy.push_to_hub=false \
    --batch_size=8 --steps=10000 --save_freq=5000 --seed=1000 \
    --output_dir=outputs/train/marker-r1 --job_name=marker-r1 --wandb.enable=false
```

```bash
python scripts/rollout.py \
    --task=eval/marker_tray_eval.py \
    --policy_type=lerobot-act \
    --policy_checkpoint_path=outputs/train/marker-r1/checkpoints/last/pretrained_model \
    --device=cuda --enable_cameras --headless \
    --eval_rounds=60 --seed=42
```

Each episode line of the rollout log also gets the per-episode metrics of `eval_metrics.py`, with the tray slot as
the target area. The marker task has one object, so the stage is 0 (never lifted), 1 (lifted) or 2 (success). A failed
episode whose marker ends at rest in the slot area gets the failure reason `misaligned`, because the marker then does
not lie flat in the slot (tilted, or resting on the tray walls). `scripts/exp/eval_report.py` is still cutlery-only and
does not count `misaligned`.
