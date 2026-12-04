#!/usr/bin/env bash
# Train a policy on a RELEASED dataset version, log to the team's W&B project, push the checkpoint to the HF org.
#
#   scripts/exp/train.sh --task cutlery_arrangement --data v1 --policy act
#   scripts/exp/train.sh --task cutlery_arrangement --data v2 --policy diffusion --steps 100000 --seed 1000
#   scripts/exp/train.sh --task cutlery_arrangement --data v2 --policy act --finetune-from <job name of a v1 run>
#   scripts/exp/train.sh ... -- --policy.chunk_size=50       (extra lerobot-train flags after --)
#
# Options:
#   --data vN              released dataset version (tag); never "main"
#   --policy P             act | diffusion | smolvla | groot | xvla   (presets fit a 24 GB GPU such as the L4)
#   --steps N              training steps (default 100000, LeRobot's default)
#   --batch_size N         override the preset batch size
#   --seed N               training seed (default 1000, LeRobot's default)
#   --finetune-from JOB    start from the last checkpoint of an earlier run (local outputs/train/JOB or
#                          the Hub repo <HF_ORG>/JOB). Normalization stats come from the new dataset.
#                          Official per-version results are trained from scratch; fine-tuning is a quick probe.
#   --no-push              do not push the checkpoint to the Hub
#
# Run name: <task>_<policy>_<data>_s<seed>[_ft-<version of the base run>]_<UTC time>. W&B tags: task:, data:,
# policy:, scratch|finetune, who:. exp_manifest.json in the output folder (and on the Hub) records the
# dataset sha, git commit and the full command.
set -euo pipefail
source "$(dirname "$0")/common.sh"

TASK="" DATA="" POLICY="" STEPS=100000 BATCH="" SEED=1000 FT="" PUSH=1 EXTRA=()
while [ $# -gt 0 ]; do
    case "$1" in
        --task) TASK="$2"; shift 2 ;;
        --data) DATA="$2"; shift 2 ;;
        --policy) POLICY="$2"; shift 2 ;;
        --steps) STEPS="$2"; shift 2 ;;
        --batch_size) BATCH="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --finetune-from) FT="$2"; shift 2 ;;
        --no-push) PUSH=0; shift ;;
        --) shift; EXTRA=("$@"); break ;;
        -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
        *) die "unknown option $1 (see --help)" ;;
    esac
done
load_task "${TASK}"
require_hf
require_wandb
[[ "${DATA}" =~ ^v[0-9]+$ ]] || die "--data must be a released version tag (v1, v2, ...), not a branch"
require_clean_git
require_pushed

# Per-policy presets (docs/lerobot_training.md §4, 24 GB GPU).
PRESET=()
case "${POLICY}" in
    act)       PRESET=(--policy.type=act --policy.chunk_size=100 --policy.n_action_steps=100); DEF_BATCH=8 ;;
    diffusion) PRESET=(--policy.type=diffusion); DEF_BATCH=8 ;;
    smolvla)   PRESET=(--policy.type=smolvla); DEF_BATCH=8 ;;
    groot)     PRESET=(--policy.type=groot --policy.tune_diffusion_model=false); DEF_BATCH=8 ;;
    xvla)
        FEATURES='{"observation.state":{"type":"STATE","shape":[9]},"observation.images.front":{"type":"VISUAL","shape":[3,480,640]},"observation.images.wrist":{"type":"VISUAL","shape":[3,480,640]}}'
        PRESET=(--policy.path=lerobot/xvla-base "--policy.input_features=${FEATURES}" --policy.empty_cameras=1 --policy.action_mode=auto)
        DEF_BATCH=4 ;;
    pi0|pi05) die "${POLICY} needs its own environment (docs/lerobot_training.md); not wrapped yet" ;;
    *) die "--policy must be one of: act diffusion smolvla groot xvla" ;;
esac
BATCH="${BATCH:-${DEF_BATCH}}"

# Dataset: exact tagged revision, downloaded once per version.
DS_DIR="${EXP_ROOT}/datasets/${DATASET_REPO}@${DATA}"
if [ ! -f "${DS_DIR}/meta/info.json" ]; then
    info "downloading ${DATASET_REPO}@${DATA}"
    exp_tool fetch --repo "${DATASET_REPO}" --revision "${DATA}" --dest "${DS_DIR}" >/dev/null
fi
DATA_SHA="$(exp_tool repo-sha --repo "${DATASET_REPO}" --revision "${DATA}")"

MODE=scratch
JOB="${TASK_SLUG}_${POLICY}_${DATA}_s${SEED}"
if [ -n "${FT}" ]; then
    MODE=finetune
    FT_DIR="${EXP_ROOT}/outputs/train/${FT}/checkpoints/last/pretrained_model"
    if [ ! -f "${FT_DIR}/config.json" ]; then
        FT_DIR="${EXP_ROOT}/checkpoints/${FT}"
        [ -f "${FT_DIR}/config.json" ] || uv run --quiet hf download "${HF_ORG}/${FT}" --repo-type model --local-dir "${FT_DIR}" >/dev/null
    fi
    [ "$(exp_tool policy-type --checkpoint "${FT_DIR}")" = "${POLICY}" ] || die "--finetune-from ${FT} is not a ${POLICY} checkpoint"
    # The pretrained checkpoint replaces --policy.type; keep the remaining preset options.
    PRESET=(--policy.path="${FT_DIR}" "${PRESET[@]:1}")
    JOB="${JOB}_ft-$(echo "${FT}" | grep -o '_v[0-9]*_' | tr -d _ || echo base)"
fi
JOB="${JOB}_$(utc_stamp)"
OUT="${EXP_ROOT}/outputs/train/${JOB}"
WHO="$(who_am_i)"

HUB=(--policy.push_to_hub=false)
if [ "${PUSH}" = 1 ]; then
    PRIV=$([ "${HF_PRIVATE}" = 1 ] && echo true || echo false)
    HUB=(--policy.repo_id="${HF_ORG}/${JOB}" --policy.private="${PRIV}")
fi

CMD=(lerobot-train
    --dataset.repo_id="${DATASET_REPO}" --dataset.root="${DS_DIR}" --dataset.revision="${DATA}"
    "${PRESET[@]}" --policy.device=cuda "${HUB[@]}"
    --batch_size="${BATCH}" --steps="${STEPS}" --seed="${SEED}"
    --output_dir="${OUT}" --job_name="${JOB}"
    --wandb.enable=true --wandb.entity="${WANDB_ENTITY}" --wandb.project="${WANDB_PROJECT}"
    --wandb.disable_artifact=true
    "--wandb.notes=data ${DATASET_REPO}@${DATA} (${DATA_SHA:0:10}), git $(git_commit | cut -c1-10), ${MODE}, by ${WHO}"
    "${EXTRA[@]+"${EXTRA[@]}"}")

mkdir -p "$(dirname "${OUT}")"
info "job ${JOB}"
printf '%q ' "${CMD[@]}"; echo
uv run --quiet "${CMD[@]}"

# Manifest: everything needed to reproduce this checkpoint.
python3 - "${OUT}" <<EOF
import json, sys
json.dump({
    "job_name": "${JOB}", "task": "${TASK_SLUG}", "task_id": "${TASK_ID}", "policy": "${POLICY}",
    "dataset_repo": "${DATASET_REPO}", "dataset_version": "${DATA}", "dataset_sha": "${DATA_SHA}",
    "git_commit": "$(git_commit)", "mode": "${MODE}", "finetune_from": "${FT}", "seed": ${SEED},
    "steps": ${STEPS}, "batch_size": ${BATCH}, "who": "${WHO}",
    "policy_repo": "${HF_ORG}/${JOB}" if ${PUSH} else None,
    "command": $(python3 -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "${CMD[@]}"),
}, open(sys.argv[1] + "/exp_manifest.json", "w"), indent=2)
EOF
exp_tool wandb-annotate --output-dir "${OUT}" --entity "${WANDB_ENTITY}" --project "${WANDB_PROJECT}" \
    --tags "task:${TASK_SLUG}" "data:${DATA}" "policy:${POLICY}" "${MODE}" "who:${WHO}"
cp "${OUT}/exp_manifest.json" "${OUT}/checkpoints/last/pretrained_model/exp_manifest.json"
if [ "${PUSH}" = 1 ]; then
    uv run --quiet hf upload "${HF_ORG}/${JOB}" "${OUT}/checkpoints/last/pretrained_model/exp_manifest.json" exp_manifest.json \
        --repo-type model >/dev/null
fi
info "done. Evaluate with: scripts/exp/eval.sh --task ${TASK_SLUG} --run ${JOB}"
