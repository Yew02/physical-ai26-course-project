#!/usr/bin/env bash
# Evaluate a trained run with the task's evaluation file, compare with its dataset's coverage, log to W&B.
#
#   scripts/exp/eval.sh --task cutlery_arrangement --run <job name>
#   scripts/exp/eval.sh --task cutlery_arrangement --run <job name> --checkpoint 040000 --num_envs 4
#
# Options:
#   --run JOB         a run from scripts/exp/train.sh (local outputs/train/JOB, else downloaded from <HF_ORG>/JOB)
#   --checkpoint S    checkpoint step folder (default: last; only for local runs)
#   --rounds N        evaluation episodes (default EVAL_ROUNDS of the task)
#   --seed N          evaluation seed (default EVAL_SEED of the task; keep it fixed to compare checkpoints)
#   --num_envs N      parallel environments (default 1)
#   --videos N        save MP4s (front | wrist) of the first N episodes to <out>/videos (default 6, 0 = none)
#   --reuse DIR       skip the rollout and redo the compare / W&B steps of an earlier eval output folder
#   -- <args>         passed to scripts/rollout.py unchanged
#
# The rollout uses EVAL_FILE unchanged (course evaluation). The compare step uses the filled-in specs in
# SPEC_DIR and the store of the exact dataset version the run was trained on. Results go to
# outputs/eval/JOB/<label>/ and to the run's W&B summary under eval/<label>/.
set -euo pipefail
source "$(dirname "$0")/common.sh"

TASK="" RUN="" CKPT=last ROUNDS="" SEED="" NUM_ENVS=1 VIDEOS=6 REUSE="" EXTRA=()
while [ $# -gt 0 ]; do
    case "$1" in
        --task) TASK="$2"; shift 2 ;;
        --run) RUN="$2"; shift 2 ;;
        --checkpoint) CKPT="$2"; shift 2 ;;
        --rounds) ROUNDS="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --num_envs) NUM_ENVS="$2"; shift 2 ;;
        --videos) VIDEOS="$2"; shift 2 ;;
        --reuse) REUSE="$2"; shift 2 ;;
        --) shift; EXTRA=("$@"); break ;;
        -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
        *) die "unknown option $1 (see --help)" ;;
    esac
done
load_task "${TASK}"
require_hf
require_wandb
[ -n "${RUN}" ] || die "--run <job name> is required"
# The results go into W&B with the commit that produced them: no uncommitted or unpushed code.
require_clean_git
require_pushed
ROUNDS="${ROUNDS:-${EVAL_ROUNDS}}"
SEED="${SEED:-${EVAL_SEED}}"

CK="${EXP_ROOT}/outputs/train/${RUN}/checkpoints/${CKPT}/pretrained_model"
MANIFEST="${EXP_ROOT}/outputs/train/${RUN}/exp_manifest.json"
if [ ! -f "${CK}/config.json" ]; then
    [ "${CKPT}" = last ] || die "checkpoint ${CKPT} of ${RUN} is not available locally"
    CK="${EXP_ROOT}/checkpoints/${RUN}"
    [ -f "${CK}/config.json" ] || uv run --quiet hf download "${HF_ORG}/${RUN}" --repo-type model --local-dir "${CK}" >/dev/null
    MANIFEST="${CK}/exp_manifest.json"
fi
[ -f "${MANIFEST}" ] || die "${RUN} has no exp_manifest.json: it was not trained with scripts/exp/train.sh"
POLICY_TYPE="$(exp_tool policy-type --checkpoint "${CK}")"
DATA="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["dataset_version"])' "${MANIFEST}")"
LABEL="${CKPT}_seed${SEED}_n${ROUNDS}"
if [ -n "${REUSE}" ]; then
    OUT="$(cd "${REUSE}" && pwd)"
    [ -f "${OUT}/rollout.out" ] || die "${REUSE} has no rollout.out"
    info "reusing the rollout in ${OUT}"
else
OUT="${EXP_ROOT}/outputs/eval/${RUN}/${LABEL}_$(utc_stamp)"
mkdir -p "${OUT}"

# Headless rollout: no real-time limit unless the caller sets one (the simulation is the same).
STEP_HZ=()
[[ " ${EXTRA[*]+"${EXTRA[*]}"} " == *" --step_hz"* ]] || STEP_HZ=(--step_hz 1000)
info "rollout ${RUN} (${POLICY_TYPE}, data ${DATA}) on ${EVAL_FILE}, seed ${SEED}, ${ROUNDS} episodes"
(
    activate_sim
    set +e
    python scripts/rollout.py --task="${EVAL_FILE}" --policy_type="lerobot-${POLICY_TYPE}" \
        --policy_checkpoint_path="${CK}" --device=cuda --enable_cameras --headless \
        --eval_rounds="${ROUNDS}" --seed="${SEED}" --num_envs="${NUM_ENVS}" \
        --video_dir="${OUT}/videos" --video_episodes="${VIDEOS}" \
        "${STEP_HZ[@]+"${STEP_HZ[@]}"}" "${EXTRA[@]+"${EXTRA[@]}"}" 2>&1 | tee "${OUT}/rollout.out"
) || true  # Isaac Sim often segfaults (139) on exit after a complete rollout; the log below is the check
fi
LOG="$(grep -ao 'per-episode log: [^ ;]*' "${OUT}/rollout.out" | head -1 | awk '{print $3}')"
[ -n "${LOG}" ] && [ -f "${LOG}" ] || die "rollout wrote no log (see ${OUT}/rollout.out)"
cp "${LOG}" "${OUT}/rollout.jsonl"

# Compare with the coverage of the dataset version the run was trained on.
COMPARE_JSON=""
FIG_DIR=""
SPECS=("${SPEC_DIR}"/*.ttl)
if [ -e "${SPECS[0]}" ]; then
    STORE="stores/${TASK_SLUG}-${DATA}"
    DS_DIR="${EXP_ROOT}/datasets/${DATASET_REPO}@${DATA}"
    [ -f "${DS_DIR}/meta/info.json" ] || exp_tool fetch --repo "${DATASET_REPO}" --revision "${DATA}" --dest "${DS_DIR}" >/dev/null
    if [ ! -d "${STORE}" ]; then
        uv run --quiet python scripts/store.py ingest --dataset "${DS_DIR}" --name "${TASK_SLUG}-${DATA}" --task "${TASK_ID}"
        uv run --quiet python scripts/store.py verify --store "${STORE}" --spec "${SPECS[@]}" --format text \
            > "${OUT}/verify.txt" || true
    fi
    uv run --quiet python scripts/store.py compare --store "${STORE}" --spec "${SPECS[@]}" \
        --rollout-log "${OUT}/rollout.jsonl" --json "${OUT}/compare.json" --format text | tee "${OUT}/compare.txt" || true
    COMPARE_JSON="${OUT}/compare.json"
    if [ -d "${STORE}/figures/compare" ]; then
        mkdir -p "${OUT}/figures"
        cp "${STORE}"/figures/compare/*.png "${OUT}/figures/" 2>/dev/null || true
        FIG_DIR="${OUT}/figures"
    fi
else
    warn "no filled-in specs in ${SPEC_DIR}: skipping compare (see docs/data_verification.md)"
fi

exp_tool wandb-eval --manifest "${MANIFEST}" --rollout-log "${OUT}/rollout.jsonl" --git-commit "$(git_commit)" \
    --entity "${WANDB_ENTITY}" --project "${WANDB_PROJECT}" --label "${LABEL}" \
    ${COMPARE_JSON:+--compare-json "${COMPARE_JSON}"} ${FIG_DIR:+--figures-dir "${FIG_DIR}"} \
    --videos-dir "${OUT}/videos" | tee "${OUT}/summary.json"
info "results in ${OUT}"
