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
#   --videos N        save MP4s (front | wrist) of the first N episodes to <out>/videos (default: every
#                     episode, about 2 MB each; only a few go to W&B), 0 = none
#   --stress          also run the stress test: the fixed starts in STRESS_STARTS, beyond the recording
#                     range (only for the best 1-2 candidates of a round; see docs/TODO_eval.md)
#   --stress-starts F use the start list F instead of STRESS_STARTS (e.g. a few of its lines, to try the code)
#   --stress-only     run only the stress test (the official rollout of an earlier --reuse folder is kept)
#   --gen             run the generalization test instead: the fixed starts in GEN_STARTS (one condition beyond
#                     the recording range per start, scripts/exp/make_generalization_starts.py), into <out>/gen,
#                     W&B section eval_gen/. With --reuse <an earlier eval folder> the official run is not redone.
#   --no-wandb        write the results locally only (for trying the evaluation code; also allows
#                     uncommitted code, since nothing is published)
#   --reuse DIR       skip the rollout(s) and redo the compare / report / W&B steps of an earlier eval output folder
#   -- <args>         passed to scripts/rollout.py unchanged. --policy_action_horizon=N (not the checkpoint's own
#                     n_action_steps) labels the results _hN and logs them to the W&B sections eval_hN/, eval_stress_hN/
#
# The rollout uses EVAL_FILE unchanged (course evaluation). The compare step uses the filled-in specs in
# SPEC_DIR and the store of the exact dataset version the run was trained on. Every episode gets metrics
# (stage reached, final distance, failure reason, time to success) in rollout.jsonl; report.txt and
# figures/ summarize them in three columns: inside coverage, beyond coverage, stress test. Results go to
# outputs/eval/JOB/<label>/ and to the run's W&B summary under eval/<label>/.
set -euo pipefail
source "$(dirname "$0")/common.sh"

TASK="" RUN="" CKPT=last ROUNDS="" SEED="" NUM_ENVS=1 VIDEOS="" REUSE="" STRESS=0 STRESS_FILE="" OFFICIAL=1 WANDB=1 EXTRA=()
GEN=0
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
        --stress) STRESS=1; shift ;;
        --stress-only) STRESS=1; OFFICIAL=0; shift ;;
        --stress-starts) STRESS=1; STRESS_FILE="$2"; shift 2 ;;
        --gen) GEN=1; shift ;;
        --no-wandb) WANDB=0; shift ;;
        --) shift; EXTRA=("$@"); break ;;
        -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
        *) die "unknown option $1 (see --help)" ;;
    esac
done
load_task "${TASK}"
require_hf
[ -n "${RUN}" ] || die "--run <job name> is required"
if [ "${WANDB}" = 1 ]; then
    require_wandb
    # The results go into W&B with the commit that produced them: no uncommitted or unpushed code.
    require_clean_git
    require_pushed
else
    warn "--no-wandb: results stay in outputs/eval only"
fi
# The stress test and the generalization test share one slot (a fixed start list run after the official
# rollout); they differ in their folder (<out>/stress, <out>/gen) and W&B section (eval_stress/, eval_gen/).
SET=stress
if [ "${GEN}" = 1 ]; then
    [ "${STRESS}" = 0 ] || die "--gen runs on its own: not together with --stress"
    STRESS=1 SET=gen STRESS_FILE="${GEN_STARTS:-}"
    [ -n "${STRESS_FILE}" ] && [ -f "${STRESS_FILE}" ] \
        || die "--gen needs GEN_STARTS in exp/tasks/${TASK}.env pointing to a start list (scripts/exp/make_generalization_starts.py)"
    [ -z "${REUSE}" ] || OFFICIAL=0
fi
if [ "${STRESS}" = 1 ]; then
    STRESS_FILE="${STRESS_FILE:-${STRESS_STARTS:-}}"
    [ -n "${STRESS_FILE}" ] && [ -f "${STRESS_FILE}" ] \
        || die "--stress needs STRESS_STARTS in exp/tasks/${TASK}.env pointing to a start list (scripts/exp/make_stress_starts.py)"
fi
[ "${OFFICIAL}" = 1 ] || [ -n "${REUSE}" ] || die "--stress-only needs --reuse <an earlier eval folder> for the official results"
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
# A changed action horizon is a different deployment of the checkpoint: keep its results apart (label
# suffix _hN, W&B sections eval_hN/ and eval_stress_hN/). The checkpoint's own n_action_steps is the
# default deployment (eval/): asking for that same value would only duplicate it.
DEF_H="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("n_action_steps", ""))' "${CK}/config.json")"
for a in "${EXTRA[@]+"${EXTRA[@]}"}"; do
    if [[ "${a}" =~ ^--policy_action_horizon=([0-9]+)$ ]]; then
        [ "${BASH_REMATCH[1]}" != "${DEF_H}" ] \
            || die "--policy_action_horizon=${DEF_H} is the checkpoint's own n_action_steps: run without it (results in eval/)"
        LABEL="${LABEL}_h${BASH_REMATCH[1]}"
    fi
done
# Headless rollout: no real-time limit unless the caller sets one (the simulation is the same).
STEP_HZ=()
[[ " ${EXTRA[*]+"${EXTRA[*]}"} " == *" --step_hz"* ]] || STEP_HZ=(--step_hz 1000)

# run_rollout <dir> <episodes> [rollout.py args]: one rollout into <dir> (rollout.out, rollout.jsonl, videos/).
run_rollout() {
    local dir="$1" n="$2" log
    shift 2
    mkdir -p "${dir}"
    (
        activate_sim
        set +e
        python scripts/rollout.py --task="${EVAL_FILE}" --policy_type="lerobot-${POLICY_TYPE}" \
            --policy_checkpoint_path="${CK}" --device=cuda --enable_cameras --headless \
            --eval_rounds="${n}" --seed="${SEED}" --num_envs="${NUM_ENVS}" \
            --video_dir="${dir}/videos" --video_episodes="${VIDEOS:-${n}}" \
            "$@" "${STEP_HZ[@]+"${STEP_HZ[@]}"}" "${EXTRA[@]+"${EXTRA[@]}"}" 2>&1 | tee "${dir}/rollout.out"
    ) || true  # Isaac Sim often segfaults (139) on exit after a complete rollout; the log below is the check
    log="$(grep -ao 'per-episode log: [^ ;]*' "${dir}/rollout.out" | head -1 | awk '{print $3}')"
    [ -n "${log}" ] && [ -f "${log}" ] || die "rollout wrote no log (see ${dir}/rollout.out)"
    cp "${log}" "${dir}/rollout.jsonl"
}

if [ -n "${REUSE}" ]; then
    OUT="$(cd "${REUSE}" && pwd)"
    [ -f "${OUT}/rollout.jsonl" ] || die "${REUSE} has no rollout.jsonl"
    info "reusing the rollout(s) in ${OUT}"
else
    OUT="${EXP_ROOT}/outputs/eval/${RUN}/${LABEL}_$(utc_stamp)"
fi
if [ -z "${REUSE}" ] && [ "${OFFICIAL}" = 1 ]; then
    info "rollout ${RUN} (${POLICY_TYPE}, data ${DATA}) on ${EVAL_FILE}, seed ${SEED}, ${ROUNDS} episodes"
    run_rollout "${OUT}" "${ROUNDS}"
fi
if [ "${STRESS}" = 1 ] && { [ -z "${REUSE}" ] || [ "${OFFICIAL}" = 0 ]; }; then
    N_STRESS="$(grep -c . "${STRESS_FILE}")"
    info "${SET} test ${RUN}: ${N_STRESS} fixed starts from ${STRESS_FILE}"
    run_rollout "${OUT}/${SET}" "${N_STRESS}" --starts="${STRESS_FILE}"
fi
STRESS_LOG=""
[ -f "${OUT}/${SET}/rollout.jsonl" ] && STRESS_LOG="${OUT}/${SET}/rollout.jsonl"
# The generalization test keeps its own report (<out>/gen/report.*), so the official folder's report with the
# stress test is not replaced.
REPORT_DIR="${OUT}"
[ "${SET}" = gen ] && REPORT_DIR="${OUT}/gen"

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

# Report: inside / beyond coverage of the official run, and the stress (or generalization) test.
mkdir -p "${REPORT_DIR}"
exp_tool eval-report --rollout-log "${OUT}/rollout.jsonl" --out "${REPORT_DIR}" --title "${RUN} ${LABEL}" \
    ${COMPARE_JSON:+--compare-json "${COMPARE_JSON}"} ${STRESS_LOG:+--stress-log "${STRESS_LOG}"} \
    || warn "eval-report failed (see above); the rollout logs are kept"

if [ "${WANDB}" = 0 ]; then
    info "results in ${OUT} (not logged to W&B: --no-wandb)"
    exit 0
fi
# Without a new official rollout (--stress-only, --gen --reuse) only the test's section is logged.
SKIP_OFFICIAL=()
[ "${OFFICIAL}" = 1 ] || SKIP_OFFICIAL=(--skip-official)
exp_tool wandb-eval --manifest "${MANIFEST}" --rollout-log "${OUT}/rollout.jsonl" --git-commit "$(git_commit)" \
    --entity "${WANDB_ENTITY}" --project "${WANDB_PROJECT}" --label "${LABEL}" --stress-section "eval_${SET}" \
    ${COMPARE_JSON:+--compare-json "${COMPARE_JSON}"} ${FIG_DIR:+--figures-dir "${FIG_DIR}"} \
    --videos-dir "${OUT}/videos" --report-json "${REPORT_DIR}/report.json" --report-figures-dir "${REPORT_DIR}/figures" \
    ${STRESS_LOG:+--stress-log "${STRESS_LOG}" --stress-videos-dir "${OUT}/${SET}/videos"} \
    "${SKIP_OFFICIAL[@]+"${SKIP_OFFICIAL[@]}"}" | tee "${REPORT_DIR}/summary.json"
info "results in ${OUT}"
