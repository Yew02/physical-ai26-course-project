#!/usr/bin/env bash
# Record a CONTRIBUTION dataset with the state machine or keyboard teleoperation, then upload it.
# A contribution never changes a released dataset; scripts/exp/publish.sh merges contributions into
# the next version after checking them.
#
#   scripts/exp/record.sh --task cutlery_arrangement --method sm --num 200 [--num_envs 4] [--seed 1]
#   scripts/exp/record.sh --task cutlery_arrangement --method teleop --num 20      (needs the Isaac Sim window)
#
# Options:
#   --task <slug>      entry in exp/tasks/<slug>.env (required)
#   --method sm|teleop state machine (headless, e.g. on the Colab VM) or keyboard teleoperation (desktop)
#   --num N            sm: attempts (only successes are saved); teleop: episodes to save
#   --num_envs N|auto  sm only: parallel environments (default auto: from GPU memory and free memory,
#                      at most 4; teleop always 1)
#   --seed N           environment seed (default: current time; always written to the card)
#   --note "text"      free text for the dataset card (why this data was recorded)
#   --no-failed-videos sm only: do not film the failed attempts (by default every failed attempt is filmed
#                      into datasets/<repo id>.exp/failed_videos/, outside the dataset; never uploaded)
#   --no-upload        keep the dataset local (datasets/<repo id>) and upload later with --upload-only
#   --upload-only <local dataset dir>   upload a finished local contribution
#   -- <args>          passed to generate.py / teleop.py unchanged (e.g. -- --step_hz 120)
#
# Speed: the state machine runs headless without the real-time limit (--step_hz 1000; the simulation
# itself is unchanged), camera frames stay in memory and the videos are encoded in parallel
# (packages/simulator/src/simulator/utils/episode_buffers.py). Measured on a Colab L4: 4 environments,
# about 3.4 min per 4 episodes before frames were kept in memory.
#
# Refuses to run with uncommitted changes to tracked files: the dataset card records the commit
# and the diff of the task's collection settings against upstream, so the data can be reproduced.
set -euo pipefail
source "$(dirname "$0")/common.sh"

TASK="" METHOD="" NUM="" NUM_ENVS=auto SEED="" NOTE="" UPLOAD=1 UPLOAD_ONLY="" FAILED_VIDEOS=1 EXTRA=()
while [ $# -gt 0 ]; do
    case "$1" in
        --task) TASK="$2"; shift 2 ;;
        --method) METHOD="$2"; shift 2 ;;
        --num) NUM="$2"; shift 2 ;;
        --num_envs) NUM_ENVS="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --note) NOTE="$2"; shift 2 ;;
        --no-upload) UPLOAD=0; shift ;;
        --no-failed-videos) FAILED_VIDEOS=0; shift ;;
        --upload-only) UPLOAD_ONLY="$2"; shift 2 ;;
        --) shift; EXTRA=("$@"); break ;;
        -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
        *) die "unknown option $1 (see --help)" ;;
    esac
done
load_task "${TASK}"
require_hf

upload_contrib() {
    local dir="$1" repo
    repo="$(cat "${dir}/.exp_repo_id")"
    exp_tool upload --folder "${dir}" --repo "${repo}" --private "${HF_PRIVATE}" \
        --message "contribution $(basename "${repo}")"
    info "next: ask the dataset maintainer to publish it: scripts/exp/publish.sh --task ${TASK_SLUG} --version vN --base vM --add ${repo}"
}

if [ -n "${UPLOAD_ONLY}" ]; then
    [ -f "${UPLOAD_ONLY}/meta/provenance.jsonl" ] || die "${UPLOAD_ONLY} is not a finished contribution (no meta/provenance.jsonl)"
    upload_contrib "${UPLOAD_ONLY}"
    exit 0
fi

case "${METHOD}" in
    sm) [ "${HAS_STATE_MACHINE}" = 1 ] || die "task ${TASK_SLUG} has no state machine (HAS_STATE_MACHINE=0): use --method teleop"
        if [ "${NUM_ENVS}" = auto ]; then
            NUM_ENVS="$(auto_num_envs)"
            info "--num_envs auto: ${NUM_ENVS} (GPU $(gpu_vram_gb) GB, free memory $(mem_available_gb) GB)"
        fi ;;
    teleop) [ "${NUM_ENVS}" = auto ] || [ "${NUM_ENVS}" = 1 ] || die "teleop records one environment (--num_envs 1)"
        NUM_ENVS=1 ;;
    *) die "--method must be sm or teleop" ;;
esac
[[ "${NUM_ENVS}" =~ ^[1-9][0-9]*$ ]] || die "--num_envs must be a positive number or auto"
# Headless state machine: no real-time limit unless the caller sets one.
STEP_HZ=()
if [ "${METHOD}" = sm ] && [[ " ${EXTRA[*]+"${EXTRA[*]}"} " != *" --step_hz"* ]]; then STEP_HZ=(--step_hz 1000); fi
# State machine: log every attempt, saved or not (failures are not in the dataset; the card counts them).
ATTEMPT_LOG=()
[[ "${NUM}" =~ ^[1-9][0-9]*$ ]] || die "--num must be a positive number"
require_clean_git
require_pushed

WHO="$(who_am_i)"
SEED="${SEED:-$(date +%s)}"
METHOD_NAME=$([ "${METHOD}" = sm ] && echo state_machine || echo teleop)
REPO_ID="${CONTRIB_PREFIX}-${WHO}-${METHOD}-$(utc_stamp)"
DS_DIR="${EXP_ROOT}/datasets/${REPO_ID}"
SIDE_DIR="${DS_DIR}.exp"
[ -e "${DS_DIR}" ] && die "${DS_DIR} exists"
mkdir -p "${SIDE_DIR}"
if [ "${METHOD}" = sm ] && [[ " ${EXTRA[*]+"${EXTRA[*]}"} " != *" --attempt_log"* ]]; then
    ATTEMPT_LOG=(--attempt_log "${SIDE_DIR}/attempt_log.jsonl")
fi
# State machine: film every failed attempt (failures are not in the dataset; the videos show why they failed).
FAILED_VIDEO=()
if [ "${METHOD}" = sm ]; then
    if [ "${FAILED_VIDEOS}" = 1 ]; then FAILED_VIDEO=(--failed_video_dir "${SIDE_DIR}/failed_videos")
    else FAILED_VIDEO=(--no_failed_videos); fi
fi

# Collection settings against upstream (stat first, then the full diff) for the dataset card.
BASE_REF=""
if git remote get-url upstream >/dev/null 2>&1; then
    git fetch -q upstream main 2>/dev/null || true
    BASE_REF="$(git merge-base HEAD upstream/main 2>/dev/null || true)"
fi
# shellcheck disable=SC2086
if [ -n "${BASE_REF}" ]; then
    { git diff --stat "${BASE_REF}" HEAD -- ${COLLECTION_PATHS}; echo; git diff "${BASE_REF}" HEAD -- ${COLLECTION_PATHS}; } > "${SIDE_DIR}/collection_config.diff"
else
    echo "(no upstream remote: diff unavailable; add it with git remote add upstream https://github.com/HCIS-lab/physical-ai26-course-project)" > "${SIDE_DIR}/collection_config.diff"
fi

info "recording ${METHOD_NAME} into ${REPO_ID} (seed ${SEED}, commit $(git_commit | cut -c1-10))"
activate_sim
export HF_LEROBOT_HOME="${EXP_ROOT}/datasets"
set +e
if [ "${METHOD}" = sm ]; then
    python scripts/datagen/generate.py --task "${TASK_ID}" --num_demos "${NUM}" --num_envs "${NUM_ENVS}" \
        --seed "${SEED}" --device cuda --enable_cameras --headless \
        --record --use_lerobot_recorder --lerobot_dataset_repo_id "${REPO_ID}" \
        --success_log "${SIDE_DIR}/success_log.jsonl" "${STEP_HZ[@]+"${STEP_HZ[@]}"}" \
        "${ATTEMPT_LOG[@]+"${ATTEMPT_LOG[@]}"}" "${FAILED_VIDEO[@]+"${FAILED_VIDEO[@]}"}" "${EXTRA[@]+"${EXTRA[@]}"}" \
        2>&1 | tee "${SIDE_DIR}/record.log"
else
    python scripts/teleop.py --task "${TASK_ID}" --teleop_device keyboard --num_demos "${NUM}" \
        --seed "${SEED}" --device cuda --enable_cameras \
        --record --use_lerobot_recorder --lerobot_dataset_repo_id "${REPO_ID}" \
        --success_log "${SIDE_DIR}/success_log.jsonl" "${EXTRA[@]+"${EXTRA[@]}"}" 2>&1 | tee "${SIDE_DIR}/record.log"
fi
set -e
# Isaac Sim may segfault (exit 139) while closing, after the dataset is written: judge by the dataset.
[ -f "${DS_DIR}/meta/info.json" ] || die "no dataset was written (see ${SIDE_DIR}/record.log)"

exp_tool finalize-contrib --dataset "${DS_DIR}" --repo "${REPO_ID}" --method "${METHOD_NAME}" --who "${WHO}" \
    --task-id "${TASK_ID}" --git-commit "$(git_commit)" --seed "${SEED}" --note "${NOTE}" \
    --success-log "${SIDE_DIR}/success_log.jsonl" --collection-diff "${SIDE_DIR}/collection_config.diff" \
    --max-length-s "${EPISODE_LENGTH_S}" \
    ${ATTEMPT_LOG[1]:+--attempt-log "${ATTEMPT_LOG[1]}"}
echo "${REPO_ID}" > "${DS_DIR}/.exp_repo_id"

# Coverage against the team's specs, shown in the dataset card (coverage/*.png). A failure here only
# leaves the card without figures; the recording is complete.
if MPLBACKEND=Agg "$(dirname "$0")/inspect.sh" --task "${TASK_SLUG}" --dataset "${DS_DIR}" > "${SIDE_DIR}/inspect.txt" 2>&1; then
    exp_tool card-coverage --dataset "${DS_DIR}" --figures "${EXP_ROOT}/stores/inspect-$(basename "${DS_DIR}")/figures" \
        --spec-dir "${SPEC_DIR#"${EXP_ROOT}"/}" || warn "coverage figures not added to the card"
    grep -E "RESULT|VIOLATION" "${SIDE_DIR}/inspect.txt" | head -20 || true
else
    warn "inspect.sh failed (see ${SIDE_DIR}/inspect.txt); the card has no coverage figures"
fi
cp "${SIDE_DIR}/record.log" "${DS_DIR}/meta/record.log" 2>/dev/null || true
if [ -d "${SIDE_DIR}/failed_videos" ]; then
    info "failed attempts filmed: $(find "${SIDE_DIR}/failed_videos" -name '*_failed.mp4' | wc -l) video(s) in ${SIDE_DIR}/failed_videos (not uploaded)"
fi

if [ "${UPLOAD}" = 1 ]; then
    upload_contrib "${DS_DIR}"
else
    info "kept local: ${DS_DIR}; upload later with: scripts/exp/record.sh --task ${TASK_SLUG} --upload-only ${DS_DIR}"
fi
