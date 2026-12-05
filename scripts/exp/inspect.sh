#!/usr/bin/env bash
# Show the coverage of a dataset (object start positions, lighting, color references) against the
# task's specs, without training or evaluating anything. Read-only; runs on any computer with the
# general environment (no GPU, no simulator): only the tables are downloaded, not the videos.
#
#   scripts/exp/inspect.sh --task cutlery_arrangement --data v1                 # a released version
#   scripts/exp/inspect.sh --task cutlery_arrangement --repo phy-ai-11/<contribution repo>
#   scripts/exp/inspect.sh --task cutlery_arrangement --dataset datasets/<repo id>   # a local recording
#
# Options:
#   --data vN         a released version of the task's dataset (a tag)
#   --repo ID         any dataset repo on the Hub, e.g. a contribution; --revision R (default: main)
#   --dataset DIR     a dataset folder on this computer, e.g. a recording made with --no-upload
#
# Prints, per axis, how many episodes fall in each cell of the spec area and which cells are empty,
# and writes the figures (episodes per cell) to stores/inspect-<name>/figures/. The spec areas are
# the ranges the team wants covered (SPEC_DIR of the task); see docs/team_workflow.md, section 5.
set -euo pipefail
source "$(dirname "$0")/common.sh"

TASK="" DATA="" REPO="" REVISION=main DATASET=""
while [ $# -gt 0 ]; do
    case "$1" in
        --task) TASK="$2"; shift 2 ;;
        --data) DATA="$2"; shift 2 ;;
        --repo) REPO="$2"; shift 2 ;;
        --revision) REVISION="$2"; shift 2 ;;
        --dataset) DATASET="$2"; shift 2 ;;
        -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
        *) die "unknown option $1 (see --help)" ;;
    esac
done
load_task "${TASK}"
[ $(( ${DATA:+1}+0 + ${REPO:+1}+0 + ${DATASET:+1}+0 )) = 1 ] || die "give exactly one of --data vN, --repo ID, --dataset DIR"

if [ -n "${DATA}" ]; then
    [[ "${DATA}" =~ ^v[0-9]+$ ]] || die "--data takes a released version tag (v1, v2, ...)"
    REPO="${DATASET_REPO}" REVISION="${DATA}"
fi
if [ -n "${REPO}" ]; then
    require_hf
    DATASET="${EXP_ROOT}/datasets/${REPO}@${REVISION}"
    if [ ! -f "${DATASET}/meta/info.json" ]; then
        info "downloading the tables of ${REPO}@${REVISION} (no videos)"
        exp_tool fetch --repo "${REPO}" --revision "${REVISION}" --dest "${DATASET}" --tables-only >/dev/null
    fi
    NAME="$(basename "${REPO}")-${REVISION}"
else
    [ -f "${DATASET}/meta/info.json" ] || die "${DATASET} is not a LeRobot dataset (no meta/info.json)"
    NAME="$(basename "${DATASET}")"
fi

SPECS=("${SPEC_DIR}"/*.ttl)
[ -e "${SPECS[0]}" ] || die "no specs in ${SPEC_DIR}: fill them in first (docs/data_verification.md)"
STORE_NAME="inspect-${NAME}"
rm -rf "${EXP_ROOT}/stores/${STORE_NAME}"  # always from the dataset as it is now
uv run --quiet python scripts/store.py ingest --dataset "${DATASET}" --name "${STORE_NAME}" --task "${TASK_ID}" | head -1
MPLBACKEND=Agg uv run --quiet python scripts/store.py verify --store "stores/${STORE_NAME}" --spec "${SPECS[@]}" \
    --format text || true  # an uncovered cell is a finding here, not an error
info "figures: stores/${STORE_NAME}/figures/"
