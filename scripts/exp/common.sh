# Shared helpers for scripts/exp/*.sh. Sourced, not executed.
# shellcheck shell=bash

EXP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${EXP_ROOT}" || exit 1

die()  { echo "ERROR: $*" >&2; exit 1; }
warn() { echo "WARNING: $*" >&2; }
info() { echo "[exp] $*"; }

# Team config, then the user's secrets (never in the repository).
# shellcheck disable=SC1091
source "${EXP_ROOT}/exp/config.env"
_secrets="${EXP_SECRETS_FILE:-${SECRETS_FILE/#\~/${HOME}}}"
if [ -f "${_secrets}" ]; then
    # shellcheck disable=SC1090
    source "${_secrets}"
fi
export HF_TOKEN WANDB_API_KEY HF_ORG WANDB_ENTITY HF_PRIVATE 2>/dev/null || true

# Python helper, always in the general environment (uv run works from the simulator shell too).
exp_tool() { uv run --quiet python "${EXP_ROOT}/scripts/exp/exp_tool.py" "$@"; }

_task_list() {
    local f out=""
    for f in "${EXP_ROOT}"/exp/tasks/*.env; do
        f="$(basename "${f}" .env)"
        [[ "${f}" == _* ]] || out+="${f} "
    done
    echo "${out}"
}

# load_task <slug>: source exp/tasks/<slug>.env and check that every value is filled.
load_task() {
    local slug="$1" f="${EXP_ROOT}/exp/tasks/$1.env"
    [ -n "${slug}" ] || die "missing --task <slug> (one of: $(_task_list))"
    [ -f "${f}" ] || die "no task registry entry ${f}; copy exp/tasks/_template.env (see docs/team_workflow.md)"
    # shellcheck disable=SC1090
    source "${f}"
    grep -q 'TODO' <<<"$(grep -v '^\s*#' "${f}")" && die "${f} still contains TODO values"
    [ "${TASK_SLUG}" = "${slug}" ] || die "${f}: TASK_SLUG=${TASK_SLUG} does not match the file name"
    DATASET_REPO="${HF_ORG}/${DATASET_NAME}"
    CONTRIB_PREFIX="${HF_ORG}/${CONTRIB_NAME}"
    export TASK_SLUG TASK_ID EVAL_FILE EPISODE_LENGTH_S HAS_STATE_MACHINE COLLECTION_PATHS \
        DATASET_REPO CONTRIB_PREFIX WANDB_PROJECT SPEC_DIR EVAL_SEED EVAL_ROUNDS
}

require_hf() {
    [ -n "${HF_TOKEN:-}" ] || die "HF_TOKEN is not set: put 'export HF_TOKEN=...' in ${_secrets} (chmod 600)"
}
require_wandb() {
    [ -n "${WANDB_API_KEY:-}" ] || die "WANDB_API_KEY is not set: put 'export WANDB_API_KEY=...' in ${_secrets} (chmod 600)"
}

# Every dataset and checkpoint must be traceable to a commit: refuse uncommitted changes to tracked files.
require_clean_git() {
    if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
        git status --short --untracked-files=no >&2
        die "uncommitted changes to tracked files. Commit them first, so the result can be traced to a commit."
    fi
}
git_commit() { git rev-parse HEAD; }

# ... and the commit must be on GitHub (origin), or nobody else can check it out to reproduce the result.
require_pushed() {
    git fetch -q origin 2>/dev/null || warn "cannot reach origin to check that HEAD is pushed"
    local branches
    branches="$(git branch -r --contains HEAD 2>/dev/null || true)"
    if ! grep -q 'origin/' <<<"${branches}"; then
        die "commit $(git rev-parse --short HEAD) is not on origin yet. Push it first: git push origin $(git rev-parse --abbrev-ref HEAD)"
    fi
}

# Activate the simulator environment (for recording and rollout).
activate_sim() {
    if [ -z "${VIRTUAL_ENV:-}" ] || [ "$(basename "${VIRTUAL_ENV}")" != ".venv-sim" ]; then
        # shellcheck disable=SC1091
        source "${EXP_ROOT}/scripts/sim_env.sh" >/dev/null || die "no simulator environment: run make install-sim"
    fi
}

utc_stamp() { date -u +%Y%m%d-%H%M; }

# Who is recording / training: EXP_WHO, else the git user name, else $USER (lowercase, [a-z0-9-]).
who_am_i() {
    local w="${EXP_WHO:-$(git config user.name 2>/dev/null || true)}"
    w="${w:-${USER:-unknown}}"
    echo "${w}" | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9' '-' | sed 's/^-//; s/-$//'
}
