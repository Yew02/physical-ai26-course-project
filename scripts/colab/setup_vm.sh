#!/usr/bin/env bash
# Set up a fresh Google Colab GPU VM (L4) for this project: clone the repository, install the
# secrets file, then run the shared setup (scripts/exp/setup.sh), which also works on Brev and PCs.
# Runs ON the VM as root. Idempotent: safe to re-run after a partial failure.
#
# Launch it from your own machine with the helper (runs in the background,
# log in /content/logs/setup_vm.log):
#
#     colab new -s <session> --gpu L4
#     colab upload -s <session> ~/.config/phy-ai-11/secrets.env /content/secrets.env
#     scripts/colab/vm_run.sh -s <session> -e GIT_NAME=<your name> -e REPO_BRANCH=<branch> \
#         -e SECRETS_SRC=/content/secrets.env scripts/colab/setup_vm.sh
#     scripts/colab/vm_run.sh -s <session> --log setup_vm
#
# Options (environment variables):
#   GIT_NAME      your name (required): git user.name on the VM, the <who> in dataset and run names
#   REPO_URL      repository to clone  (default: https://github.com/Yew02/physical-ai26-course-project.git)
#   REPO_DIR      clone location       (default: /content/physical-ai26-course-project)
#   REPO_BRANCH   branch to check out  (default: main); re-running pulls its latest commit
#   SECRETS_SRC   uploaded secrets file to install as ~/.config/phy-ai-11/secrets.env (chmod 600; the
#                 upload is deleted)
#   SMOKE=1       finish with scripts/exp/setup.sh --smoke (2 recorded attempts, frames in outputs/smoke)
#
# Isaac Sim exits with a segfault (exit 139) AFTER "Exiting the app"; the dataset is already closed
# and loads fine. Judge runs by the log, not by the exit code.
set -uo pipefail

REPO_URL="${REPO_URL:-https://github.com/Yew02/physical-ai26-course-project.git}"
REPO_DIR="${REPO_DIR:-/content/physical-ai26-course-project}"
REPO_BRANCH="${REPO_BRANCH:-main}"
export DEBIAN_FRONTEND=noninteractive

step() { echo; echo "== $* == ($(date -u +%H:%M:%S))"; }
die()  { echo "SETUP_VM_FAILED: $*"; exit 1; }

[ -n "${GIT_NAME:-}" ] || die "GIT_NAME=<your name> is required (it names your datasets and runs)"

step "GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || die "no GPU"

step "git"
command -v git >/dev/null || { apt-get -qq update >/dev/null && apt-get -qq install -y git >/dev/null; } || die "no git"

step "Repository"
if [ ! -d "${REPO_DIR}/.git" ]; then
    git clone "${REPO_URL}" "${REPO_DIR}" || die "clone failed"
fi
cd "${REPO_DIR}" || die "cannot cd to ${REPO_DIR}"
git fetch -q origin || die "fetch failed"
git checkout -q "${REPO_BRANCH}" && git pull -q --ff-only origin "${REPO_BRANCH}" || die "cannot check out ${REPO_BRANCH}"
git log --oneline -1

if [ -n "${SECRETS_SRC:-}" ] && [ -f "${SECRETS_SRC}" ]; then
    mkdir -p "${HOME}/.config/phy-ai-11" && chmod 700 "${HOME}/.config/phy-ai-11"
    install -m 600 "${SECRETS_SRC}" "${HOME}/.config/phy-ai-11/secrets.env" && rm -f "${SECRETS_SRC}"
    echo "secrets installed"
fi

ARGS=()
[ "${SMOKE:-0}" = 1 ] && ARGS+=(--smoke)
GIT_NAME="${GIT_NAME}" bash scripts/exp/setup.sh "${ARGS[@]+"${ARGS[@]}"}" || die "scripts/exp/setup.sh failed"
echo
echo "SETUP_VM_OK"
