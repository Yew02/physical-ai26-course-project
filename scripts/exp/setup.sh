#!/usr/bin/env bash
# One-time setup of this repository on a Linux GPU machine: a Colab VM, a Brev VM or your own PC.
# Run it from the repository root. Idempotent: re-run it after a failure, it skips what is done.
#
#   GIT_NAME=<your name> scripts/exp/setup.sh [--smoke]
#
# What it does:
#   1. Machine preparation
#        Colab:       graphics driver files the container lacks (Vulkan ICD, EGL vendor file, ld cache)
#        Brev / PC:   scripts/setup_brev_host.sh (libraries, build tools, ffmpeg, EGL vendor file,
#                     libcuda link, uv); it needs root or passwordless sudo for what is missing
#   2. git user.name (the <who> in dataset and run names; GIT_NAME sets it) and the upstream remote
#   3. the secrets file ~/.config/phy-ai-11/secrets.env (checked, never created here)
#   4. the simulator environment .venv-sim (make install-sim, ~20 GB, ~20 min) and the general .venv
#   5. a report: GPU, memory, and the --num_envs that scripts/exp/record.sh will pick
#   --smoke  record 2 state-machine attempts in 2 environments (not uploaded) and save frames to
#            outputs/smoke/ to check that the cameras render (~5 min)
#
# Ends with SETUP_OK or SETUP_FAILED: <reason>. Colab VMs are set up from the local machine with
# scripts/colab/setup_vm.sh, which clones the repository and then runs this script.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
ROOT="$(pwd)"
export PATH="${HOME}/.local/bin:${PATH}"

SMOKE=0
for arg in "$@"; do
    case "${arg}" in
        --smoke) SMOKE=1 ;;
        -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
        *) echo "unknown option ${arg}" >&2; exit 2 ;;
    esac
done

step() { echo; echo "== $* == ($(date -u +%H:%M:%S))"; }
die()  { echo; echo "SETUP_FAILED: $*"; exit 1; }

NVLIB=/usr/lib64-nvidia
if [ -d /content ] && [ -f "${NVLIB}/libGLX_nvidia.so.0" ]; then
    PLATFORM=colab
elif [[ "$(hostname)" == brev-* ]] || [ -n "${BREV_ENV_ID:-}" ]; then
    PLATFORM=brev
else
    PLATFORM=local
fi
step "Machine: ${PLATFORM}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || die "nvidia-smi fails: no usable NVIDIA GPU or driver"
# Isaac Sim does not run under WSL (no NVIDIA Vulkan driver there) and needs about 8 GB of GPU
# memory (NVIDIA's minimum); a weaker PC can still do everything except simulation: publish,
# verify, look at datasets, and drive Colab / Brev VMs.
if grep -qi microsoft /proc/version 2>/dev/null; then
    die "this is WSL: Isaac Sim cannot render here. Use a Colab or Brev VM for recording and evaluation (docs/team_workflow.md, section 4)"
fi
VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)"
if [ "${VRAM_MB:-0}" -lt 7500 ] && [ "${ALLOW_SMALL_GPU:-0}" != 1 ]; then
    die "the GPU has ${VRAM_MB} MB; Isaac Sim needs about 8 GB. Use a Colab or Brev VM (ALLOW_SMALL_GPU=1 tries anyway)"
fi

if [ "${PLATFORM}" = colab ]; then
    # The container sets NVIDIA_DRIVER_CAPABILITIES=compute,utility, but the graphics and ray-tracing
    # driver libraries are present in /usr/lib64-nvidia; only the Vulkan ICD and the glvnd EGL vendor
    # files are missing, and the directory is not in the ld cache (found 2026-12-04, driver 580.82.07).
    step "Colab: system packages"
    export DEBIAN_FRONTEND=noninteractive
    apt-get -qq update >/dev/null
    apt-get -qq install -y \
        vulkan-tools libvulkan1 libglu1-mesa libxt6 libx11-6 libxrandr2 libxinerama1 \
        libxcursor1 libxi6 cmake build-essential ffmpeg git git-lfs >/dev/null \
        || die "apt-get install failed"
    step "Colab: Vulkan ICD / EGL vendor / ld cache"
    mkdir -p /etc/vulkan/icd.d /usr/share/glvnd/egl_vendor.d
    cat > /etc/vulkan/icd.d/nvidia_icd.json <<EOF
{"file_format_version":"1.0.1","ICD":{"library_path":"${NVLIB}/libGLX_nvidia.so.0","api_version":"1.4.312"}}
EOF
    cat > /usr/share/glvnd/egl_vendor.d/10_nvidia.json <<EOF
{"file_format_version":"1.0.0","ICD":{"library_path":"${NVLIB}/libEGL_nvidia.so.0"}}
EOF
    echo "${NVLIB}" > /etc/ld.so.conf.d/000-nvidia.conf
    ldconfig
    command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
else
    step "${PLATFORM}: host libraries and tools (scripts/setup_brev_host.sh)"
    bash scripts/setup_brev_host.sh \
        || die "the host is missing items it could not fix (see above): run it as root, or install them, then re-run"
fi

step "Vulkan"
# Captured first: `vulkaninfo | grep -q` gets SIGPIPE under pipefail and looks like a failure.
# Without DISPLAY / WAYLAND_DISPLAY: with a display set (e.g. a Brev desktop session), vulkaninfo also
# queries that display's window surfaces and stops before listing the GPU when it cannot open it.
# Recording and evaluation run headless and never use the display.
vkinfo="$(env -u DISPLAY -u WAYLAND_DISPLAY vulkaninfo 2>/dev/null)"
# By vendor ID (0x10de = NVIDIA): data-centre GPUs name themselves without "NVIDIA" (e.g. "Tesla T4").
grep -qE "vendorID *= *0x10de" <<<"${vkinfo}" || die "Vulkan does not see the NVIDIA GPU (Isaac Sim cannot render)"
grep -q VK_KHR_ray_tracing_pipeline <<<"${vkinfo}" || die "the GPU has no ray tracing (Isaac Sim needs an RTX GPU)"
echo "Vulkan OK (NVIDIA device, ray tracing available)"
command -v uv >/dev/null || die "uv is missing"

step "git identity and remotes"
[ -n "${GIT_NAME:-}" ] && git config user.name "${GIT_NAME}"
WHO="$(git config user.name || true)"
[ -n "${WHO}" ] || die "git user.name is not set: re-run with GIT_NAME=<your name> (it names your datasets and runs)"
echo "user.name = ${WHO}"
git remote get-url upstream >/dev/null 2>&1 \
    || git remote add upstream https://github.com/HCIS-lab/physical-ai26-course-project
echo "branch $(git rev-parse --abbrev-ref HEAD), commit $(git log --oneline -1)"

step "Secrets"
SECRETS="${HOME}/.config/phy-ai-11/secrets.env"
if [ -f "${SECRETS}" ]; then
    chmod 600 "${SECRETS}"
    for key in HF_TOKEN WANDB_API_KEY; do
        grep -q "^export ${key}=." "${SECRETS}" && echo "${key} present" || echo "WARNING: ${key} missing in ${SECRETS}"
    done
else
    echo "WARNING: ${SECRETS} does not exist yet; recording, publishing and training need it (docs/team_workflow.md, section 4)"
fi

step "Simulator environment .venv-sim"
# Installed distributions, not imports: importing isaacsim outside the app fails.
if [ -x .venv-sim/bin/python ] && .venv-sim/bin/python -c "
import importlib.metadata as md
for n in ('isaacsim', 'isaaclab', 'leisaac', 'lerobot', 'simulator'): md.version(n)
" 2>/dev/null; then
    echo "already installed"
else
    make install-sim || die "make install-sim failed"
fi

step "General environment .venv"
if [ -x .venv/bin/python ] && .venv/bin/python -c "import lerobot, data_verification" 2>/dev/null; then
    echo "already installed"
else
    make install-gen || die "make install-gen failed"
fi

step "Hardware for recording"
# shellcheck disable=SC1091
source scripts/exp/common.sh >/dev/null
echo "GPU $(gpu_vram_gb) GB, free memory $(mem_available_gb) GB, $(nproc) CPUs"
echo "scripts/exp/record.sh --num_envs auto will use $(auto_num_envs) environment(s)"

if [ "${SMOKE}" = 1 ]; then
    step "Smoke test: 2 state-machine attempts in 2 environments"
    cd "${ROOT}" || exit 1
    # shellcheck disable=SC1091
    source scripts/sim_env.sh >/dev/null
    SMOKE_DIR="${ROOT}/outputs/smoke"
    rm -rf "${SMOKE_DIR}" && mkdir -p "${SMOKE_DIR}"
    timeout 2400 env HF_LEROBOT_HOME="${SMOKE_DIR}" python scripts/datagen/generate.py \
        --task HCIS-CutleryArrangement-SingleArm-v0 --num_demos 2 --num_envs 2 --step_hz 1000 \
        --device cuda --enable_cameras --headless \
        --record --use_lerobot_recorder --lerobot_dataset_repo_id smoke/cutlery-smoke > "${SMOKE_DIR}/generate.log" 2>&1
    echo "generate.py exit=$? (139 at shutdown is expected; log ${SMOKE_DIR}/generate.log)"
    python -c "
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset('smoke/cutlery-smoke', root='${SMOKE_DIR}/smoke/cutlery-smoke')
print('SMOKE_DATASET_OK', ds.num_episodes, 'episodes', ds.num_frames, 'frames')
" || die "the smoke dataset does not load (see ${SMOKE_DIR}/generate.log)"
    for cam in front wrist; do
        f="$(ls "${SMOKE_DIR}"/smoke/cutlery-smoke/videos/observation.images.${cam}/chunk-*/file-*.mp4 | head -1)"
        for t in 0.5 8 20; do
            ffmpeg -loglevel error -y -ss "${t}" -i "${f}" -frames:v 1 "${SMOKE_DIR}/${cam}_${t}s.png"
        done
    done
    echo "frames: $(ls "${SMOKE_DIR}"/*.png | tr '\n' ' ')"
fi

echo
echo "SETUP_OK (${PLATFORM})"
