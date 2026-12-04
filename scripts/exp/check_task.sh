#!/usr/bin/env bash
# Check that a task is ready for the team workflow (docs/adding_new_task.md §9, automated where possible).
#
#   scripts/exp/check_task.sh --task cutlery_arrangement            # static checks + task config in the simulator
#   scripts/exp/check_task.sh --task my_task --no-sim               # static checks only (no GPU needed)
#
# Static: registry entry complete; eval file present; specs/<task>/ has the three axis templates;
# filled-in specs in SPEC_DIR have no TODO left; the state machine is registered if HAS_STATE_MACHINE=1.
# Simulator: the task id and the eval file load, tracked_object_names / recorded_light_names /
# object_references are set, and the task has a success term.
set -euo pipefail
source "$(dirname "$0")/common.sh"

TASK="" SIM=1
while [ $# -gt 0 ]; do
    case "$1" in
        --task) TASK="$2"; shift 2 ;;
        --no-sim) SIM=0; shift ;;
        -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
        *) die "unknown option $1" ;;
    esac
done
load_task "${TASK}"

FAIL=0
ok()  { echo "  OK    $*"; }
bad() { echo "  FAIL  $*"; FAIL=1; }
note() { echo "  NOTE  $*"; }

echo "== registry exp/tasks/${TASK_SLUG}.env"
[ -f "${EVAL_FILE}" ] && ok "eval file ${EVAL_FILE}" || bad "eval file ${EVAL_FILE} missing"
for axis in object_pose image_augmentation object_property; do
    [ -f "specs/${TASK_SLUG}/${axis}.ttl" ] && ok "spec template specs/${TASK_SLUG}/${axis}.ttl" \
        || bad "specs/${TASK_SLUG}/${axis}.ttl missing (copy from a predefined task, docs/adding_new_task.md §6)"
done
if ls "${SPEC_DIR}"/*.ttl >/dev/null 2>&1; then
    for f in "${SPEC_DIR}"/*.ttl; do
        grep -q '"TODO"' <<<"$(grep -v '^\s*#' "${f}")" && bad "${f} still has TODO values" || ok "filled spec ${f}"
    done
else
    note "no filled-in specs in ${SPEC_DIR} yet: eval.sh will skip compare (the course requires at least one axis)"
fi
if [ "${HAS_STATE_MACHINE}" = 1 ]; then
    grep -q "\"${TASK_ID}\"" scripts/datagen/generate.py && ok "state machine registered in generate.py" \
        || bad "HAS_STATE_MACHINE=1 but ${TASK_ID} is not in TASK_REGISTRY of scripts/datagen/generate.py"
else
    note "no state machine: record with --method teleop"
fi

if [ "${SIM}" = 1 ]; then
    echo "== simulator (headless)"
    activate_sim
    set +e
    # Isaac Sim may segfault in app.close(): judge by the SIM_RESULT line printed before it, not by the exit code.
    SIM_OUT="$(python - "${TASK_ID}" "${EVAL_FILE}" <<'EOF' 2>&1
import sys
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app
import simulator.tasks  # noqa: F401
from simulator.tasks.external import resolve_task
from isaaclab_tasks.utils import parse_env_cfg
task_id, eval_file = sys.argv[1], sys.argv[2]
failed = False
for label, tid in (("recording", task_id), ("evaluation", resolve_task(eval_file))):
    try:
        cfg = parse_env_cfg(tid, num_envs=1)
    except Exception as e:
        print(f"  FAIL  {label} task {tid} does not load: {e}"); failed = True; continue
    print(f"  OK    {label} task {tid} loads ({type(cfg).__module__})")
    for attr in ("tracked_object_names", "recorded_light_names", "object_references"):
        val = getattr(cfg, attr, None)
        print(f"  {'OK  ' if val else 'FAIL'}  {label}: {attr} = {val}")
        failed |= not val
    has_success = getattr(getattr(cfg, "terminations", None), "success", None) is not None
    print(f"  {'OK  ' if has_success else 'FAIL'}  {label}: success termination term present")
    failed |= not has_success
print("SIM_RESULT", "fail" if failed else "ok", flush=True)
app.close()
EOF
)"
    set -e
    echo "${SIM_OUT}" | grep -E "^(  OK|  FAIL|  NOTE)" || true
    grep -q "^SIM_RESULT ok" <<<"${SIM_OUT}" || { FAIL=1; echo "${SIM_OUT}" | grep -E "Error|Traceback" | tail -5; }
    note "also watch one episode with the GUI: cameras show the workspace, objects move on every reset (docs/adding_new_task.md §5)"
fi

if [ "${FAIL}" = 0 ]; then
    echo "TASK_READY ${TASK_SLUG}"
else
    echo "TASK_NOT_READY ${TASK_SLUG}"; exit 1
fi
