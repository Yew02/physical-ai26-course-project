#!/usr/bin/env bash
# Local helper: run a shell script on a Colab VM in the background, and read its log.
#
#   scripts/colab/vm_run.sh -s <session> [-e KEY=VALUE ...] <script.sh>   # upload + start (nohup)
#   scripts/colab/vm_run.sh -s <session> --log <name> [lines]            # tail /content/logs/<name>.log
#   scripts/colab/vm_run.sh -s <session> --sh '<command>'                # run a short command, print output
#
# The script is uploaded to /content/jobs/<name>.sh and its output goes to
# /content/logs/<name>.log, where <name> is the script's basename without .sh.
#
# Why background jobs: `colab exec` drops the connection after 30 s without
# output, and blocks if stdin is open, so long jobs (install, recording,
# training, rollout) are started with nohup and polled with --log.
#
# Example (fresh VM):
#   colab new -s cutlery --gpu L4
#   scripts/colab/vm_run.sh -s cutlery -e GIT_NAME=<your name> scripts/colab/setup_vm.sh
#   scripts/colab/vm_run.sh -s cutlery --log setup_vm
#   colab stop -s cutlery
set -euo pipefail

SESSION=""
ENVS=()
MODE=run
while [ $# -gt 0 ]; do
    case "$1" in
        -s) SESSION="$2"; shift 2 ;;
        -e) ENVS+=("$2"); shift 2 ;;
        --log) MODE=log; shift ;;
        --sh) MODE="sh"; shift ;;
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        *) break ;;
    esac
done
[ -n "${SESSION}" ] || { echo "missing -s <session>" >&2; exit 2; }
[ $# -ge 1 ] || { echo "missing argument" >&2; exit 2; }

TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

# Run a bash snippet on the VM through the Python kernel and print its output.
remote_sh() {
    printf 'import subprocess, sys\nr = subprocess.run(["bash", "-c", %s], capture_output=True, text=True)\nprint(r.stdout, end="")\nprint(r.stderr, end="", file=sys.stderr)\n' \
        "$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$1")" > "${TMP}/cmd.py"
    # The Colab connection drops now and then ("Connection was lost", timeouts): retry up to 3 times.
    # A wedged kernel never answers: each try gives up after 150 s (fix: colab restart-kernel -s <session>).
    local try out rc
    for try in 1 2 3; do
        rc=0; out="$(timeout 150 colab exec -s "${SESSION}" --timeout 120 -f "${TMP}/cmd.py" </dev/null 2>&1)" || rc=$?
        if [ "${rc}" = 0 ] && ! grep -q "colab_cli/" <<<"${out}"; then
            grep -v -iE "keyring|new version|colab update|silence this check|Run 'uv tool" <<<"${out}" || true
            return 0
        fi
        echo "[vm_run] colab exec failed (try ${try}/3, exit ${rc}); retrying" >&2
        sleep 10
    done
    grep -E "Error|error" <<<"${out}" | tail -3 >&2
    return 1
}

case "${MODE}" in
    run)
        SCRIPT="$1"
        NAME="$(basename "${SCRIPT}" .sh)"
        remote_sh "mkdir -p /content/jobs /content/logs" >/dev/null
        for try in 1 2 3; do
            timeout 150 colab upload -s "${SESSION}" "${SCRIPT}" "/content/jobs/${NAME}.sh" </dev/null >/dev/null 2>&1 && break
            [ "${try}" = 3 ] && { echo "upload failed 3 times (kernel wedged? try: colab restart-kernel -s ${SESSION})" >&2; exit 1; }
            sleep 10
        done
        EXPORTS=""
        for kv in "${ENVS[@]+"${ENVS[@]}"}"; do EXPORTS+="export $(printf '%q' "${kv}"); "; done
        # Idempotent start: a retried call must not start the job twice. A PID file, not pgrep -f:
        # the command line of this very snippet contains the job's path and would match itself.
        PIDF="/content/jobs/${NAME}.pid"
        remote_sh "if [ -f ${PIDF} ] && kill -0 \$(cat ${PIDF}) 2>/dev/null; then echo already running ${NAME} pid=\$(cat ${PIDF}); else export MPLBACKEND=Agg; ${EXPORTS} nohup bash /content/jobs/${NAME}.sh </dev/null > /content/logs/${NAME}.log 2>&1 & echo \$! > ${PIDF}; echo started ${NAME} pid=\$!, log /content/logs/${NAME}.log; fi"
        ;;
    log)
        remote_sh "tail -n ${2:-40} /content/logs/$1.log"
        ;;
    sh)
        remote_sh "$1"
        ;;
esac
