#!/usr/bin/env bash
# Publish a new dataset version: check contributions, merge them with the base version, review, upload, tag.
# Only the dataset maintainer runs this (HF org roles enforce it: others have read access).
#
#   1. Build locally and look at the previews (nothing is uploaded):
#        scripts/exp/publish.sh --task cutlery_arrangement --version v2 --base v1 \
#            --add phy-ai-11/cutlery-arrangement-contrib-alice-sm-20261205-0310 phy-ai-11/...-bob-teleop-...
#   2. After the previews and the summary look right, upload and tag:
#        scripts/exp/publish.sh --task cutlery_arrangement --version v2 --push
#
# Options:
#   --version vN     new version tag (must not exist yet on the Hub)
#   --base vM|none   released version to start from (none for the first version)
#   --add <repo>...  contribution repos (from scripts/exp/record.sh)
#   --preview N      number of new episodes to render as preview images (default 6)
#   --push           upload the already built local release and create the tag
#
# Checks: same features in every source; episodes whose task success check failed (auto_success=false)
# are dropped; episodes longer than the evaluation limit and episodes without a success record are listed.
set -euo pipefail
source "$(dirname "$0")/common.sh"

TASK="" VERSION="" BASE="" ADD=() PREVIEW=6 PUSH=0
while [ $# -gt 0 ]; do
    case "$1" in
        --task) TASK="$2"; shift 2 ;;
        --version) VERSION="$2"; shift 2 ;;
        --base) BASE="$2"; shift 2 ;;
        --preview) PREVIEW="$2"; shift 2 ;;
        --push) PUSH=1; shift ;;
        --add) shift; while [ $# -gt 0 ] && [[ "$1" != --* ]]; do ADD+=("$1"); shift; done ;;
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        *) die "unknown option $1 (see --help)" ;;
    esac
done
load_task "${TASK}"
require_hf
[[ "${VERSION}" =~ ^v[0-9]+$ ]] || die "--version must look like v1, v2, ..."
if exp_tool tag-exists --repo "${DATASET_REPO}" --tag "${VERSION}"; then
    die "${DATASET_REPO} already has ${VERSION}: released versions are never changed; use the next number"
fi
LOCAL="${EXP_ROOT}/datasets/${DATASET_REPO}@${VERSION}"
SUMMARY="${EXP_ROOT}/outputs/publish/${TASK_SLUG}/${VERSION}/summary.json"

if [ "${PUSH}" = 1 ]; then
    [ -f "${LOCAL}/meta/provenance.jsonl" ] || die "no local build ${LOCAL}: run without --push first"
    require_clean_git
    require_pushed
    exp_tool upload --folder "${LOCAL}" --repo "${DATASET_REPO}" --tag "${VERSION}" --mirror \
        --private "${HF_PRIVATE}" --message "${VERSION}: $(jq -r '[.sources[].repo] | join(", ")' "${SUMMARY}" 2>/dev/null || echo release)"
    info "released ${DATASET_REPO}@${VERSION}. Train with: scripts/exp/train.sh --task ${TASK_SLUG} --data ${VERSION} --policy act"
    exit 0
fi

[ -n "${BASE}" ] || die "--base vM (or --base none for the first version) is required"
[ "${#ADD[@]}" -gt 0 ] || [ "${BASE}" != none ] || die "nothing to publish: add contributions with --add"
require_clean_git
require_pushed
exp_tool publish --task "${TASK_SLUG}" --task-id "${TASK_ID}" --dataset-repo "${DATASET_REPO}" \
    --version "${VERSION}" --base "${BASE}" --add "${ADD[@]+"${ADD[@]}"}" --who "$(who_am_i)" \
    --git-commit "$(git_commit)" --max-length-s "${EPISODE_LENGTH_S}" --preview "${PREVIEW}"
cat <<EOF

[exp] Built ${LOCAL} (not uploaded).
      Review before pushing:
        - previews: outputs/publish/${TASK_SLUG}/${VERSION}/preview/*.png (first and last frame, both cameras)
        - summary:  ${SUMMARY} (dropped / unknown / too long episodes per source)
        - coverage: uv run python scripts/store.py ingest --dataset ${LOCAL} --name ${TASK_SLUG}-${VERSION}
                    uv run python scripts/store.py verify --store stores/${TASK_SLUG}-${VERSION} --spec ${SPEC_DIR}/*.ttl
      Then: scripts/exp/publish.sh --task ${TASK_SLUG} --version ${VERSION} --push
EOF
