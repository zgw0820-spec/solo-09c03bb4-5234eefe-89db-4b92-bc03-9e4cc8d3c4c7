#!/usr/bin/env bash
# Submit a directory of grayscale crops as one job and poll for the result.
#
# Usage:
#   BASE_URL=http://localhost:8000 samples/call_api.sh samples/crops
#
# The job id is derived from the directory name so the request is repeatable.
set -euo pipefail

BASE_URL="${BASE_URL:-http://localhost:8000}"
DIR="${1:?usage: call_api.sh <image-dir>}"
JOB_ID="${JOB_ID:-$(basename "$DIR")-$(date +%s)}"

shopt -s nullglob
FILES=("$DIR"/*.png "$DIR"/*.jpg "$DIR"/*.jpeg)
if [ ${#FILES[@]} -eq 0 ]; then
  echo "no .png/.jpg files in $DIR" >&2
  exit 1
fi

args=()
for f in "${FILES[@]}"; do
  args+=(-F "images=@${f}")
done

echo "POST $BASE_URL/jobs  (job_id=$JOB_ID, ${#FILES[@]} images)"
SUBMIT=$(curl -sS -X POST "$BASE_URL/jobs" \
  -F "job_id=$JOB_ID" \
  "${args[@]}")
echo "$SUBMIT"
echo

POLL_URL=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["poll_url"])' <<<"$SUBMIT")

for _ in $(seq 1 300); do
  BODY=$(curl -sS "$BASE_URL$POLL_URL")
  STATUS=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["status"])' <<<"$BODY")
  if [ "$STATUS" = "done" ]; then
    echo "GET $BASE_URL$POLL_URL"
    python3 -m json.tool <<<"$BODY"
    exit 0
  fi
  sleep 0.2
done

echo "timed out waiting for $JOB_ID" >&2
exit 1
