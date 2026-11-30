#!/bin/bash
set -uo pipefail
ARM=${1:?arm}; BUDGET=${2:?budget}; RUN=${3:?run dir}; TRAIN=${4:?train root}; STARTS=${5:-$RUN/starts}
MODEL=gpt-6-astra
EFFORT=high
REPO=$(cd "$(dirname "$0")/.." && pwd)
LOCAL=$(realpath -m "${LLM_LOCAL:-$HOME/.cache/lsm-conf-llm/c-pilot/$ARM}")
ISOLATE=(--ignore-user-config --ignore-rules)
PY=(python3 "$REPO/scripts/run_arm_c.py")
PILOT=(--pilot "${PILOT_JSON:-$REPO/protocol/pilot-c.json}")
export PYTHONPATH=$REPO/src
for ((t = 0; t <= BUDGET; t++)); do
  K=$(printf %03d "$t"); D=$LOCAL/turn-$K
  [ -f "$RUN/$ARM/turn-$K/result.json" ] && continue
  "${PY[@]}" prepare --arm "$ARM" --turn "$t" --budget "$BUDGET" --run "$RUN" --work "$D" --starts "$STARTS" || exit 1
  echo "{\"arm\": \"$ARM\", \"turn\": $t, \"model\": \"$MODEL\", \"reasoning_effort\": \"$EFFORT\", \"codex\": \"$(codex --version 2>&1 | tail -1)\", \"started\": \"$(date -Iseconds)\"}" > "$D/launch.json"
  CMD=(codex exec "${ISOLATE[@]}" -m "$MODEL" -c "model_reasoning_effort=\"$EFFORT\"" -s workspace-write --skip-git-repo-check
       -C "$D" --json -o "$D/last-message.md" "Read prompt.md in this directory and follow it.")
  for launch in 1 2 3; do
    (cd "$D" && "${CMD[@]}" < /dev/null > "$D/events.jsonl" 2> "$D/stderr.txt") && break
    [ -f "$D/program.py" ] && break
    grep -q '"thread_id"' "$D/events.jsonl" && break
    echo "codex launch failed (attempt $launch): $(tail -1 "$D/stderr.txt")"; sleep 60
  done
  for attempt in $(seq 24); do
    grep -q '"type":"turn.completed"' "$D/events.jsonl" && break
    grep -qi -E "usage limit|rate limit" "$D/events.jsonl" "$D/stderr.txt" || break
    sleep 1800
    THREAD=$(head -1 "$D/events.jsonl" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("thread_id",""))')
    [ -n "$THREAD" ] || break
    (cd "$D" && codex exec resume "${ISOLATE[@]}" "$THREAD" -m "$MODEL" -c "model_reasoning_effort=\"$EFFORT\"" \
       -c 'sandbox_mode="workspace-write"' --skip-git-repo-check \
       --json -o "$D/last-message.md" "Continue: finish program.py as prompt.md says, then stop." < /dev/null >> "$D/events.jsonl" 2>> "$D/stderr.txt")
  done
  "${PY[@]}" evaluate --arm "$ARM" --turn "$t" --run "$RUN" --work "$D" --train-root "$TRAIN" "${PILOT[@]}" || exit 1
  if [ "$ARM" = M ] && [ "$t" = 0 ] && [ ! -f "$RUN/noise.json" ]; then
    "${PY[@]}" noise --run "$RUN" --work "$D" --train-root "$TRAIN" "${PILOT[@]}" || exit 1
  fi
done
