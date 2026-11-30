#!/bin/bash
set -uo pipefail
ARM=${1:?arm}; BUDGET=${2:?budget}; RUN=${3:?run dir on the evaluation host}; TRAIN=${4:?train root on the evaluation host}
STARTS=${5:-$RUN/starts}
MODEL=gpt-6-astra
EFFORT=high
REPO=$(cd "$(dirname "$0")/.." && pwd)
HOST=${EVAL_HOST-}
SRC=${EVAL_SRC:-$REPO}
EPY=${EVAL_PY:-python3}
SRUN=${EVAL_SRUN-}
PILOT=${PILOT_JSON:-$SRC/protocol/pilot-c.json}
SEED=${RUN_SEED:-1}
NOISE_ARM=${NOISE_ARM:-M}
WAIT_S=${LIMIT_WAIT_S:-1800}; TRIES=${LIMIT_TRIES:-24}
LOCAL=$(realpath -m "${LLM_LOCAL:-$HOME/.cache/lsm-conf-llm/$(echo "$RUN" | tr / _)/$ARM}")
export CODEX_HOME=$(realpath -m "${LLM_CODEX_HOME:-$HOME/.cache/lsm-conf-llm/codex-home}")
mkdir -p "$CODEX_HOME"
ln -sfn "$HOME/.codex/auth.json" "$CODEX_HOME/auth.json"
ISOLATE=(--ignore-user-config --ignore-rules -c skills.include_instructions=false -c features.plugins=false -c features.apps=false)
CODEX=(env HOME="$CODEX_HOME" codex)
export PYTHONPATH=$REPO/src
if [ -n "$HOST" ]; then R="$HOST:"; else R=; fi
on() { if [ -n "$HOST" ]; then ssh "$HOST" "$1"; else bash -c "$1"; fi; }
py() { local pre=$1; shift; on "cd $SRC && PYTHONPATH=$SRC/src $pre $EPY scripts/run_arm_c.py $*"; }
for ((t = 0; t <= BUDGET; t++)); do
  K=$(printf %03d "$t"); D=$LOCAL/turn-$K; W=$RUN/work/$ARM/turn-$K
  on "test -f $RUN/$ARM/turn-$K/result.json" && continue
  py "" prepare --arm "$ARM" --seed "$SEED" --turn "$t" --budget "$BUDGET" --run "$RUN" --work "$W" --starts "$STARTS" || exit 1
  [ -d "$D" ] && mv "$D" "$D.lost-$(date +%s)"; mkdir -p "$D"; rsync -a "$R$W/" "$D/" || exit 1
  echo "{\"arm\": \"$ARM\", \"turn\": $t, \"model\": \"$MODEL\", \"reasoning_effort\": \"$EFFORT\", \"codex\": \"$(codex --version 2>&1 | tail -1)\", \"started\": \"$(date -Iseconds)\"}" > "$D/launch.json"
  CMD=("${CODEX[@]}" exec "${ISOLATE[@]}" -m "$MODEL" -c "model_reasoning_effort=\"$EFFORT\"" -s workspace-write --skip-git-repo-check
       -C "$D" --json -o "$D/last-message.md" "Read prompt.md in this directory and follow it.")
  for launch in 1 2 3; do
    (cd "$D" && "${CMD[@]}" < /dev/null > "$D/events.jsonl" 2> "$D/stderr.txt") && break
    [ -f "$D/program.py" ] && break
    grep -q '"thread_id"' "$D/events.jsonl" && break
    echo "codex launch failed (attempt $launch): $(tail -1 "$D/stderr.txt")"; sleep 60
  done
  for attempt in $(seq "$TRIES"); do
    grep -q '"type":"turn.completed"' "$D/events.jsonl" && break
    grep -qi -E "usage limit|rate limit" "$D/events.jsonl" "$D/stderr.txt" || break
    echo "$ARM turn $K: usage limit, waiting $WAIT_S s (attempt $attempt): $(grep -o 'try again at [^.\"]*' "$D/events.jsonl" | tail -1)"; sleep "$WAIT_S"
    THREAD=$(head -1 "$D/events.jsonl" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("thread_id",""))')
    [ -n "$THREAD" ] || break
    (cd "$D" && "${CODEX[@]}" exec resume "${ISOLATE[@]}" "$THREAD" -m "$MODEL" -c "model_reasoning_effort=\"$EFFORT\"" \
       -c 'sandbox_mode="workspace-write"' --skip-git-repo-check \
       --json -o "$D/last-message.md" "Continue: finish program.py as prompt.md says, then stop." < /dev/null >> "$D/events.jsonl" 2>> "$D/stderr.txt")
  done
  if ! grep -q '"type":"turn.completed"' "$D/events.jsonl"; then
    echo "$ARM turn $K: no completed Codex turn, stopping without evaluation $(date -u +%FT%TZ)"; exit 3
  fi
  rsync -a "$D/" "$R$W/" || exit 1
  if [ "$t" -gt 0 ] && [ "$ARM" != "$NOISE_ARM" ]; then
    until on "test -f $RUN/noise.json"; do sleep 60; done
  fi
  py "$SRUN" evaluate --arm "$ARM" --seed "$SEED" --turn "$t" --run "$RUN" --work "$W" --train-root "$TRAIN" --pilot "$PILOT" || exit 1
  if [ "$ARM" = "$NOISE_ARM" ] && [ "$t" = 0 ] && ! on "test -f $RUN/noise.json"; then
    py "$SRUN" noise --arm "$ARM" --seed "$SEED" --run "$RUN" --work "$W" --train-root "$TRAIN" --pilot "$PILOT" || exit 1
  fi
  echo "$ARM turn $K evaluated $(date -u +%FT%TZ)"
done
