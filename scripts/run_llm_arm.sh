#!/bin/bash
# LLM arm L, local side (B7). Modelled on the a2step branch of ../side_studies/dvsgesture_wsp/run_codex.sh.
# For each evaluation: wait for the cluster job (run_arm.py --arm L) to publish turn-NNN, copy its inputs to a local
# work dir, run ONE fresh Codex turn there, upload patch.json (or a nopatch marker). The cluster job evaluates it.
# Usage: scripts/run_llm_arm.sh <seed> <budget> [run-subdir, default runs]
set -uo pipefail
SEED=${1:?seed}; BUDGET=${2:?budget}; SUB=${3:-runs}
MODEL=gpt-6-astra                    # full id; bare "astra" misresolves (openai/codex#46410, per pilot)
EFFORT=high                          # owner decision 24 Nov 2026
REPO=$(cd "$(dirname "$0")/.." && pwd)
REMOTE=${LLM_REMOTE:-/home/chardiwall/programs/lsm-search/results/conference/$SUB/$SEED/L/work}
HOST=${LLM_HOST-nvidia-dgx}          # LLM_HOST= (empty) when the evaluating job runs on this machine (no sshd needed)
if [ -n "$HOST" ]; then RSH=(ssh "$HOST"); CP=(scp -q); R="$HOST:"; else RSH=(); CP=(cp); R=; fi
# Work dirs live outside any project tree so no AGENTS.md is inherited; the user Codex config, rules, MCP servers and
# hooks are ignored (measured 2026-11-24: 162k -> 20k input tokens, "no AGENTS.md or project instructions").
LOCAL=$(realpath -m "${LLM_LOCAL:-$HOME/.cache/lsm-conf-llm/$SUB/$SEED/L/work}")   # Codex needs a normalized path
ISOLATE=(--ignore-user-config --ignore-rules)
export PYTHONPATH=$REPO/src
mkdir -p "$LOCAL"
for ((i = 0; i < BUDGET; i++)); do
  K=$(printf %03d "$i"); D=$LOCAL/turn-$K
  [ -f "$D/uploaded" ] && continue
  until "${RSH[@]}" test -f "$REMOTE/turn-$K/request"; do sleep 30; done
  mkdir -p "$D"
  for f in PROMPT.md ledger.jsonl graph.npz; do   # one file per scp: remote brace expansion is not portable
    until "${CP[@]}" "$R$REMOTE/turn-$K/$f" "$D/"; do sleep 30; done
  done
  (cd "$D" && python3 -m lsm_conference.inspect graph.npz summary > inspect-summary.txt) || exit 1
  rm -f "$D/patch.json"
  echo "{\"seed\": $SEED, \"turn\": \"$K\", \"model\": \"$MODEL\", \"reasoning_effort\": \"$EFFORT\", \"started\": \"$(date -Iseconds)\"}" > "$D/launch.json"
  CMD=(codex exec "${ISOLATE[@]}" -m "$MODEL" -c "model_reasoning_effort=\"$EFFORT\"" -s workspace-write --skip-git-repo-check
       -C "$D" --json -o "$D/last-message.md" "Read PROMPT.md in this directory and follow it.")
  for launch in 1 2 3; do   # a launch error is infrastructure, not the model's turn: retry before charging it
    (cd "$D" && "${CMD[@]}" < /dev/null > "$D/events.jsonl" 2> "$D/stderr.txt") && break
    [ -f "$D/patch.json" ] && break
    grep -q '"thread_id"' "$D/events.jsonl" && break
    echo "codex launch failed (attempt $launch): $(tail -1 "$D/stderr.txt")"; sleep 60
  done
  # Usage limit: resume the same thread after a wait (pilot practice). Up to 12 h: limits on 25 Nov lasted ~4 h,
  # and a turn that gives up is charged as an invalid evaluation.
  for attempt in $(seq 24); do
    [ -f "$D/patch.json" ] && break   # the turn produced its patch; old error lines in events.jsonl must not re-trigger
    grep -qi -E "usage limit|rate limit" "$D/events.jsonl" "$D/stderr.txt" || break
    sleep 1800
    THREAD=$(head -1 "$D/events.jsonl" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("thread_id",""))')
    [ -n "$THREAD" ] || break
    # resume has no -s flag and otherwise falls back to a read-only sandbox (turn 026 of seed 2 could not write patch.json)
    (cd "$D" && codex exec resume "${ISOLATE[@]}" "$THREAD" -m "$MODEL" -c "model_reasoning_effort=\"$EFFORT\"" \
       -c 'sandbox_mode="workspace-write"' --skip-git-repo-check \
       --json -o "$D/last-message.md" "Continue: write patch.json as PROMPT.md says, then stop." < /dev/null >> "$D/events.jsonl" 2>> "$D/stderr.txt")
  done
  if [ -f "$D/patch.json" ]; then
    "${CP[@]}" "$D/patch.json" "$R$REMOTE/turn-$K/patch.json.tmp" && "${RSH[@]}" mv "$REMOTE/turn-$K/patch.json.tmp" "$REMOTE/turn-$K/patch.json"
  else
    "${RSH[@]}" touch "$REMOTE/turn-$K/nopatch"
  fi
  "${CP[@]}" "$D/events.jsonl" "$D/last-message.md" "$D/launch.json" "$R$REMOTE/turn-$K/" 2>/dev/null
  touch "$D/uploaded"; echo "seed $SEED turn $K done $(date -u +%FT%TZ) patch=$([ -f "$D/patch.json" ] && echo yes || echo no)"
done
