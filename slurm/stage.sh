#!/bin/bash
# Source at the start of every job. Sets PY (python), DVS (dir holding DVSGesture/), PILOT (pilot caches), LOCAL.
# Why: compute nodes mount /home from spark-c3d8 over Wi-Fi (~0.4 MB/s measured 2026-11-24); the wired link
# 192.168.185.0/24 measured 1.07 GB/s. Large inputs are fetched once per node from a read-only HTTP server on
# c3d8 (conference/stage, MANIFEST of SHA-256) into node-local disk; every file is hash-checked before use.
ROOT=/home/chardiwall/programs/lsm-search
CONF=$ROOT/conference
if [ "$(hostname)" = spark-c3d8 ]; then
  LOCAL=$CONF/local; mkdir -p "$LOCAL"
  PY=/home/chardiwall/programs/lsm-design-space/.venv-enroot/bin/python
  export PYTHONPATH=${PYTHONPATH:+$PYTHONPATH:}$CONF/pylib
  DVS=$ROOT/data/tonic; PILOT=$CONF/stage
else
  LOCAL=/var/tmp/chardiwall-lsmconf; mkdir -p "$LOCAL"
  URL=http://192.168.185.20:8765
  (
    flock 9
    curl -sf --max-time 30 "$URL/MANIFEST" -o "$LOCAL/MANIFEST.new" || { echo "stage server unreachable" >&2; exit 1; }
    while read -r sum name; do
      [ -f "$LOCAL/$name.ok" ] && [ "$(cat "$LOCAL/$name.ok")" = "$sum" ] && continue
      curl -sf --max-time 600 "$URL/$name" -o "$LOCAL/$name"
      echo "$sum  $LOCAL/$name" | sha256sum -c --quiet || { echo "hash mismatch $name" >&2; exit 1; }
      case $name in
        venv-enroot.tar) rm -rf "$LOCAL/.venv-enroot"; tar -xf "$LOCAL/$name" -C "$LOCAL"; rm "$LOCAL/$name" ;;
        pylib.tar) rm -rf "$LOCAL/pylib"; tar -xf "$LOCAL/$name" -C "$LOCAL"; rm "$LOCAL/$name" ;;
        ibmGestureTrain.tar.gz) rm -rf "$LOCAL/tonic"; mkdir -p "$LOCAL/tonic/DVSGesture"
                                tar -xzf "$LOCAL/$name" -C "$LOCAL/tonic/DVSGesture"; rm "$LOCAL/$name" ;;
      esac
      echo "$sum" > "$LOCAL/$name.ok"
    done < "$LOCAL/MANIFEST.new"
  ) 9> "$LOCAL/.lock" || exit 1
  PY=$LOCAL/.venv-enroot/bin/python
  export PYTHONPATH=${PYTHONPATH:+$PYTHONPATH:}$LOCAL/pylib
  DVS=$LOCAL/tonic; PILOT=$LOCAL
fi
n=$(find "$DVS/DVSGesture/ibmGestureTrain" -name '*.npy' | wc -l)
[ "$n" = 1077 ] || { echo "expected 1077 training recordings, found $n" >&2; exit 1; }
export PY DVS PILOT LOCAL
