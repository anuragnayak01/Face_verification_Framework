#!/usr/bin/env bash
# Launch one DETACHED process per worker slot (survives notebook/terminal close).
#   scripts/launch_workers.sh embed_orig            # all eligible workers
#   scripts/launch_workers.sh sam                   # only workers with mem >= task_min_mem_gb.sam
#   scripts/launch_workers.sh fading 4 5 6 7        # explicit worker ids
# Tasks: embed_orig | embed_orig2 (antelopev2) | embed_sam | embed_fading | graph_inputs | sam | fading
# Logs: logs/<script-tag>.w<ID>.log (python logger)   logs/stdout_<task>_w<ID>.txt (raw stdout/stderr)
# Status: scripts/wait_queue.py ... | tail -f logs/*.log | nvidia-smi        Stop: scripts/stop_workers.sh <task>
set -euo pipefail
cd "$(dirname "$0")/.."
TASK="${1:?task: embed_orig|embed_orig2|embed_sam|embed_fading|graph_inputs|sam|fading}"; shift || true
case "$TASK" in
  embed_orig)    SCRIPT=scripts/02_extract_direct.py;       XARGS="--set orig";                     MEMKEY=direct ;;
  embed_orig2)   SCRIPT=scripts/02_extract_direct.py;       XARGS="--set orig --pack antelopev2";   MEMKEY=direct ;;
  embed_sam)     SCRIPT=scripts/02_extract_direct.py;       XARGS="--set sam";                      MEMKEY=direct ;;
  embed_fading)  SCRIPT=scripts/02_extract_direct.py;       XARGS="--set fading";                   MEMKEY=direct ;;
  graph_inputs)  SCRIPT=scripts/07_extract_graph_inputs.py; XARGS="";                               MEMKEY=graph_afn ;;
  sam)           SCRIPT=scripts/03_edit_sam.py;             XARGS="";                               MEMKEY=sam ;;
  fading)        SCRIPT=scripts/04_edit_fading.py;          XARGS="";                               MEMKEY=fading ;;
  *) echo "unknown task $TASK"; exit 1 ;;
esac
mkdir -p logs work
# Worker table (id, device) from config.yaml = single source of truth; skips workers below the task's memory need.
mapfile -t ROWS < <(python3 - "$MEMKEY" "$@" <<'PY'
import sys, yaml
cfg = yaml.safe_load(open("config.yaml"))
key, ids = sys.argv[1], [int(x) for x in sys.argv[2:]]
need = cfg["task_min_mem_gb"][key]
for w in cfg["workers"]:
    if ids and w["id"] not in ids: continue
    if w["mem_gb"] < need:
        sys.stderr.write(f"skip worker {w['id']}: {w['mem_gb']} GB < {need} GB needed for {key}\n"); continue
    print(f"{w['id']} {w['device']}")
PY
)
[ "${#ROWS[@]}" -gt 0 ] || { echo "no eligible workers"; exit 1; }
python3 "$SCRIPT" $XARGS --build-jobs
for row in "${ROWS[@]}"; do
  ID="${row%% *}"; DEV="${row#* }"
  # env.py sets the /dev/shm caches itself; exporting here covers child processes too.
  CUDA_VISIBLE_DEVICES="$DEV" \
  HF_HOME=/dev/shm/hf-cache HF_HUB_CACHE=/dev/shm/hf-cache/hub TRANSFORMERS_CACHE=/dev/shm/hf-cache/transformers \
  nohup python3 "$SCRIPT" $XARGS --worker "$ID" > "logs/stdout_${TASK}_w${ID}.txt" 2>&1 &
  echo "started $TASK worker $ID on $DEV (pid $!)"
  sleep 2     # stagger model loads: 4 workers share each MIG slice
done
echo "workers detached. follow: tail -f logs/*.log"
