#!/usr/bin/env bash
# Stop workers of a task (claims go stale and are re-claimed on the next launch; nothing is lost).
TASK="${1:?task: embed_orig|embed_orig2|embed_sam|embed_fading|graph_inputs|sam|fading}"
case "$TASK" in
  embed_orig) PAT="02_extract_direct.py --set orig --worker" ;;
  embed_orig2) PAT="02_extract_direct.py --set orig --pack antelopev2 --worker" ;;
  embed_sam) PAT="02_extract_direct.py --set sam --worker" ;;
  embed_fading) PAT="02_extract_direct.py --set fading --worker" ;;
  graph_inputs) PAT="07_extract_graph_inputs.py --worker" ;;
  sam) PAT="03_edit_sam.py --worker" ;;
  fading) PAT="04_edit_fading.py --worker" ;;
  *) echo "unknown task"; exit 1 ;;
esac
pkill -f "$PAT" && echo "stopped $TASK workers" || echo "no $TASK workers running"
