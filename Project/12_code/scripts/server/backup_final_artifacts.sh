#!/bin/bash
# Backup the current project's logs / JSONs / selected outputs into a dated folder.
set -euo pipefail

DRY_RUN=0
INCLUDE_CHECKPOINTS=0
BACKUP_ROOT=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --include-checkpoints)
      INCLUDE_CHECKPOINTS=1
      shift
      ;;
    --backup-root)
      BACKUP_ROOT=$2
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [ -z "$BACKUP_ROOT" ]; then
  BACKUP_ROOT=~/cs308/backups/$(date +%Y%m%d_%H%M%S)_final
fi

BACKUP_ROOT=$(eval echo "$BACKUP_ROOT")
MANIFEST=$(mktemp)

add_target() {
  local path="$1"
  if [ -e "$path" ]; then
    echo "OK $path" >> "$MANIFEST"
  else
    echo "MISSING $path" >> "$MANIFEST"
  fi
}

add_target ~/cs308/logs/0612_R002_figurines_full.log
add_target ~/cs308/logs/0612_R002_figurines_part2.log
add_target ~/cs308/logs/0612_R003_ramen_full.log
add_target ~/cs308/logs/0612_R003_ramen_part2.log
add_target ~/cs308/logs/0612_R004_teatime_full.log
add_target ~/cs308/logs/0612_R004_teatime_part2.log
add_target ~/cs308/logs/0613_stage4_bear_h1.log
add_target ~/cs308/logs/0613_stage4_kitchen_h1.log
add_target ~/cs308/logs/0613_stage4_bear_h2.log
add_target ~/cs308/logs/0613_h3_multiview_eval.log
add_target ~/cs308/tmp/h3_multiview_selection_eval.json
add_target ~/cs308/code/gaussian-grouping/output/h3_multiview_selection_eval
add_target ~/cs308/code/gaussian-grouping/output/bear/point_cloud_object_removal/iteration_30000/point_cloud.ply
add_target ~/cs308/code/gaussian-grouping/output/mipnerf360/kitchen/point_cloud_object_removal/iteration_30000/point_cloud.ply
add_target ~/cs308/code/gaussian-grouping/output/bear/point_cloud_object_inpaint/iteration_9999/point_cloud.ply

if [ "$INCLUDE_CHECKPOINTS" = "1" ]; then
  add_target ~/cs308/code/gaussian-grouping/output/lerf_mask/figurines/point_cloud/iteration_30000
  add_target ~/cs308/code/gaussian-grouping/output/lerf_mask/ramen/point_cloud/iteration_30000
  add_target ~/cs308/code/gaussian-grouping/output/lerf_mask/teatime/point_cloud/iteration_30000
  add_target ~/cs308/code/gaussian-grouping/output/bear/point_cloud/iteration_30000
  add_target ~/cs308/code/gaussian-grouping/output/mipnerf360/kitchen/point_cloud/iteration_30000
fi

if [ "$DRY_RUN" = "1" ]; then
  echo "Dry run only. Backup root would be: $BACKUP_ROOT"
  cat "$MANIFEST"
  rm -f "$MANIFEST"
  exit 0
fi

mkdir -p "$BACKUP_ROOT"
cp "$MANIFEST" "$BACKUP_ROOT/manifest.txt"

while read -r status path; do
  if [ "$status" != "OK" ]; then
    continue
  fi
  dest="$BACKUP_ROOT${path#"$HOME"}"
  mkdir -p "$(dirname "$dest")"
  if [ -d "$path" ]; then
    rsync -a "$path/" "$dest/"
  else
    cp -p "$path" "$dest"
  fi
done < "$MANIFEST"

echo "Backup written to $BACKUP_ROOT"
echo "Manifest: $BACKUP_ROOT/manifest.txt"
rm -f "$MANIFEST"
