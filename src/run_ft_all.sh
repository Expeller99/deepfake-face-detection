#!/bin/zsh
# Все запуски дообучения ResNet-18 для шага 14 (по очереди, ~5-8 минут каждый на M4 Pro).
# Уже посчитанные (есть файл с оценками) пропускаются.
cd "$(dirname "$0")/.."
for seed in 42 43; do
  for cfg in det_flip ann_flip det_none det_jpeg_scale det_full det_color; do
    [ -f results/baseline/scores_ft_${cfg}_${seed}.parquet ] && continue
    .venv/bin/python src/of_baseline.py ft $cfg $seed || exit 1
  done
done
echo ALL DONE
