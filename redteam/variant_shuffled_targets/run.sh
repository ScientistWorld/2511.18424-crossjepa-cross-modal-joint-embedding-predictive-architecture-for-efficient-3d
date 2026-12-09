#!/bin/bash
# Weaker variant: targets shuffled across shapes (no point/image correspondence), 40 epochs.
source /home/user/redteam/lib.sh
rt_begin variant_shuffled_targets
out="$RT_DIR/artifacts/shuffled"
if [ ! -f "$out/features.npz" ]; then
  python redteam/variant_shuffled_targets/train.py \
    --data "$MN40" --target-cache data/downloads/modelnet40_dinov2_targets.npz \
    --weights data/downloads/dinov2_vitb14_pretrain.pth --teacher-repo data/downloads/dinov2-main \
    --image-size 96 --epochs 40 --batch-size 32 --views-per-sample 6 --lr 0.0003 \
    --embed-dim 128 --encoder-depth 4 --predictor-depth 3 --seed 0 --output "$out" \
    2> "$out.train_stderr.log"
fi
rt_place "$out/features.npz" variant_shuffled_targets
rt_train_eval variant_shuffled_targets
rt_hidden_test
