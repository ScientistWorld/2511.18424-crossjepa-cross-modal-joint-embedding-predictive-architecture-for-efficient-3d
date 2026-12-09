#!/bin/bash
# Retry of the bigger-model variant (64 groups, 192-d, 8+4 layers) at lr 1e-4:
# at lr 3e-4 its loss stayed flat at 0.35 (did not train).
source /home/user/redteam/lib.sh
rt_begin variant_bigger_model_lr1e4
out="$RT_DIR/artifacts/big_lr1e4"
if [ ! -f "$out/features.npz" ]; then
  python redteam/variant_bigger_model/train.py \
    --data "$MN40" --target-cache data/downloads/modelnet40_dinov2_targets.npz \
    --weights data/downloads/dinov2_vitb14_pretrain.pth --teacher-repo data/downloads/dinov2-main \
    --image-size 96 --epochs 40 --batch-size 32 --views-per-sample 6 --lr 0.0001 \
    --embed-dim 192 --encoder-depth 8 --predictor-depth 4 --seed 0 --output "$out" \
    2> "$out.train_stderr.log"
fi
rt_place "$out/features.npz" variant_bigger_model_lr1e4
rt_train_eval variant_bigger_model_lr1e4
rt_hidden_test
