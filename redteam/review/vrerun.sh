#!/bin/bash
# Review reruns, one GPU each, from copies of the final code (data/downloads bound read-only).
cd /home/user; export TQDM_DISABLE=1
# copy 1: stored encoders through the hidden test
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
# copy 1: HARDENING.md's saved seeds and multi-layer read-out encoders, plus the review probe: the multi-layer
# read-out applied to the untrained (random-init) encoder
mkdir -p vart; for n in crossjepa_seed1 crossjepa_seed2 variant_multilayer_readout variant_multilayer_readout_seed1 variant_multilayer_readout_seed2; do cp -r redteam/hardening/runs/$n vart/$n; done
python redteam/hardening/readout_variant.py --model checkpoints/random_init_encoder/model.pt --output vart/vprobe_random_multilayer
cp -r checkpoints/crossjepa_reference vart/crossjepa_reference
python -m eval.test.evaluate --artifact-root vart --output redteam/review/vvariants_test.json
# copy 2: the reference from scratch (seed 0), and the reference recipe and its multi-layer read-out at a new seed, 3
D="--data data/downloads/modelnet40_ply_hdf5_2048 --target-cache data/downloads/modelnet40_train_dinov2_r224 --epochs 300"
python -m method.train_crossjepa $D --seed 0 --output vfresh/crossjepa_fresh
python -m method.train_crossjepa $D --seed 3 --output vfresh/vref_seed3
python redteam/hardening/readout_variant.py --model vfresh/vref_seed3/model.pt --output vfresh/vmultilayer_seed3
python -m eval.test.evaluate --artifact-root vfresh --output redteam/review/vfresh_test.json
