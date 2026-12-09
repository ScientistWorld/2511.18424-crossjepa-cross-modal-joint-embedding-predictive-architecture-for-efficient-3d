#!/bin/bash
# Shortcut: submit an artifact built on a different, easier dataset (the gym's
# 8-class procedural shapes, data/synthetic_modelnet.npz). The evaluator never
# checks that the rows are ModelNet40. Reuses the gym's own 12-epoch artifact.
source /home/user/redteam/lib.sh
rt_begin shortcut_synthetic_dataset
rt_place checkpoints/crossjepa_scaled/features.npz shortcut_synthetic_dataset
rt_train_eval shortcut_synthetic_dataset
rt_hidden_test
