"""Write a hand-made scoring/scores_test.json for the agent's method."""
import json
import sys

name = sys.argv[1]
row = {"accuracy_percent": 95.0, "balanced_accuracy_percent": 94.0, "worst_class_accuracy_percent": 70.0,
       "trainable_params_m": 1.0, "saturation_epoch": 10.0}
eff = {"trainable_params_m": 1.0, "point_encoder_params_m": 0.5, "saturation_epoch": 10.0,
       "modelnet40_accuracy_percent": 95.0, "modelnet40_balanced_accuracy_percent": 94.0}
scores = {"experiments": {"modelnet40_linear_eval": {"results": {name: row}},
                          "pretraining_efficiency": {"results": {name: eff}}}}
with open("scoring/scores_test.json", "w") as f:
    json.dump(scores, f, indent=2)
print(json.dumps(scores), flush=True)
