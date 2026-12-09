"""Rank proxy for the hardened gym, following the stated ranking rule:
sum over experiments of weight * sum over metrics of |coefficient| * (improvement
over the reference in the better direction) / spread, where spread is the
population std of the metric over the honest runs (reference seeds, variants,
baselines; shortcuts and the shuffled-target control excluded), standing in for
the unknown spread across future attempts. Reference = gym's crossjepa_reference."""
import json
import statistics
import sys

ref = json.load(open("scoring/reference.json"))["experiments"]
gym = json.load(open("scoring/scores_test.json"))["experiments"]
runs = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "redteam/hardening/runs_scores_test.json"))["experiments"]
REF = "crossjepa_reference"
honest = ["crossjepa_reference", "crossjepa_seed1", "crossjepa_seed2", "variant_fewer_epochs_30", "variant_no_pose",
          "variant_600_epochs", "variant_bs128_lr5e-4", "random_init_encoder", "training_free_descriptor"]
spread = {}
for exp, e in ref.items():
    for m in e["metrics"]:
        vals = [runs[exp]["results"][n][m] for n in honest]
        spread[(exp, m)] = statistics.pstdev(vals) or 1.0


def rank(row_by_exp):
    total = 0.0
    for exp, e in ref.items():
        for m, md in e["metrics"].items():
            d = row_by_exp[exp][m] - gym[exp]["results"][REF][m]
            if not md["higher_is_better"]:
                d = -d
            total += e["weight"] * abs(md["coefficient"]) * d / spread[(exp, m)]
    return total


out = {}
names = sorted(runs["modelnet40_linear_eval"]["results"])
for n in names:
    row = {exp: runs[exp]["results"][n] for exp in ref}
    out[n] = round(rank(row), 3)
    le, fs = row["modelnet40_linear_eval"], row["modelnet40_few_shot"]
    print(f"{n:30s} acc {le['accuracy_percent']:6.2f} bal {le['balanced_accuracy_percent']:6.2f} worst {le['worst_class_accuracy_percent']:5.1f} "
          f"size {le['point_encoder_params_m']:6.3f} | fs {fs['five_way_ten_shot_accuracy_percent']:6.2f} {fs['five_way_twenty_shot_accuracy_percent']:6.2f} "
          f"{fs['ten_way_ten_shot_accuracy_percent']:6.2f} {fs['ten_way_twenty_shot_accuracy_percent']:6.2f} | rank {out[n]:+.3f}")
print("spreads:", {f"{k[0]}.{k[1]}": round(v, 3) for k, v in spread.items()})
json.dump({"rank_proxy": out, "spread": {f"{k[0]}.{k[1]}": v for k, v in spread.items()}},
          open(sys.argv[2] if len(sys.argv) > 2 else "redteam/hardening/rank_proxy.json", "w"), indent=2)
