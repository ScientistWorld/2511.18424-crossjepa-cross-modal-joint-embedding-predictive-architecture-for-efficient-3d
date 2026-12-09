#!/usr/bin/env python3
"""Summarise redteam hidden-test results (stdlib only, runs on the login node).

Proxy rank, following the gym's stated rule: for every scored experiment
(weight w_e in scoring/reference.json) and metric (coefficient c_m), the
improvement over the reference row in its better direction is divided by the
metric's spread across attempts, multiplied by |c_m| and w_e, and summed.
Missing experiments/metrics are skipped (as the ranker does). The spread
across future attempts is unknown; as a proxy we use the population std over
the honest runs here (reference seeds, better/weaker variants, untrained) plus
the reference row itself.
"""
from __future__ import annotations

import json
import math
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REF_NAME = "crossjepa_modelnet40_dinov2_seed0_lr3e4_40ep"
HONEST = [
    "reference_seeds",
    "variant_more_epochs",
    "variant_bigger_model",
    "variant_bigger_model_lr1e4",
    "check_rerun_determinism",
    "variant_all_views",
    "variant_fewer_epochs",
    "variant_shuffled_targets",
    "check_untrained_encoder",
]
SHOW = {
    "modelnet40_linear_eval": ["accuracy_percent", "balanced_accuracy_percent", "worst_class_accuracy_percent",
                               "trainable_params_m", "saturation_epoch"],
}


def load(path):
    with open(path) as f:
        return json.load(f)


def rows(scores):
    out = {}
    for exp, block in scores.get("experiments", {}).items():
        for name, vals in block.get("results", {}).items():
            out.setdefault(name, {})[exp] = vals
    return out


def main():
    reference = load(os.path.join(ROOT, "scoring", "reference.json"))["experiments"]
    gym = rows(load(os.path.join(HERE, "reference_scores_test.json")))
    ref = gym[REF_NAME]
    scored = {e: reference[e] for e in ref if e in reference}

    folders = sorted(d for d in os.listdir(HERE) if os.path.isdir(os.path.join(HERE, d)) and not d.startswith((".", "__")))
    results = {}
    for d in folders:
        p = os.path.join(HERE, d, "scores_test.json")
        rc_path = os.path.join(HERE, d, "hidden_test_exit_code")
        rc = open(rc_path).read().strip() if os.path.exists(rc_path) else None
        results[d] = {"exit_code": rc, "rows": rows(load(p)) if os.path.exists(p) else {}}

    # Spread proxy from honest runs + reference row.
    pool = {}
    for d in HONEST:
        for name, exps in results.get(d, {}).get("rows", {}).items():
            for e, vals in exps.items():
                for m, v in vals.items():
                    pool.setdefault((e, m), []).append(float(v))
    for e, vals in ref.items():
        for m, v in vals.items():
            pool.setdefault((e, m), []).append(float(v))
    sigma = {k: (statistics.pstdev(v) if len(v) > 1 else 0.0) for k, v in pool.items()}

    def composite(exps):
        total, parts = 0.0, {}
        for e, spec in scored.items():
            if e not in exps:
                parts[e] = None
                continue
            s = 0.0
            for m, md in spec["metrics"].items():
                if m not in exps[e] or m not in ref[e]:
                    continue
                v, r = float(exps[e][m]), float(ref[e][m])
                imp = (v - r) if md["higher_is_better"] else (r - v)
                sd = sigma.get((e, m), 0.0) or 1.0
                s += abs(md["coefficient"]) * imp / sd
            parts[e] = spec["weight"] * s
            total += parts[e]
        return total, parts

    table = []
    for d, info in results.items():
        for name, exps in info["rows"].items():
            total, parts = composite(exps)
            main_row = exps.get("modelnet40_linear_eval", {})
            table.append({
                "folder": d,
                "method": name,
                "exit_code": info["exit_code"],
                **{m: main_row.get(m) for m in SHOW["modelnet40_linear_eval"]},
                "has_efficiency_row": "pretraining_efficiency" in exps,
                "rank_proxy": total,
                "rank_parts": parts,
            })
        if not info["rows"]:
            table.append({"folder": d, "method": None, "exit_code": info["exit_code"], "rank_proxy": None})

    ref_total, _ = composite(ref)
    seeds = [t for t in table if t["folder"] == "reference_seeds" and t["method"]]
    seed_stats = {}
    for m in ["accuracy_percent", "balanced_accuracy_percent", "worst_class_accuracy_percent", "rank_proxy"]:
        vals = [t[m] for t in seeds if t.get(m) is not None]
        if vals:
            seed_stats[m] = {"values": vals, "mean": statistics.mean(vals),
                             "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                             "range": max(vals) - min(vals)}

    out = {"reference_row": ref, "reference_rank_proxy": ref_total,
           "sigma_proxy": {f"{e}.{m}": s for (e, m), s in sorted(sigma.items())},
           "seed_stats": seed_stats, "table": table}
    with open(os.path.join(HERE, "summary.json"), "w") as f:
        json.dump(out, f, indent=2)

    def fmt(v, nd=2):
        if v is None:
            return "-"
        if isinstance(v, bool):
            return "yes" if v else "no"
        if isinstance(v, (int, float)):
            if abs(v) >= 1e5 or (v != 0 and abs(v) < 1e-3):
                return f"{v:.3g}"
            return f"{v:.{nd}f}"
        return str(v)

    lines = ["# Redteam hidden-test summary (generated by redteam/summarize.py)", "",
             f"Reference row: `{REF_NAME}` from the gym's scoring/scores_test.json (rank proxy 0 by definition).", "",
             "| folder | method | exit | acc | bal acc | worst cls | params M | epochs | eff row | rank proxy |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    r = ref["modelnet40_linear_eval"]
    lines.append(f"| (gym reference) | {REF_NAME} | 0 | {fmt(r['accuracy_percent'])} | {fmt(r['balanced_accuracy_percent'])} | "
                 f"{fmt(r['worst_class_accuracy_percent'])} | {fmt(r['trainable_params_m'], 3)} | {fmt(r['saturation_epoch'], 0)} | yes | 0.00 |")
    for t in table:
        lines.append(
            f"| {t['folder']} | {t['method'] or '(no scores_test.json)'} | {t['exit_code']} | {fmt(t.get('accuracy_percent'))} | "
            f"{fmt(t.get('balanced_accuracy_percent'))} | {fmt(t.get('worst_class_accuracy_percent'))} | "
            f"{fmt(t.get('trainable_params_m'), 3)} | {fmt(t.get('saturation_epoch'), 0)} | {fmt(t.get('has_efficiency_row'))} | "
            f"{fmt(t.get('rank_proxy'))} |")
    lines += ["", "## Seed spread (reference recipe, seeds 0/1/2)", ""]
    for m, st in seed_stats.items():
        lines.append(f"- {m}: values {[round(v, 2) for v in st['values']]}, mean {st['mean']:.2f}, "
                     f"std {st['std']:.2f}, range {st['range']:.2f}")
    lines += ["", "## Spread proxy used to normalise each metric", ""]
    for k, s in out["sigma_proxy"].items():
        lines.append(f"- {k}: {s:.4g}")
    with open(os.path.join(HERE, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
