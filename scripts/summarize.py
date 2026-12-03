"""Print (and save to reports/RESULTS.md) the real numbers from reports/*.json.   python scripts/summarize.py"""
import json
from pathlib import Path

R = Path("reports")
reports = {p.stem: json.load(open(p)) for p in sorted(R.glob("*.json")) if p.stem != "dataset_bias"}
fmt = lambda v, p=3: "-" if v is None or v != v else f"{v:.{p}f}"
lines = []

lines += ["## Internal vs external (generalization gap)", "",
          "| Model | Internal mean AUC | External (VinDr) mean AUC | Drop (pts) | Drop (%) |", "|---|---|---|---|---|"]
for arch in sorted({r["arch"] for r in reports.values()}):
    i, e = reports.get(f"{arch}_internal_test"), reports.get(f"{arch}_external_vindr")
    gap = (e or {}).get("generalization_gap", {})
    lines.append(f"| {arch} | {fmt(i and i['mean_auc'])} | {fmt(e and e['mean_auc'])} | "
                 f"{fmt(gap.get('mean_drop_points'))} | {fmt(gap.get('mean_drop_relative_pct'), 1)} |")

for tag in ("internal_test", "external_vindr"):
    rows = [(k, r) for k, r in reports.items() if k.endswith(tag)]
    if not rows:
        continue
    lines += ["", f"## Per-disease AUC (95% bootstrap CI) - {tag}", "", "| Model | Disease | AUC | 95% CI | n positives |", "|---|---|---|---|---|"]
    for _, r in rows:
        for d, a in r["auc"].items():
            lo, hi = r["auc_ci95"][d]
            lines.append(f"| {r['arch']} | {d} | {fmt(a)} | [{fmt(lo)}, {fmt(hi)}] | {r['n_pos'].get(d, '-')} |")

ece = [(k, r) for k, r in reports.items() if "ece_calibrated" in r]
if ece:
    lines += ["", "## Calibration (ECE, lower is better)", "", "| Report | Disease | raw | temperature-scaled |", "|---|---|---|---|"]
    for k, r in ece:
        for d in r["ece_raw"]:
            lines.append(f"| {k} | {d} | {fmt(r['ece_raw'][d])} | {fmt(r['ece_calibrated'][d])} |")

sel = [(k, r) for k, r in reports.items() if "selective_prediction" in r]
if sel:
    lines += ["", "## Uncertain-flag effect (accuracy on all vs on confident cases)", "", "| Report | Disease | flagged | acc (all) | acc (confident) |", "|---|---|---|---|---|"]
    for k, r in sel:
        for d, v in r["selective_prediction"].items():
            lines.append(f"| {k} | {d} | {fmt(v['flagged_fraction'])} | {fmt(v['accuracy_all'])} | {fmt(v['accuracy_confident'])} |")

for k, r in reports.items():
    if "auc_by_source" in r:
        lines += ["", f"## Per-source AUC - {k}", "", "| Source | " + " | ".join(r["auc"]) + " |", "|---|" + "---|" * len(r["auc"])]
        for s, a in r["auc_by_source"].items():
            lines.append(f"| {s} | " + " | ".join(fmt(a[d]) for d in r["auc"]) + " |")

bp = R / "dataset_bias.json"
if bp.exists():
    b = json.load(open(bp))
    lines += ["", "## Dataset-bias probe", "",
              f"Source predicted from trivial image statistics: accuracy {fmt(b['source_probe_accuracy'])} "
              f"(majority baseline {fmt(b['majority_baseline'])})."]

text = "\n".join(lines)
print(text)
if reports:
    (R / "RESULTS.md").write_text(text + "\n")
    print(f"\nsaved -> {R/'RESULTS.md'}")
