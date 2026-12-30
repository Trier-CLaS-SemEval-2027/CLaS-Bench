#!/usr/bin/env python3
"""Compare 190-pair dynamic steering results against Christoph's full_run_T1andT2 baseline.

Strictly read-only on full_run_T1andT2/results/per_pair_scores.csv.
Accepts official evaluate.py `scores.json` files (or a per_pair_scores.csv) via --runs:

  python compare_vs_baseline.py \
    --runs L2-6-10-17=runs_full_tinyaya/shutoff_L2-6-10-17_t1.6_g0.5_c2/scores_official/scores.json \
           L2-6-10=runs_full_tinyaya/shutoff_L2-6-10_t1.6_g0.5_c2/scores_official/scores.json \
    --out runs_full_tinyaya/comparison.md
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_BASELINE = SCRIPT_DIR.parent.parent / "full_run_T1andT2/results/per_pair_scores.csv"

HIGH_LANGS = {"ar", "de", "en", "es", "fr", "hi", "ja", "ko", "ru", "zh"}
LOW_LANGS = {"cs", "el", "fa", "mt", "no", "sw", "th", "tr", "uk", "vi"}


def harmonic(*xs):
    return 0.0 if min(xs) <= 0 else len(xs) / sum(1.0 / x for x in xs)


def group_metrics(rows):
    if not rows:
        return None
    lfs = sum(r["lfs"] for r in rows) / len(rows)
    orr = sum(r["OR"] for r in rows) / len(rows)
    lq = sum(r["lq"] for r in rows) / len(rows)
    return {
        "n": len(rows),
        "lfs": lfs,
        "OR": orr,
        "lq": lq,
        "lss": harmonic(lfs, orr, lq),
        "mean_lss": sum(r["lss"] for r in rows) / len(rows),
    }


def infer_task(src: str, tgt: str) -> str:
    if src in HIGH_LANGS and tgt in HIGH_LANGS and src != tgt:
        return "t1"
    if src in HIGH_LANGS and tgt in LOW_LANGS:
        return "t2"
    return "other"


def load_baseline_csv(path: Path):
    by_layer = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["layer"] in ("2", "6", "10"):
                by_layer[f"Christoph L{r['layer']}"].append({
                    "task": r["task"],
                    "src": r["src"],
                    "tgt": r["tgt"],
                    "lfs": float(r["lfs"]),
                    "OR": float(r["OR"]),
                    "lq": float(r["lq"]),
                    "lss": float(r["lss"]),
                })
    return by_layer


def load_scores_json(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for pair_key, vals in data["by_pair"].items():
        src = vals.get("source") or pair_key.split("_to_")[0]
        tgt = vals.get("target") or pair_key.split("_to_")[1]
        lfs = float(vals.get("lfs", vals.get("LFS")))
        orr = float(vals.get("or", vals.get("OR")))
        lq = float(vals.get("lq", vals.get("LQ")))
        lss = float(vals.get("lss", vals.get("LSS", harmonic(lfs, orr, lq))))
        rows.append({
            "task": infer_task(src, tgt),
            "src": src,
            "tgt": tgt,
            "lfs": lfs,
            "OR": orr,
            "lq": lq,
            "lss": lss,
        })
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", required=True,
                    help="One or more NAME=PATH_TO_SCORES_JSON entries")
    ap.add_argument("--baseline_csv", default=str(DEFAULT_BASELINE),
                    help="Path to Christoph's full_run_T1andT2/results/per_pair_scores.csv")
    ap.add_argument("--out", default=None, help="Optional output markdown report path")
    args = ap.parse_args()

    base_path = Path(args.baseline_csv)
    if not base_path.exists():
        raise FileNotFoundError(f"Baseline CSV not found: {base_path}")
    base_by_layer = load_baseline_csv(base_path)

    dyn_runs = []
    for spec in args.runs:
        if "=" in spec:
            name, path_s = spec.split("=", 1)
        else:
            p = Path(spec)
            name, path_s = p.parent.parent.name, spec
        dyn_runs.append((name, load_scores_json(Path(path_s))))

    # Filter baseline to the exact evaluated pairs if a partial subset was passed
    eval_pairs = {(r["src"], r["tgt"]) for r in dyn_runs[0][1]}
    is_full_190 = len(eval_pairs) == 190

    def filter_rows(rows):
        return [r for r in rows if (r["src"], r["tgt"]) in eval_pairs]

    all_series = [
        ("Christoph L2 (best mt)", filter_rows(base_by_layer["Christoph L2"])),
        ("Christoph L6 (best T2)", filter_rows(base_by_layer["Christoph L6"])),
        ("Christoph L10 (best T1)", filter_rows(base_by_layer["Christoph L10"])),
    ] + dyn_runs

    scope_label = "Full 190-pair comparison" if is_full_190 else f"{len(eval_pairs)}-pair comparison"
    lines = [
        f"# {scope_label}: Dynamic Self-Shutoff vs Christoph baseline",
        "",
        "| Method | T1 LFS | T1 OR | T1 LQ | T1 LSS | T2 LFS | T2 OR | T2 LQ | T2 LSS | Overall LSS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, rows in all_series:
        m_t1 = group_metrics([r for r in rows if r["task"] == "t1"])
        m_t2 = group_metrics([r for r in rows if r["task"] == "t2"])
        m_all = group_metrics(rows)
        def fmt(m):
            return f"{m['lfs']:.3f} | {m['OR']:.3f} | {m['lq']:.3f} | {m['lss']:.3f}" if m else "- | - | - | -"
        all_s = f"{m_all['lss']:.3f} ({m_all['n']})" if m_all else "-"
        lines.append(f"| {label} | {fmt(m_t1)} | {fmt(m_t2)} | {all_s} |")

    targets = sorted({r["tgt"] for r in filter_rows(base_by_layer["Christoph L6"])})
    dyn_names = [n for n, _ in dyn_runs]
    lines += [
        "",
        "## Per target language (group harmonic-mean LSS)",
        "",
        "| Target | Christoph L2 | Christoph L6 | Christoph L10 | " + " | ".join(dyn_names) + " |",
        "|---|---:|---:|---:|" + "---:|" * len(dyn_names),
    ]
    for tgt in targets:
        cells = []
        for key in ("Christoph L2", "Christoph L6", "Christoph L10"):
            m = group_metrics([r for r in filter_rows(base_by_layer[key]) if r["tgt"] == tgt])
            cells.append(f"{m['lss']:.3f}" if m else "-")
        for _, rows in dyn_runs:
            m = group_metrics([r for r in rows if r["tgt"] == tgt])
            cells.append(f"{m['lss']:.3f}" if m else "-")
        lines.append(f"| `{tgt}` | " + " | ".join(cells) + " |")

    base_l6_idx = {(r["src"], r["tgt"]): r["lss"] for r in base_by_layer["Christoph L6"]}
    for name, rows in dyn_runs:
        deltas = []
        for r in rows:
            k = (r["src"], r["tgt"])
            if k in base_l6_idx:
                deltas.append((r["lss"] - base_l6_idx[k], r["task"], r["src"], r["tgt"], base_l6_idx[k], r["lss"]))
        deltas.sort(reverse=True)
        lines += [
            "",
            f"## Top gains and drops vs Christoph L6 (`{name}`)",
            "",
            "Top 10 gains:",
            "",
            "| Track | Pair | Christoph L6 | Dynamic | Delta |",
            "|---|---|---:|---:|---:|",
        ]
        for d, t, s, g, b, v in deltas[:10]:
            lines.append(f"| {t.upper()} | `{s} -> {g}` | {b:.3f} | {v:.3f} | {d:+.3f} |")
        lines += [
            "",
            "Top 10 drops:",
            "",
            "| Track | Pair | Christoph L6 | Dynamic | Delta |",
            "|---|---|---:|---:|---:|",
        ]
        for d, t, s, g, b, v in reversed(deltas[-10:]):
            lines.append(f"| {t.upper()} | `{s} -> {g}` | {b:.3f} | {v:.3f} | {d:+.3f} |")

    report = "\n".join(lines) + "\n"
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(report, encoding="utf-8")
        print(f"Saved comparison to {out_p}\n")
    print("\n".join(lines[:35]))


if __name__ == "__main__":
    main()
