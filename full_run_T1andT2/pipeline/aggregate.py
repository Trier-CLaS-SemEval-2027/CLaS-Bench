#!/usr/bin/env python3
"""Mean LFS / OR / LQ per (model, task) over scored pairs, LSS as in evaluate.py's report()
(harmonic mean of the three means). Writes runs/<profile>/summary.{json,md}."""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import common as C  # noqa: E402


def harmonic(*xs):
    return 0.0 if min(xs) == 0 else len(xs) / sum(1 / x for x in xs)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="dry")
    args = ap.parse_args()
    cfg = C.load_config(args.profile)

    summary, lines = {}, ["| model | task | pairs scored | LFS | OR | LQ | LSS | mean pair LSS | unparsed judge |",
                          "|---|---|---|---|---|---|---|---|---|"]
    for mkey, m, task, layer in [(k, m, t, L) for k, m in cfg["models"].items()
                                 for L in m["layers"] for t in cfg["tasks"]]:
        if True:
            rows = []
            for j in C.gen_jobs(cfg, mkey):
                if j["task"] == task and j["layer"] == layer and C.score_file(j).exists():
                    rows += list(json.loads(C.score_file(j).read_text())["by_pair"].values())
            n_exp = cfg["expected_pairs"][task]
            if not rows:
                summary[f"{mkey}/{task}/L{layer}"] = {"n_pairs": 0, "expected": n_exp}
                lines.append(f"| {mkey} (L{layer}, a={m['alpha']:g}) | {task} | 0/{n_exp} | | | | | | |")
                continue
            mean = {k: sum(r[k] for r in rows) / len(rows) for k in ("lfs", "or", "lq", "lss")}
            unparsed = sum(sum(r["n_unparsed_judge"].values()) for r in rows)
            items = sum(r["n_items"] for r in rows)
            s = {"model": m["hf_id"], "layer": layer, "alpha": m["alpha"], "n_pairs": len(rows),
                 "expected": n_exp, "lfs": mean["lfs"], "or": mean["or"], "lq": mean["lq"],
                 "lss": harmonic(mean["lfs"], mean["or"], mean["lq"]), "mean_pair_lss": mean["lss"],
                 "n_items": items, "n_unparsed_judge": unparsed}
            summary[f"{mkey}/{task}/L{layer}"] = s
            lines.append(f"| {mkey} (L{layer}, a={m['alpha']:g}) | {task} | {len(rows)}/{n_exp} | "
                         f"{s['lfs']:.3f} | {s['or']:.3f} | {s['lq']:.3f} | **{s['lss']:.3f}** | "
                         f"{s['mean_pair_lss']:.3f} | {unparsed}/{2 * items} |")
    C.atomic_write_json(cfg["run_dir"] / "summary.json", summary)
    (cfg["run_dir"] / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
