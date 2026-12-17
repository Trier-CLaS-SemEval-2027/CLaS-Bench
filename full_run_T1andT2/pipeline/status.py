#!/usr/bin/env python3
"""done / running / todo per stage, with an ETA from the timings of the last hour."""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import common as C  # noqa: E402


def eta(cfg, stage, left, unit="pairs"):
    f = cfg["run_dir"] / "timings.jsonl"
    if not left or not f.exists():
        return ""
    now = time.time()
    rows = [r for r in C.read_jsonl(f) if r.get("stage") == stage and now - r["t"] < 3600]
    if not rows:
        return ""
    k = sum(r.get("n_pairs", 1) for r in rows)
    span = max(now - min(r["t"] - r["seconds"] for r in rows), 1)
    rate = k / span  # jobs per second across all workers
    return f"  rate {rate * 3600:.0f} {unit}/h, ETA {left / rate / 3600:.1f} h"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="dry")
    args = ap.parse_args()
    cfg = C.load_config(args.profile)

    import identify
    miss = identify.jobs(cfg)
    run = sum(C.lock_state(j["dir"] / f".lock.{j['lang']}") == "running" for j in miss)
    print(f"identify: {len(miss)} centroids missing ({run} running)" + eta(cfg, "identify", len(miss), "langs"))

    import score
    for mkey in cfg["models"]:
        for task in cfg["tasks"]:
            js = [j for j in C.gen_jobs(cfg, mkey) if j["task"] == task]
            done = sum(C.result_file(j).exists() for j in js)
            running = sum(not C.result_file(j).exists() and C.lock_state(j["dir"] / ".lock") == "running" for j in js)
            sj = [j for j in score.scope(cfg) if j["model"] == mkey and j["task"] == task]
            sdone = sum(C.score_file(j).exists() for j in sj)
            full = sum(all(C.result_file(j).exists() for j in js if j["layer"] == L) for L in cfg["models"][mkey]["layers"])
            print(f"{mkey:8s} {task} ({full}/{len(cfg['models'][mkey]['layers'])} layers complete): gen {done}/{len(js)} done, {running} running, {len(js) - done - running} todo"
                  f" | score {sdone}/{len(sj)}")
    left_gen = sum(not C.result_file(j).exists() for m in cfg["models"] for j in C.gen_jobs(cfg, m))
    print("gen:" + (eta(cfg, "gen", left_gen) or " -"))
    left_sc = sum(not C.score_file(j).exists() for j in score.scope(cfg))
    print("score:" + (eta(cfg, "score", left_sc) or " -"))
    pids = cfg["run_dir"] / "workers"
    if pids.exists():
        alive = [p.name for p in pids.glob("gpu*.pid") if C.pid_alive(int(p.read_text()))]
        print(f"worker loops alive: {sorted(alive)}")


if __name__ == "__main__":
    main()
