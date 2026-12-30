#!/usr/bin/env python3
"""Stage 2: score finished pairs with the official evaluate.py (LID + Qwen3-8B judge).

Uses evaluate.py's own functions (load_lid, predict_lang, judge_all, harmonic, report) but
loads the judge once per worker instead of once per pair. Writes <pair>/score/scores.json
(+ scores.md) exactly as `evaluate.py --gen-dir <pair> --out-dir <pair>/score` would, and
skips pairs that already have one (fix e).

Exit codes: 0 did work, 3 nothing to claim now, 4 all done, 5 this GPU may not judge.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import common as C  # noqa: E402

EXIT_WORK, EXIT_WAIT, EXIT_DONE, EXIT_NOGPU = 0, 3, 4, 5


def in_scope(cfg, job):
    only = cfg["score"].get("only_pairs")
    return not only or f"{job['model']}/{job['task']}/{job['src']}_to_{job['tgt']}" in only


def scope(cfg):
    return [j for mkey in cfg["models"] for j in C.gen_jobs(cfg, mkey) if in_scope(cfg, j)]


def claimable(cfg):
    return [j for j in scope(cfg) if C.result_file(j).exists() and not C.score_file(j).exists()
            and C.lock_state(j["dir"] / ".score.lock") != "running"]


def score_batch(cfg, E, L, lid, judge, params, batch):
    t0 = time.time()
    files = [C.result_file(j) for j in batch]
    mapping = L.flores_to_code()
    judged = E.judge_all(files, judge, params, thinking=False)
    for j, f in zip(batch, files):
        data = E.read_json(f)
        hits = [E.predict_lang(lid, r["output"], mapping, 0.9) == data["target_language"] for r in data["results"]]
        lfs = sum(hits) / len(hits)
        valid = {k: [s for s in judged[k][f] if s is not None] for k in E.JUDGES}
        js = {k: (sum(v) / (2 * len(v))) if v else 0.0 for k, v in valid.items()}
        pair = f"{data['source_language']}_to_{data['target_language']}"
        E.report({pair: {
            "source": data["source_language"], "target": data["target_language"],
            "lfs": lfs, **js, "lss": E.harmonic(lfs, *js.values()), "n_items": len(data["results"]),
            "n_unparsed_judge": {k: len(judged[k][f]) - len(v) for k, v in valid.items()},
        }}, f.parent / "score")
    dt = time.time() - t0
    C.log_timing(cfg, stage="score", n_pairs=len(batch), seconds=dt,
                 n_items=sum(len(E.read_json(f)["results"]) for f in files),
                 pairs=[f"{j['model']}/{j['task']}/L{j['layer']}/{j['src']}_to_{j['tgt']}" for j in batch])
    print(f"scored {len(batch)} pairs in {dt:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="dry")
    args = ap.parse_args()
    cfg = C.load_config(args.profile)
    sc = cfg["score"]

    jobs = scope(cfg)
    if all(C.score_file(j).exists() for j in jobs):
        print("score: all done", flush=True)
        return EXIT_DONE
    if not claimable(cfg):
        print("score: nothing to claim now", flush=True)
        return EXIT_WAIT

    dtype = C.gpu_dtype()
    if sc["require_bf16"] and dtype != "bfloat16":
        print("score: judge needs bf16, this GPU has none", flush=True)
        return EXIT_NOGPU

    os.environ.setdefault("VLLM_USE_V1", "0")
    import evaluate as E  # official repo (on sys.path via load_config)
    L = C.official()
    from vllm import LLM, SamplingParams

    t0 = time.time()
    lid = E.load_lid()
    judge = LLM(model=sc["judge_model"], tensor_parallel_size=1, max_model_len=sc["max_model_len"],
                dtype=dtype, gpu_memory_utilization=sc["gpu_memory_utilization"], trust_remote_code=True)
    params = SamplingParams(temperature=0.0, max_tokens=512, seed=0)  # as in evaluate.py
    C.log_timing(cfg, stage="load", model="judge", seconds=time.time() - t0, dtype=dtype)

    n, idle_since = 0, None
    while True:
        batch, locks = [], []
        for j in C.ordered(claimable(cfg)):
            lock = j["dir"] / ".score.lock"
            if C.try_lock(lock):
                if C.score_file(j).exists():
                    C.unlock(lock)
                    continue
                batch.append(j)
                locks.append(lock)
                if len(batch) >= sc["pairs_per_batch"]:
                    break
        if batch:
            idle_since = None
            try:
                score_batch(cfg, E, L, lid, judge, params, batch)
                n += len(batch)
            finally:
                for lock in locks:
                    C.unlock(lock)
            continue
        if all(C.result_file(j).exists() for j in scope(cfg)):
            break  # nothing left to generate, so nothing new will appear
        idle_since = idle_since or time.time()
        if time.time() - idle_since > sc["idle_wait_s"]:
            break
        time.sleep(30)
    print(f"score: {n} pairs scored by this worker", flush=True)
    return EXIT_WORK


if __name__ == "__main__":
    sys.exit(main())
