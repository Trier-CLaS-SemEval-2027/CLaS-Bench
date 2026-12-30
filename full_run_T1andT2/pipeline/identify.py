#!/usr/bin/env python3
"""Stage 0: compute missing DiffMean centroids, one job per (model, language).

Tokenises CulturaX like identification/0-load_data.py (streaming, shuffle buffer 1000,
seed 42), then runs the students' identification/diffmean.py unchanged apart from fix c.

Exit codes: 0 did work, 3 nothing to claim now (others running), 4 nothing missing.
"""

import argparse
import os
import random
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import common as C  # noqa: E402

EXIT_WORK, EXIT_WAIT, EXIT_DONE = 0, 3, 4


def tokenize(hf_id, lang, n_tokens, path, seed=42):
    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(hf_id, use_fast=True)
    ds = load_dataset("uonlp/CulturaX", lang, split="train", streaming=True)
    random.seed(seed)
    ds = ds.shuffle(seed=seed, buffer_size=int(os.environ.get("CLAS_BENCH_SHUFFLE_BUFFER", "1000")))
    ids = []
    for ex in ds:
        text = ex.get("text") or ""
        if not text.strip():
            continue
        ids.extend(tok.encode(text, add_special_tokens=False))
        if len(ids) >= n_tokens:
            break
    ids = ids[:n_tokens]
    tmp = path.with_suffix(".tmp")
    torch.save(torch.LongTensor(ids), tmp)
    os.replace(tmp, path)
    return len(ids)


def jobs(cfg):
    out = []
    for mkey, m in cfg["models"].items():
        d = C.steering_dir(cfg, mkey)
        for lang in C.missing_vectors(cfg, mkey):
            out.append(dict(model=mkey, lang=lang, dir=d, tag=m["vector_tag"], hf_id=m["hf_id"]))
    return out


def run_job(cfg, job):
    ic = cfg["identify"]
    tok_dir = job["dir"] / "tokens"
    tok_dir.mkdir(parents=True, exist_ok=True)
    tok_file = tok_dir / f"culturax_{job['lang']}.pt"
    t0 = time.time()
    if not tok_file.exists():
        n = tokenize(job["hf_id"], job["lang"], ic["max_tokens_data"], tok_file)
        print(f"tokenised {job['lang']}: {n:,} tokens in {time.time() - t0:.0f}s", flush=True)
    t1 = time.time()
    ident = cfg["paths"]["clas_bench"] / "identification"
    cmd = [sys.executable, "diffmean.py", "-m", job["hf_id"], "-l", job["lang"],
           "-s", f"{job['tag']} {job['tag']}", "--data_dir", str(tok_dir), "--out_dir", str(job["dir"]),
           "--max_tokens_data", str(ic["max_tokens_data"]), "--max_model_len", str(ic["max_model_len"])]
    env = dict(os.environ, VLLM_USE_V1="0", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    subprocess.run(cmd, cwd=ident, env=env, check=True)
    assert C.vector_path(job["dir"], job["lang"], job["tag"]).exists()
    C.log_timing(cfg, stage="identify", model=job["model"], lang=job["lang"],
                 seconds=time.time() - t0, tokenize_s=t1 - t0, diffmean_s=time.time() - t1,
                 n_tokens=ic["max_tokens_data"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="dry")
    args = ap.parse_args()
    cfg = C.load_config(args.profile)
    js = jobs(cfg)
    if not js:
        print("identify: all centroids present", flush=True)
        return EXIT_DONE
    n = 0
    for job in C.shuffled(js):
        if C.vector_path(job["dir"], job["lang"], job["tag"]).exists():
            continue
        lock = job["dir"] / f".lock.{job['lang']}"
        if not C.try_lock(lock):
            continue
        try:
            if not C.vector_path(job["dir"], job["lang"], job["tag"]).exists():
                run_job(cfg, job)
                n += 1
        finally:
            C.unlock(lock)
    print(f"identify: {n} centroids computed by this worker", flush=True)
    return EXIT_WORK if n else EXIT_WAIT


if __name__ == "__main__":
    sys.exit(main())
