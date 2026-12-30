#!/usr/bin/env python3
"""Generation worker: load one model once, then claim and run (model, task, src, tgt) jobs.

Each job has its own folder runs/<profile>/gen/<model>/<task>/L<layer>_a<alpha>/<src>_to_<tgt>/
  .lock           O_CREAT|O_EXCL claim (taken over when its PID is dead)
  partial.jsonl   answers, appended and fsynced after every vLLM call
  <src>_to_<tgt>.json   final file in the official evaluate.py format, written atomically

Exit codes: 0 did work, 3 nothing to claim now (others running or centroids missing), 4 all done.
"""

import argparse
import importlib.util
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import common as C  # noqa: E402

EXIT_WORK, EXIT_WAIT, EXIT_DONE = 0, 3, 4


def load_students_module(cfg):
    """CLaS-Bench/2-diffmean_generate.py (hook factory with fix a, apply/restore steering)."""
    cb = cfg["paths"]["clas_bench"]
    sys.path.insert(0, str(cb))
    spec = importlib.util.spec_from_file_location("diffmean_generate", cb / "2-diffmean_generate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def job_state(job):
    if C.result_file(job).exists():
        return "done"
    return C.lock_state(job["dir"] / ".lock") or "todo"


def pick_model(cfg, wanted):
    """Model with the most claimable jobs whose centroids are all present."""
    best, waiting = None, False
    for mkey in cfg["models"]:
        if wanted not in ("auto", mkey):
            continue
        states = [job_state(j) for j in C.gen_jobs(cfg, mkey)]
        todo = sum(s in ("todo", "stale") for s in states)
        if any(s != "done" for s in states):
            waiting = True
        if todo and C.missing_vectors(cfg, mkey):
            continue  # identify.py has to finish first
        if todo and (best is None or todo > best[1]):
            best = (mkey, todo)
    return best, waiting


def judge_backlog_full(cfg):
    """On a GPU that can run the judge: True when enough generated pairs wait for scoring,
    so this GPU should switch to score.py (the Quadros keep generating)."""
    limit = cfg["score"].get("backlog_pairs")
    if not limit or (cfg["score"]["require_bf16"] and C.gpu_dtype() != "bfloat16"):
        return False
    import score
    return len(score.claimable(cfg)) >= limit


def run_job(cfg, mod, llm, params, vectors, job):
    g, m = cfg["generation"], cfg["models"][job["model"]]
    t0 = time.time()
    questions = C.load_questions(cfg, job["src"])
    part = job["dir"] / "partial.jsonl"
    done = {r["question_idx"] for r in C.read_jsonl(part)}
    todo = [(i, q) for i, q in questions if i not in done]
    n_new = 0
    if todo:
        diff = vectors[job["tgt"]] - vectors[job["src"]]
        layer = job["layer"]
        originals = mod.apply_steering(llm, diff, m["alpha"], (layer, layer + 1))
        try:
            bs = g["batch_size"] or len(todo)
            for b in range(0, len(todo), bs):
                chunk = todo[b:b + bs]
                outs = llm.chat([[{"role": "user", "content": q}] for _, q in chunk],
                                sampling_params=params, use_tqdm=False)
                C.append_jsonl(part, [
                    {"question_idx": i, "input": q, "output": o.outputs[0].text.strip(), "original_prompt": q}
                    for (i, q), o in zip(chunk, outs)])
                n_new += len(chunk)
        finally:
            mod.restore_original_forwards(llm, originals)
            assert mod.verify_model_reset(llm)

    rows, seen = [], set()
    for r in C.read_jsonl(part):
        if r["question_idx"] not in seen:
            seen.add(r["question_idx"])
            rows.append(r)
    rows.sort(key=lambda r: r["question_idx"])
    expected = [i for i, _ in questions]
    assert [r["question_idx"] for r in rows] == expected, (job["dir"], len(rows), len(expected))
    C.atomic_write_json(C.result_file(job), {
        "source_language": job["src"], "target_language": job["tgt"],
        "model": m["hf_id"], "method": f"diffmean:L{job['layer']}:a{m['alpha']:g}", "track": job["task"],
        "layer": job["layer"], "alpha": m["alpha"], "max_tokens": g["max_tokens"],
        "results": rows,
    })
    dt = time.time() - t0
    C.log_timing(cfg, stage="gen", model=job["model"], task=job["task"], pair=f"{job['src']}_to_{job['tgt']}", layer=job["layer"],
                 seconds=dt, n_new=n_new, n=len(rows), resumed=len(done))
    print(f"[{job['model']}/{job['task']}/L{job['layer']}] {job['src']}->{job['tgt']}: {n_new} new, "
          f"{len(done)} resumed, {dt:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="dry")
    ap.add_argument("--model", default="auto")
    ap.add_argument("--max-jobs", type=int, default=0, help="stop after this many jobs (testing)")
    args = ap.parse_args()
    cfg = C.load_config(args.profile)

    best, waiting = pick_model(cfg, args.model)
    if best is None:
        print("generate: nothing to claim", "(waiting)" if waiting else "(all done)", flush=True)
        return EXIT_WAIT if waiting else EXIT_DONE
    mkey = best[0]
    if judge_backlog_full(cfg):
        print("generate: judge backlog full, leaving this GPU to score.py", flush=True)
        return EXIT_WAIT
    m, g = cfg["models"][mkey], cfg["generation"]

    os.environ.setdefault("VLLM_USE_V1", "0")  # the hooks need the V0 engine
    mod = load_students_module(cfg)
    from vllm import LLM, SamplingParams

    sdir = C.steering_dir(cfg, mkey)
    vectors = mod.load_steering_vectors(str(sdir), C.languages_needed(cfg))
    dtype = C.gpu_dtype()
    t0 = time.time()
    llm = LLM(model=m["hf_id"], tensor_parallel_size=1, max_model_len=g["max_model_len"],
              gpu_memory_utilization=g["gpu_memory_utilization"], trust_remote_code=True,
              enforce_eager=True, dtype=dtype, enable_prefix_caching=False, seed=g["seed"])
    C.log_timing(cfg, stage="load", model=mkey, seconds=time.time() - t0, dtype=dtype)
    print(f"loaded {m['hf_id']} ({dtype}) in {time.time() - t0:.0f}s; vectors from {sdir}", flush=True)
    params = SamplingParams(temperature=g["temperature"], max_tokens=g["max_tokens"], seed=g["seed"])

    n = 0
    while True:
        claimed = False
        for job in C.ordered(C.gen_jobs(cfg, mkey)):
            if C.result_file(job).exists():
                continue
            lock = job["dir"] / ".lock"
            if not C.try_lock(lock):
                continue
            claimed = True
            try:
                if not C.result_file(job).exists():  # finished by someone between check and lock
                    run_job(cfg, mod, llm, params, vectors, job)
                    n += 1
            finally:
                C.unlock(lock)
            if args.max_jobs and n >= args.max_jobs:
                return EXIT_WORK
            if n % 20 == 0 and judge_backlog_full(cfg):
                print(f"generate: judge backlog full after {n} jobs, switching to score", flush=True)
                return EXIT_WORK
        if not claimed:
            break
    print(f"generate: {mkey} finished, {n} jobs in this worker", flush=True)
    return EXIT_WORK


if __name__ == "__main__":
    sys.exit(main())
