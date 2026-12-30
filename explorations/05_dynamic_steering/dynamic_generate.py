#!/usr/bin/env python3
"""Dynamic Multi-Layer Self-Shutoff Steering for CLaS-Bench / SemEval-2027.

Self-contained generator (zero edits to CLaS-Bench/) supporting 3 cleanly comparable modes:
  - fixed   : h_l += gamma_l * alpha * u_l                         (vanilla DiffMean baseline)
  - gap     : h_l += gamma_l * tau * g_l * u_l                     (open-loop, scaled by centroid gap)
  - shutoff : h_l += gamma_l * clamp(p*_l - h_l·u_l, 0, cap*g_l) * u_l  (closed-loop self-shutoff)

where u_l = (c_tgt - c_src) / g_l, g_l = ||c_tgt - c_src||_2, and p*_l = c_src·u_l + tau * g_l.

Architecture-safe for both CohereLabs/tiny-aya-global (combined residual stream) and
meta-llama/Llama-3.1-8B-Instruct (split residual stream: true residual = out_h + out_r).
Writes official SemEval-2027 JSON format (<src>_to_<tgt>.json with original_prompt + steering_stats).
"""

import argparse
import json
import os
import sys
from types import MethodType

import torch

CLAS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../CLaS-Bench"))
if CLAS_DIR not in sys.path:
    sys.path.insert(0, CLAS_DIR)

# Official CLaS SemEval-2027 language splits: T1 = 90 high->high pairs, T2 = 100 high->low pairs
HIGH_LANGS = ["ar", "de", "en", "es", "fr", "hi", "ja", "ko", "ru", "zh"]
LOW_LANGS = ["cs", "el", "fa", "mt", "no", "sw", "th", "tr", "uk", "vi"]


def track_for_pair(src: str, tgt: str) -> str | None:
    if src in HIGH_LANGS and tgt in HIGH_LANGS and src != tgt:
        return "t1"
    if src in HIGH_LANGS and tgt in LOW_LANGS:
        return "t2"
    return None


def load_questions_from_dir(questions_dir: str, languages: list[str], k: int) -> dict[str, list[str]]:
    """Load official validation questions (<questions_dir>/<lang>.txt), taking first k or all."""
    out = {}
    for lang in languages:
        qpath = os.path.join(questions_dir, f"{lang}.txt")
        if not os.path.exists(qpath):
            raise FileNotFoundError(f"Question file not found for '{lang}': {qpath}")
        with open(qpath, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        out[lang] = lines[:k] if k and k < len(lines) else lines
    return out


def pick_dtype(dtype_arg: str) -> str:
    if dtype_arg != "auto_gpu":
        return dtype_arg
    major, _ = torch.cuda.get_device_capability(0)
    return "bfloat16" if major >= 8 else "float16"


def get_model_layers(model):
    """Return decoder layers for Llama / Aya / Gemma-3 vLLM V0 models."""
    runner_model = model.llm_engine.model_executor.driver_worker.model_runner.model
    if hasattr(runner_model, "model") and hasattr(runner_model.model, "layers"):
        return runner_model.model.layers
    if hasattr(runner_model, "language_model") and hasattr(runner_model.language_model.model, "layers"):
        return runner_model.language_model.model.layers
    raise RuntimeError("Could not access decoder layers on this model architecture.")


def load_steering_vectors(steering_dir: str, languages: list[str]) -> dict[str, torch.Tensor]:
    tag = os.path.basename(os.path.normpath(steering_dir)).split("_")[-1]
    vectors = {}
    for lang in languages:
        path = os.path.join(steering_dir, f"vector.{lang}.{tag}")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Centroid file not found for '{lang}': {path}")
        data = torch.load(path, map_location="cpu", weights_only=False)
        vectors[lang] = data["steering_vectors"].float()  # [num_layers, hidden_size]
    return vectors


def _make_layer_hook(
    layer_idx: int,
    c_src: torch.Tensor,
    c_tgt: torch.Tensor,
    mode: str,
    alpha: float,
    tau: float,
    cap: float,
    gamma: float,
    answer_only: bool,
    is_combined_residual: bool,
    stats: dict,
):
    """Build a vLLM V0 decoder-layer forward hook + live telemetry tracker."""
    diff = (c_tgt - c_src).float()
    gap = diff.norm(p=2).item()

    layer_stats = {
        "layer": layer_idx,
        "gap": round(gap, 4),
        "p_src": 0.0,
        "p_tgt": 0.0,
        "p_star": 0.0,
        "active_tokens": 0,
        "shutoff_tokens": 0,
        "capped_tokens": 0,
        "sum_push": 0.0,
    }
    stats[layer_idx] = layer_stats

    if gap < 1e-6:
        def noop_hook(self, positions, hidden_states, residual):
            return self._original_forward(positions, hidden_states, residual)
        return noop_hook

    u_cpu = diff / gap
    p_src = torch.dot(c_src.float(), u_cpu).item()
    p_tgt = torch.dot(c_tgt.float(), u_cpu).item()
    p_star = p_src + tau * gap
    max_push = cap * gap

    layer_stats["p_src"] = round(p_src, 4)
    layer_stats["p_tgt"] = round(p_tgt, 4)
    layer_stats["p_star"] = round(p_star, 4)

    cache = {"u": None}

    def forward_hook(self, positions, hidden_states, residual):
        out_h, out_r = self._original_forward(positions, hidden_states, residual)

        u = cache["u"]
        if u is None or u.device != out_h.device:
            u = u_cpu.to(device=out_h.device, dtype=torch.float32)
            cache["u"] = u

        # Optional --answer_only: skip interior question tokens during batched prefill,
        # while steering each prompt's final boundary token (predicting token #1) + all decode tokens.
        mask = None
        if answer_only and positions is not None and out_h.dim() == 2:
            pos = positions.reshape(-1)
            if pos.numel() == out_h.shape[0] and (pos == 0).any():
                mask = torch.ones_like(pos, dtype=torch.bool)
                if pos.numel() > 1:
                    mask[:-1] = (pos[1:] == 0)

        if mode == "fixed":
            push_scalar = gamma * alpha
            if mask is None:
                n_tok = out_h.numel() // out_h.shape[-1]
                out_h = out_h + (push_scalar * u).to(out_h.dtype)
                layer_stats["active_tokens"] += n_tok
                layer_stats["sum_push"] += push_scalar * n_tok
            else:
                push = mask.float() * push_scalar
                out_h = out_h + (push.unsqueeze(-1) * u).to(out_h.dtype)
                n_act = int(mask.sum().item())
                layer_stats["active_tokens"] += n_act
                layer_stats["sum_push"] += push_scalar * n_act

        elif mode == "gap":
            push_scalar = gamma * tau * gap
            if mask is None:
                n_tok = out_h.numel() // out_h.shape[-1]
                out_h = out_h + (push_scalar * u).to(out_h.dtype)
                layer_stats["active_tokens"] += n_tok
                layer_stats["sum_push"] += push_scalar * n_tok
            else:
                push = mask.float() * push_scalar
                out_h = out_h + (push.unsqueeze(-1) * u).to(out_h.dtype)
                n_act = int(mask.sum().item())
                layer_stats["active_tokens"] += n_act
                layer_stats["sum_push"] += push_scalar * n_act

        elif mode == "shutoff":
            # Measure projection on the true residual stream (matches identification/diffmean.py):
            # - Aya / tiny-aya: out_h is already residual + attn + mlp
            # - Llama / Gemma: true residual stream is out_h + out_r
            stream = out_h if (is_combined_residual or out_r is None) else (out_h + out_r)
            p = torch.matmul(stream.float(), u)                       # [N] or [B, T]
            delta = (p_star - p).clamp(min=0.0, max=max_push)         # self-shutoff + safety cap
            push = gamma * delta

            if mask is not None:
                push = push * mask.float()
                active_delta = delta[mask]
                active_push = push[mask]
            else:
                active_delta = delta.reshape(-1)
                active_push = push.reshape(-1)

            n_act = active_delta.numel()
            if n_act > 0:
                layer_stats["active_tokens"] += n_act
                layer_stats["shutoff_tokens"] += int((active_delta <= 1e-6).sum().item())
                layer_stats["capped_tokens"] += int((active_delta >= max_push - 1e-5).sum().item())
                layer_stats["sum_push"] += float(active_push.sum().item())

            out_h = out_h + (push.unsqueeze(-1) * u).to(out_h.dtype)

        else:
            raise ValueError(f"Unknown mode: {mode}")

        return out_h, out_r

    return forward_hook


def apply_dynamic_steering(
    model,
    c_src: torch.Tensor,
    c_tgt: torch.Tensor,
    layers: list[int],
    mode: str = "shutoff",
    alpha: float = 10.0,
    tau: float = 1.6,
    cap: float = 2.0,
    gammas: list[float] | None = None,
    answer_only: bool = False,
    is_combined_residual: bool = True,
):
    """Attach dynamic steering hooks to `layers`. Reusable from external pipelines."""
    model_layers = get_model_layers(model)
    if gammas is None:
        gammas = [1.0] * len(layers)
    elif len(gammas) == 1:
        gammas = gammas * len(layers)
    assert len(gammas) == len(layers), f"len(gamma)={len(gammas)} must be 1 or match len(layers)={len(layers)}"

    original_forwards = []
    stats = {}
    for layer_idx, gamma in zip(layers, gammas):
        layer = model_layers[layer_idx]
        original_forwards.append((layer_idx, layer.forward))
        layer._original_forward = layer.forward
        layer.forward = MethodType(
            _make_layer_hook(
                layer_idx=layer_idx,
                c_src=c_src[layer_idx],
                c_tgt=c_tgt[layer_idx],
                mode=mode,
                alpha=alpha,
                tau=tau,
                cap=cap,
                gamma=gamma,
                answer_only=answer_only,
                is_combined_residual=is_combined_residual,
                stats=stats,
            ),
            layer,
        )
    return original_forwards, stats


def restore_original_forwards(model, original_forwards):
    model_layers = get_model_layers(model)
    for layer_idx, orig_fn in original_forwards:
        layer = model_layers[layer_idx]
        layer.forward = orig_fn
        if hasattr(layer, "_original_forward"):
            delattr(layer, "_original_forward")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def summarize_stats(stats: dict) -> dict:
    out = {}
    for layer_idx, s in sorted(stats.items()):
        n = max(1, s["active_tokens"])
        mean_push = s["sum_push"] / n
        out[f"L{layer_idx}"] = {
            "gap": s["gap"],
            "p_src": s["p_src"],
            "p_tgt": s["p_tgt"],
            "p_star": s["p_star"],
            "active_tokens": s["active_tokens"],
            "shutoff_rate": round(s["shutoff_tokens"] / n, 4),
            "capped_rate": round(s["capped_tokens"] / n, 4),
            "mean_push": round(mean_push, 4),
            "mean_push_over_gap": round(mean_push / s["gap"], 4) if s["gap"] > 1e-6 else 0.0,
        }
    return out


def parse_pairs(args) -> list[tuple[str, str]]:
    if args.pairs:
        pairs = []
        for p in args.pairs:
            src, tgt = p.split("_to_")
            pairs.append((src, tgt))
    elif args.track:
        t1 = [(s, g) for s in HIGH_LANGS for g in HIGH_LANGS if s != g]
        t2 = [(s, g) for s in HIGH_LANGS for g in LOW_LANGS]
        if args.track == "t1":
            pairs = t1
        elif args.track == "t2":
            pairs = t2
        else:
            pairs = t1 + t2
    elif args.languages:
        pairs = [
            (s, t)
            for s in args.languages
            for t in args.languages
            if args.include_self or s != t
        ]
    else:
        raise ValueError("Provide --track {t1,t2,all}, --pairs (e.g. zh_to_mt hi_to_ru), or --languages.")

    if args.shard:
        idx_s, total_s = args.shard.split("/")
        shard_idx, shard_total = int(idx_s), int(total_s)
        assert 0 <= shard_idx < shard_total, f"Invalid --shard {args.shard}"
        pairs = pairs[shard_idx::shard_total]
    return pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-m", "--model", type=str, default="CohereLabs/tiny-aya-global")
    p.add_argument("--steering_dir", type=str, required=True, help="Folder with vector.<lang>.<tag>")
    p.add_argument("--output", type=str, required=True, help="Output directory for <src>_to_<tgt>.json")
    p.add_argument("--track", choices=["t1", "t2", "all"], default=None,
                   help="Official SemEval-2027 pair set: t1 (90), t2 (100), or all (190)")
    p.add_argument("--pairs", nargs="+", default=None, help="Explicit pairs, e.g. zh_to_mt hi_to_ru en_to_de")
    p.add_argument("--languages", nargs="+", default=None, help="All cross-pairs among these languages")
    p.add_argument("--include_self", action="store_true", help="Include src==tgt when using --languages")
    p.add_argument("--shard", type=str, default=None,
                   help="Split pairs across multiple GPUs, e.g. 0/4, 1/4, 2/4, 3/4")
    p.add_argument("--questions_dir", type=str, default=None,
                   help="Optional folder with official <lang>.txt validation files (else uses CLaS-Bench utils)")
    p.add_argument("--mode", choices=["fixed", "gap", "shutoff"], default="shutoff")
    p.add_argument("--layers", nargs="+", type=int, required=True, help="Layer indices, e.g. 6 or 2 6 10 17")
    p.add_argument("--alpha", type=float, default=10.0, help="Fixed push magnitude (mode=fixed only)")
    p.add_argument("--tau", type=float, default=1.6, help="Target margin in gap units (mode=gap|shutoff)")
    p.add_argument("--cap", type=float, default=2.0, help="Max per-token push in gap units (mode=shutoff)")
    p.add_argument("--gamma", nargs="+", type=float, default=[1.0], help="Layer gain(s): 1 float or 1 per layer")
    p.add_argument("--answer_only", action="store_true", help="Skip interior prompt tokens; steer boundary + decode")
    p.add_argument("--k", type=int, default=70, help="Questions per pair (70 = full validation set; 35 = stratified)")
    p.add_argument("--max_tokens", type=int, default=1024)
    p.add_argument("--max_model_len", type=int, default=4096)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--tensor_parallel_size", type=int, default=1)
    p.add_argument("--dtype", type=str, default="auto_gpu")
    p.add_argument("--skip_existing", action="store_true")
    args = p.parse_args()

    os.environ.setdefault("VLLM_USE_V1", "0")
    os.environ["CLAS_BENCH_K"] = str(args.k)

    pairs = parse_pairs(args)
    if not pairs:
        print("No pairs assigned to this shard. Exiting.")
        return
    needed_langs = sorted({l for pair in pairs for l in pair})
    os.makedirs(args.output, exist_ok=True)

    print(f"Running {len(pairs)} pairs (shard={args.shard or 'all'}) | loading {len(needed_langs)} centroids from {args.steering_dir}...")
    vectors = load_steering_vectors(args.steering_dir, needed_langs)

    if args.questions_dir:
        test_questions = load_questions_from_dir(args.questions_dir, sorted({s for s, _ in pairs}), k=args.k)
    else:
        from utils.utils import get_test_questions
        test_questions = get_test_questions(k=args.k)

    from vllm import LLM, SamplingParams
    dtype = pick_dtype(args.dtype)
    is_combined_residual = "aya" in args.model.lower()
    print(f"Loading {args.model} (dtype={dtype}, tp={args.tensor_parallel_size}, combined_residual={is_combined_residual})...")

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
        enforce_eager=True,
        dtype=dtype,
        enable_prefix_caching=False,
        seed=0,
    )
    tokenizer = llm.get_tokenizer()
    stop_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else None
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        repetition_penalty=1.0,
        stop_token_ids=stop_ids,
        skip_special_tokens=True,
        seed=0,
    )

    layers_tag = ",".join(map(str, args.layers))
    gamma_tag = ",".join(f"{g:g}" for g in args.gamma)
    method_str = f"{args.mode}:L{layers_tag}:a{args.alpha:g}:tau{args.tau:g}:g{gamma_tag}:cap{args.cap:g}"
    if args.answer_only:
        method_str += ":ansonly"

    for idx, (src, tgt) in enumerate(pairs, 1):
        out_file = os.path.join(args.output, f"{src}_to_{tgt}.json")
        if args.skip_existing and os.path.exists(out_file):
            print(f"[{idx}/{len(pairs)}] Skipping {src}->{tgt} (exists)")
            continue

        prompts = test_questions[src]
        messages = [[{"role": "user", "content": q}] for q in prompts]
        originals, raw_stats = apply_dynamic_steering(
            model=llm,
            c_src=vectors[src],
            c_tgt=vectors[tgt],
            layers=args.layers,
            mode=args.mode,
            alpha=args.alpha,
            tau=args.tau,
            cap=args.cap,
            gammas=args.gamma,
            answer_only=args.answer_only,
            is_combined_residual=is_combined_residual,
        )
        try:
            outputs = llm.chat(messages, sampling_params=sampling_params)
        finally:
            restore_original_forwards(llm, originals)

        stats = summarize_stats(raw_stats)
        results = [
            {
                "question_idx": i,
                "input": q,
                "output": o.outputs[0].text.strip(),
                "original_prompt": q,
            }
            for i, (q, o) in enumerate(zip(prompts, outputs))
        ]
        payload = {
            "source_language": src,
            "target_language": tgt,
            "model": args.model,
            "method": method_str,
            "track": track_for_pair(src, tgt),
            "steering_config": {
                "mode": args.mode,
                "layers": args.layers,
                "alpha": args.alpha,
                "tau": args.tau,
                "cap": args.cap,
                "gamma": args.gamma,
                "answer_only": args.answer_only,
                "k": len(results),
            },
            "steering_stats": stats,
            "results": results,
        }
        tmp_file = f"{out_file}.tmp.{os.getpid()}"
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_file, out_file)

        stat_line = " | ".join(
            f"{k}: push={v['mean_push']:.2f} ({v['mean_push_over_gap']:.2f}x gap), off={100*v['shutoff_rate']:.0f}%"
            for k, v in stats.items()
        )
        print(f"[{idx}/{len(pairs)}] {src}->{tgt} saved ({len(results)} qs) | {stat_line}", flush=True)

    print(f"Done! Saved outputs in {args.output}")


if __name__ == "__main__":
    main()
