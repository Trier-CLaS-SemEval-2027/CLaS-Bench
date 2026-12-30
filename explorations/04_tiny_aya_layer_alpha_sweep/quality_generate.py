#!/usr/bin/env python3
"""DiffMean language steering + a quality vector, without editing CLaS-Bench/2-diffmean_generate.py.

    steer = unit(c_tgt - c_src) + beta * unit(c_good_tgt - c_bad_tgt)

The original hook still normalizes `steer` and multiplies by --steering_strength, so beta only
changes the direction mix. beta=0 reproduces the plain DiffMean baseline; on diagonal pairs
(src == tgt) the language part is zero, so only the quality push is applied.

Takes every 2-diffmean_generate.py argument, plus:
    --quality_dir   folder with vector.<lang>_good.<tag> / vector.<lang>_bad.<tag> (from compute_quality_vectors.py)
    --quality_beta  weight of the quality direction (default 0.5)
Run with the CLaS-Bench/ folder as the working directory, as the original script expects.
"""
import argparse
import importlib.util
import os
import sys

import torch

CLAS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../CLaS-Bench"))
sys.path.insert(0, CLAS_DIR)  # the original imports utils.utils
_spec = importlib.util.spec_from_file_location("diffmean_generate", os.path.join(CLAS_DIR, "2-diffmean_generate.py"))
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

_p = argparse.ArgumentParser(add_help=False)
_p.add_argument("--quality_dir", required=True)
_p.add_argument("--quality_beta", type=float, default=0.5)
qargs, _rest = _p.parse_known_args()
sys.argv = [sys.argv[0]] + _rest  # the original parser must not see our two flags
_l = argparse.ArgumentParser(add_help=False)
_l.add_argument("--languages", nargs="+", default=[])
qargs.languages = _l.parse_known_args(_rest)[0].languages


def unit(x):
    return x / (x.norm(dim=-1, keepdim=True) + 1e-8)


_quality = {}


def quality(lang):
    """unit(c_good - c_bad) per layer, [num_layers, hidden]. Same file naming as load_steering_vectors."""
    if lang not in _quality:
        tag = os.path.basename(os.path.normpath(qargs.quality_dir)).split("_")[-1]
        load = lambda side: torch.load(
            os.path.join(qargs.quality_dir, f"vector.{lang}_{side}.{tag}"), map_location="cpu"
        )["steering_vectors"]
        _quality[lang] = unit(load("good") - load("bad"))
    return _quality[lang]


_current = {}
_orig_run, _orig_apply = gen.run_steering_experiment, gen.apply_steering


def run_steering_experiment(model, sampling_params, test_questions, source_lang, target_lang, *a, **kw):
    _current["target"] = target_lang
    return _orig_run(model, sampling_params, test_questions, source_lang, target_lang, *a, **kw)


def apply_steering(model, steering_diff, steering_strength, layer_range=None):
    steering_diff = unit(steering_diff) + qargs.quality_beta * quality(_current["target"])
    if not steering_diff.any():
        # src == tgt with beta=0: nothing to add. The original hook would compute 0/(0+1e-8), and in
        # float16 1e-8 rounds to 0 -> NaN in the hidden states -> empty answers. Run unsteered instead.
        print("  zero steering vector (same language, beta=0): running unsteered")
        return []  # restore_original_forwards() then has nothing to undo
    return _orig_apply(model, steering_diff, steering_strength, layer_range)


# main() looks both names up in the module at call time, so swapping them is enough.
gen.run_steering_experiment = run_steering_experiment
gen.apply_steering = apply_steering

if __name__ == "__main__":
    for lang in qargs.languages:  # fail before the model loads if a quality vector is missing
        quality(lang)
    print(f"Quality steering: beta={qargs.quality_beta}, vectors from {qargs.quality_dir}")
    gen.main()
