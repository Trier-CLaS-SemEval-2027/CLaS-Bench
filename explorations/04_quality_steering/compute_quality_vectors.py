#!/usr/bin/env python3
"""Run CLaS-Bench/identification/diffmean.py unchanged on good/bad token files.

The only change is a shorter context (QUALITY_MAX_MODEL_LEN, default 512): diffmean.py cuts the tokens
into rows of max_model_len and drops the remainder, so a ~100k-token FLORES set with the model's
default (long) context could give zero rows.

Usage (from this folder, so data_quality_tinyaya/ stays here):
    python compute_quality_vectors.py -m CohereLabs/tiny-aya-global -l sw_good -s "quality_tinyaya tinyaya"
reads  data_quality_tinyaya/culturax_sw_good.pt
writes data_quality_tinyaya/vector.sw_good.tinyaya
"""
import functools
import os
import runpy
import sys

os.environ.setdefault("VLLM_USE_V1", "0")  # in-process layers, needed for the forward hooks
import vllm

vllm.LLM = functools.partial(vllm.LLM, max_model_len=int(os.environ.get("QUALITY_MAX_MODEL_LEN", 512)))

script = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../CLaS-Bench/identification/diffmean.py"))
sys.argv = [script] + sys.argv[1:]
runpy.run_path(script, run_name="__main__")
