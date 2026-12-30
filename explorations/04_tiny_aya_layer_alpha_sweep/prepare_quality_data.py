#!/usr/bin/env python3
"""Good/bad text for quality steering.

    flores    export human FLORES+ sentences (dev + devtest) to a CSV that backtranslate_nib.py accepts
    tokenize  turn backtranslate_nib.py's output into culturax_<lang>_good.pt / _bad.pt for diffmean.py

Example:
    python prepare_quality_data.py flores   --lang sw --out pairs/flores_sw.csv
    python <steering-synth-gen>/create_contrast_data/backtranslate_nib.py \
        --source_csv pairs/flores_sw.csv --target_csv pairs/bt_sw.csv --src_lang swh_Latn --token_corruption_prob 0.01
    python prepare_quality_data.py tokenize --lang sw --bt_csv pairs/bt_sw.csv --out_dir data_quality_tinyaya
"""
import argparse
import json
import os

# 2-letter code -> (FLORES+ config on Hugging Face, NLLB code for backtranslate_nib.py --src_lang)
LANGS = {
    "en": ("eng_Latn", "eng_Latn"),
    "es": ("spa_Latn", "spa_Latn"),
    "zh": ("cmn_Hans", "zho_Hans"),
    "ru": ("rus_Cyrl", "rus_Cyrl"),
    "mt": ("mlt_Latn", "mlt_Latn"),
    "sw": ("swh_Latn", "swh_Latn"),
    "th": ("tha_Thai", "tha_Thai"),
    "el": ("ell_Grek", "ell_Grek"),
}


def export_flores(lang, out, max_sentences=0):
    import pandas as pd
    from datasets import load_dataset

    config = LANGS[lang][0]
    texts = []
    for split in ("dev", "devtest"):  # openlanguagedata/flores_plus is gated: accept its terms on HF first
        texts += load_dataset("openlanguagedata/flores_plus", config, split=split)["text"]
    if max_sentences:
        texts = texts[:max_sentences]
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    pd.DataFrame({"text": texts, "gem_id": range(len(texts))}).to_csv(out, index=False)
    print(f"{lang}: {len(texts)} sentences -> {out}   (next: --src_lang {LANGS[lang][1]})")


def tokenize(lang, bt_csv, out_dir, model):
    import pandas as pd
    import torch
    from transformers import AutoTokenizer

    df = pd.read_csv(bt_csv).dropna(subset=["original_text", "backtranslated_text"])
    keep = df.original_text.str.strip().ne("") & df.backtranslated_text.str.strip().ne("")
    df = df[keep]
    assert len(df) > 0, f"no usable pairs in {bt_csv}"

    tok = AutoTokenizer.from_pretrained(model, use_fast=True)
    os.makedirs(out_dir, exist_ok=True)
    for side, col in (("good", "original_text"), ("bad", "backtranslated_text")):
        ids = tok.encode("\n".join(df[col]), add_special_tokens=False)
        torch.save(torch.LongTensor(ids), os.path.join(out_dir, f"culturax_{lang}_{side}.pt"))
        print(f"{lang}_{side}: {len(df)} sentences, {len(ids):,} tokens")
    with open(os.path.join(out_dir, f"pairs_{lang}.json"), "w", encoding="utf-8") as f:  # human-readable record
        json.dump({"good": df.original_text.tolist(), "bad": df.backtranslated_text.tolist()}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("flores")
    f.add_argument("--lang", required=True, choices=LANGS)
    f.add_argument("--out", required=True)
    f.add_argument("--max_sentences", type=int, default=0, help="0 = all (~2000)")
    t = sub.add_parser("tokenize")
    t.add_argument("--lang", required=True, choices=LANGS)
    t.add_argument("--bt_csv", required=True)
    t.add_argument("--out_dir", default="data_quality_tinyaya")
    t.add_argument("--model", default="CohereLabs/tiny-aya-global")
    a = ap.parse_args()
    if a.cmd == "flores":
        export_flores(a.lang, a.out, a.max_sentences)
    else:
        tokenize(a.lang, a.bt_csv, a.out_dir, a.model)
