"""Reproducible WER evaluation for Trelis/tara.

Inference is verbatim the model card's Usage code: per-clip feature extraction, an
explicit forced decoder prefix, greedy decoding. WER uses the canonical normalizer
(normalizer.py). Clips longer than 30 s are dropped by default (the model card
convention; pass --keep_long to disable).

Run a named benchmark from the registry:
  python evaluation.py --model_path=Trelis/tara --benchmark=kathbath
  python evaluation.py --model_path=Trelis/tara --benchmark=coshe

Or point at any Hugging Face audio dataset directly:
  python evaluation.py --model_path=Trelis/tara \
      --dataset=<repo> --config=<name> --split=test --language=hi

languages: hi | mixedcode | en | auto | oracle   (see benchmarks.py)
"""
import argparse

import numpy as np
import torch
from datasets import Audio, load_dataset
from transformers import WhisperForConditionalGeneration, WhisperProcessor

import normalizer as N
from benchmarks import BENCHMARKS

TEXT_CANDIDATES = ("text", "transcription", "sentence", "transcript", "raw_transcription")


def pick_text(row, forced=None):
    if forced:
        return str(row.get(forced) or "")
    for c in TEXT_CANDIDATES:
        if c in row and row[c]:
            return str(row[c])
    return ""


def token_ids(tk):
    names = ("<|startoftranscript|>", "<|hi|>", "<|en|>", "<|mixedcode|>", "<|transcribe|>", "<|notimestamps|>")
    return {n: tk.convert_tokens_to_ids(n) for n in names}


def fixed_prefix(ids, language):
    sot, hi, en, mc, trn, nts = (ids["<|startoftranscript|>"], ids["<|hi|>"], ids["<|en|>"],
                                 ids["<|mixedcode|>"], ids["<|transcribe|>"], ids["<|notimestamps|>"])
    return {
        "hi": [sot, hi, trn, nts],
        "mixedcode": [sot, hi, mc, trn, nts],
        "en": [sot, en, trn, nts],
        "auto": [sot],
    }[language]


def oracle_prefix(ids, ref):
    """Per-clip route from reference script: Devanagari->hi, Latin->en, both->hi+mixedcode."""
    has_dev = any("ऀ" <= c <= "ॿ" for c in ref)
    has_lat = any(("a" <= c.lower() <= "z") for c in ref)
    sot, hi, en, mc, trn, nts = (ids["<|startoftranscript|>"], ids["<|hi|>"], ids["<|en|>"],
                                 ids["<|mixedcode|>"], ids["<|transcribe|>"], ids["<|notimestamps|>"])
    if has_dev and has_lat:
        return [sot, hi, mc, trn, nts]
    if has_lat and not has_dev:
        return [sot, en, trn, nts]
    return [sot, hi, trn, nts]


def decode(model, processor, ids, audio, prefix, device, dtype):
    feats = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(device, dtype)
    di = torch.tensor([prefix], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model.generate(input_features=feats, decoder_input_ids=di, max_new_tokens=448 - len(prefix))
    return processor.tokenizer.decode(out[0], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="Trelis/tara")
    ap.add_argument("--benchmark", default=None, help="named entry from benchmarks.py")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default=None)
    ap.add_argument("--text_column", default=None)
    ap.add_argument("--language", default=None, choices=["hi", "mixedcode", "en", "auto", "oracle"])
    ap.add_argument("--normalizer", default=None, choices=["indic", "english"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--keep_long", action="store_true", help="do not drop clips > 30 s")
    ap.add_argument("--cap", type=int, default=None, help="evaluate only the first N clips (0 = no cap)")
    args = ap.parse_args()

    if args.benchmark:
        if args.benchmark not in BENCHMARKS:
            raise SystemExit(f"unknown benchmark; choose from {list(BENCHMARKS)}")
        b = BENCHMARKS[args.benchmark]
        # registry supplies defaults; explicit flags win
        args.dataset = args.dataset or b["dataset"]
        args.config = args.config or b["config"]
        args.split = args.split or b["split"]
        args.text_column = args.text_column or b["text"]
        args.language = args.language or b["language"]
        args.normalizer = args.normalizer or b["normalizer"]
        if args.cap is None:
            args.cap = b.get("cap", 0)
    if not args.dataset:
        raise SystemExit("pass --benchmark=<name> or --dataset=<repo>")
    args.split = args.split or "test"
    args.language = args.language or "hi"
    args.normalizer = args.normalizer or "indic"
    args.cap = args.cap or 0

    nf = N.english_normalize if args.normalizer == "english" else N.normalize_category
    dtype = getattr(torch, args.dtype)
    processor = WhisperProcessor.from_pretrained(args.model_path)
    model = WhisperForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=dtype).to(args.device).eval()
    model.generation_config.forced_decoder_ids = None
    model.generation_config.task = None
    model.generation_config.language = None
    ids = token_ids(processor.tokenizer)

    ds = load_dataset(args.dataset, args.config, split=args.split)
    ds = ds.cast_column("audio", Audio(sampling_rate=16000))

    refs, hyps, dropped = [], [], 0
    for row in ds:
        if args.cap and len(refs) >= args.cap:
            break
        audio = np.asarray(row["audio"]["array"], dtype=np.float32)
        if not args.keep_long and len(audio) / 16000 > 30.0:
            dropped += 1
            continue
        ref = pick_text(row, args.text_column)
        prefix = oracle_prefix(ids, ref) if args.language == "oracle" else fixed_prefix(ids, args.language)
        refs.append(ref)
        hyps.append(decode(model, processor, ids, audio, prefix, args.device, dtype))
        if len(refs) % 100 == 0:
            print(f"  {len(refs)} decoded | running WER={N.corpus_wer(refs, hyps, nf):.2f}", flush=True)

    wer = N.corpus_wer(refs, hyps, nf)
    name = args.benchmark or args.dataset
    print(f"\n{args.model_path} on {name} [{args.split}] language={args.language} normalizer={args.normalizer}")
    print(f"  clips scored: {len(refs)} | dropped >30s: {dropped}")
    print(f"  corpus WER: {wer}")


if __name__ == "__main__":
    main()
