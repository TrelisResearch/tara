# Tara — Evaluation

> Watch the launch video [here](https://youtu.be/R4-p5JuaBG4). Try via API [here](https://router.trelis.com/models).

Reproducible WER evaluation for [**Trelis/tara**](https://huggingface.co/Trelis/tara), a
Hindi / mixed-code (Hinglish) speech-recognition model. This repository contains the exact
text normalizer, the exact card inference code, and the exact WER computation used for every
number on the model card — nothing else.

## Benchmarks

WER (↓), Tara vs. leading commercial Hindi ASR, all systems scored by us under one protocol
on clips ≤ 30 s with identical references.

### Vistaar Hindi

| Benchmark | **Tara** | Sarvam Saaras-v3 | ElevenLabs Scribe-v2 |
|---|--:|--:|--:|
| Kathbath (clean read) | **9.34** | 9.71 | 9.60 |
| Kathbath-hard (noisy) | 10.82 | **10.55** | 11.11 |
| MUCS | 10.79 | **9.69** | 10.93 |
| GramVaani (telephony) | **21.03** | 23.00 | 26.94 |
| IndicTTS | **9.46** | 10.38 | 13.17 |
| CommonVoice-hi | **12.51** | 12.88 | 13.44 |
| FLEURS-hi | 10.47 | **10.05** | 11.33 |
| **Mean (7 sets)** | **12.06** | 12.32 | 13.79 |
| IndicVoices-500 (control, not in mean) | 16.51 | **15.29** | 27.46 |

### Code-switching (Hinglish)

| Benchmark | **Tara** | Sarvam Saaras-v3 | ElevenLabs Scribe-v2 |
|---|--:|--:|--:|
| CoSHE-500 (conversational CS) | 14.41 | **11.25** | 12.40 |
| Code-Switch FLEURS hi-en (read CS) | 8.37 | 16.47 | **7.57** |
| Hi-accent adult (HiACC) | 12.93 | 13.16 | **12.87** |
| Hi-accent child (HiACC) | 10.69 | **10.10** | 11.66 |

### English (Whisper English normalizer)

| Benchmark | **Tara** | Sarvam | Scribe-v2 |
|---|--:|--:|--:|
| CommonVoice-en | 6.68 | 8.68 | **5.28** |
| FLEURS-en | 4.55 | 4.36 | **2.93** |

## Install

```bash
pip install -r requirements.txt
```

## Run

Named benchmark from the registry:

```bash
python evaluation.py --model_path=Trelis/tara --benchmark=kathbath
python evaluation.py --model_path=Trelis/tara --benchmark=coshe
python evaluation.py --model_path=Trelis/tara --benchmark=fleurs_en
```

Or any Hugging Face audio dataset directly:

```bash
python evaluation.py --model_path=Trelis/tara \
    --dataset=<repo> --config=<name> --split=test --language=hi
```

Flags: `--language {hi,mixedcode,en,auto,oracle}`, `--normalizer {indic,english}`,
`--device`, `--dtype {bfloat16,float16,float32}`, `--keep_long`, `--cap N`.

## Datasets

| Registry name | Dataset | Config | Split | Language mode | Normalizer |
|---|---|---|---|---|---|
| kathbath | `Trelis/vistaar-hi-kathbath-test` | – | test | hi | indic |
| kathbath_hard | `Trelis/vistaar-hi-kathbath_noisy-test` | – | test | hi | indic |
| mucs | `Trelis/vistaar-hi-mucs-test` | – | test | hi | indic |
| gramvaani | `Trelis/vistaar-hi-gramvaani-test` | – | test | hi | indic |
| indictts | `Trelis/vistaar-hi-indictts-test` | – | test | hi | indic |
| commonvoice | `Trelis/vistaar-hi-commonvoice-test` | – | test | hi | indic |
| fleurs | `Trelis/vistaar-hi-fleurs-test` | – | test | hi | indic |
| iv500 | `Trelis/indicvoices-500-hi-eval` | – | eval | hi | indic |
| coshe | `Trelis/coshe-500-internal-30s-eval` | – | eval | oracle | indic |
| cs_fleurs | `Trelis/cs-fleurs-hineng-read-test` | – | test | mixedcode | indic |
| hiacc_adult | `Trelis/hiacc-adult-test-eval` | – | adult_test | hi | indic |
| hiacc_child | `Trelis/hiacc-child-test-eval` | – | child_test | hi | indic |
| commonvoice_en | `fsicoli/common_voice_17_0` | en | test | en | english |
| fleurs_en | `google/fleurs` | en_us | test | en | english |

The Hindi and code-switch sets are hosted on the Hugging Face Hub under the Trelis
organization; the English sets use public Common Voice and FLEURS. The Vistaar sets derive
from the AI4Bharat Vistaar benchmark; IndicVoices-500 is a 500-sample control from the
IndicVoices Hindi validation split.

## Per-utterance predictions

[`predictions/`](predictions/) contains Tara's raw per-utterance hypotheses for the 7 Vistaar
sets and IndicVoices-500, aligned to dataset row order (row *i* = *i*-th row of the benchmark
dataset), each with the reference and clip duration. This lets you recompute WER under any
normalizer of your choice, or inspect individual errors, without re-decoding:

```bash
python rescore_predictions.py                     # reproduce the card numbers
python rescore_predictions.py --normalizer=custom # plug in your own (edit MY_NORMALIZER)
```

## Normalizer

All Hindi and code-switch numbers use `normalizer.py`: Unicode NFC, lowercasing, and removal
of punctuation and symbols (`। , . ? ! " : ; - – — “ ” ( ) [ ] < > / ~ % ₹ $ …`) plus invisible
formatting characters and the Unicode replacement character. Apostrophes are kept; nukta and all
vowel/nasal marks are preserved (so ड and ड़ stay distinct and nukta confusions count as errors).
Two equivalent implementations are provided and are bit-identical on all benchmark data. English
numbers use the standard Whisper English normalizer.

**Normalizer sensitivity.** Tara's numbers are robust to the exact normalizer choice: under a
stricter Indic-aware variant (IndicNLP Devanagari normalization added), every Tara and Sarvam
number moves by at most 0.02 WER. That variant does, however, penalize Scribe-v2 by ~0.3 WER on
CommonVoice-hi (its colon-to-visarga rule turns Scribe's headline-style colons into spurious
visargas), which is why we publish the simpler normalizer. Re-score the predictions under
whichever normalizer suits your comparison.

## Notes

- Decoding is greedy and deterministic; re-runs across hardware/precision agree to within 0.1 WER.
- `coshe` uses per-clip oracle language routing (Devanagari→hi, Latin→en, both→hi+mixedcode).
- `--language auto` lets the model predict the language (no forced token).
- Whisper's decoder is capped at 448 positions; `max_new_tokens` is sized accordingly.

## License

Apache 2.0.
