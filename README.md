# Tara — Evaluation

> Watch the launch video [here](https://youtu.be/R4-p5JuaBG4). Use Tara via the hosted [Trelis Speech API](https://trelis.com/tara/) (sync and async batch transcription; sign in at [console.trelis.com](https://console.trelis.com)).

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

Scored on the first 300 clips of each test split (the registry sets `cap=300`; pass
`--cap 0` at your own compute budget to run the full splits).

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

| Registry name | Dataset | Split | Language mode | Source & license |
|---|---|---|---|---|
| kathbath | `Trelis/vistaar-hi-kathbath-test` | test | hi | [AI4Bharat Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath) (IndicSUPERB) via [Vistaar](https://github.com/AI4Bharat/vistaar) — CC0-1.0 |
| kathbath_hard | `Trelis/vistaar-hi-kathbath_noisy-test` | test | hi | AI4Bharat Kathbath-hard (IndicSUPERB) via [Vistaar](https://github.com/AI4Bharat/vistaar) — CC0-1.0 |
| mucs | `Trelis/vistaar-hi-mucs-test` | test | hi | [MUCS 2021, OpenSLR-104](https://www.openslr.org/104/) via [Vistaar](https://github.com/AI4Bharat/vistaar) — CC-BY-SA-4.0 |
| gramvaani | `Trelis/vistaar-hi-gramvaani-test` | test | hi | [Gram Vaani ASR 2022, OpenSLR-118](https://www.openslr.org/118/) via [Vistaar](https://github.com/AI4Bharat/vistaar) — academic use; commercial by permission |
| indictts | `Trelis/vistaar-hi-indictts-test` | test | hi | [IndicTTS, IIT Madras](https://www.iitm.ac.in/donlab/indictts/database) via [Vistaar](https://github.com/AI4Bharat/vistaar) — IITM license |
| commonvoice | `Trelis/vistaar-hi-commonvoice-test` | test | hi | [Mozilla Common Voice](https://commonvoice.mozilla.org/) via [Vistaar](https://github.com/AI4Bharat/vistaar) — CC0-1.0 |
| fleurs | `Trelis/vistaar-hi-fleurs-test` | test | hi | [google/fleurs](https://huggingface.co/datasets/google/fleurs) via [Vistaar](https://github.com/AI4Bharat/vistaar) — CC-BY-4.0 |
| iv500 | `Trelis/indicvoices-500-hi-eval` | eval | hi | [AI4Bharat IndicVoices](https://huggingface.co/datasets/ai4bharat/indicvoices) — CC-BY-4.0 |
| coshe | `Trelis/CoSHE-500` | eval | oracle | [soketlabs/CoSHE-Eval](https://huggingface.co/datasets/soketlabs/CoSHE-Eval) — CC-BY-NC-4.0 |
| cs_fleurs | `Trelis/cs-fleurs-hineng-read-test` | test | mixedcode | [CS-FLEURS](https://huggingface.co/datasets/byan/cs-fleurs) — CC-BY-NC-4.0 |
| hiacc_adult | `Trelis/hiacc-adult-test-eval` | adult_test | hi | [HiACC, Zenodo](https://zenodo.org/records/15551669) — CC-BY-4.0 |
| hiacc_child | `Trelis/hiacc-child-test-eval` | child_test | hi | HiACC (children), Zenodo — CC-BY-4.0 |
| commonvoice_en | `fsicoli/common_voice_17_0` (en) | test | en | Mozilla Common Voice — CC0-1.0 |
| fleurs_en | `google/fleurs` (en_us) | test | en | google/fleurs — CC-BY-4.0 |

The Hindi and code-switch sets are hosted on the Hugging Face Hub under the Trelis
organization; each mirror's dataset card carries its upstream source and license. The seven
Vistaar sets are staged unmodified from AI4Bharat's official Vistaar benchmark archive
(`https://indicwhisper.objectstore.e2enetworks.net/vistaar_benchmarks/<set>.zip`, as
distributed by the [Vistaar](https://github.com/AI4Bharat/vistaar) repository), so they are
the exact test clips used by the IndicWhisper/Vistaar paper and by anyone benchmarking
against it. Note these are the official *test* splits, which differ from the `train`/`valid`
splits published in the corresponding `ai4bharat/*` Hugging Face repos (e.g. Kathbath Hindi
test is 1,929 clips; the HF repo's valid split is a different, larger set).
IndicVoices-500 is a 500-sample control from the IndicVoices Hindi validation split.

## Attribution

- We thank [Gram Vaani](https://gramvaani.org) for permission to use the
  [Gram Vaani ASR Challenge 2022 Corpus](https://www.openslr.org/118/).
- Kathbath / IndicVoices: [AI4Bharat](https://ai4bharat.iitm.ac.in/) (IndicSUPERB, Javed et al.
  AAAI 2023; IndicVoices). Benchmark selection follows AI4Bharat
  [Vistaar](https://github.com/AI4Bharat/vistaar) (Bhogale et al.).
- MUCS 2021: Diwan et al., Interspeech 2021 ([OpenSLR-104](https://www.openslr.org/104/)).
- IndicTTS: DON Lab, IIT Madras.
- Common Voice: Mozilla Foundation. FLEURS: Conneau et al. (Google).
- CoSHE: Soket Labs ([soketlabs/CoSHE-Eval](https://huggingface.co/datasets/soketlabs/CoSHE-Eval)).
- CS-FLEURS: Yan et al. ([byan/cs-fleurs](https://huggingface.co/datasets/byan/cs-fleurs)).
- HiACC: Shruti Singh, [Zenodo record 15551669](https://zenodo.org/records/15551669).

## Per-utterance predictions

[`predictions/`](predictions/) contains raw per-utterance hypotheses for the 7 Vistaar
sets and IndicVoices-500, aligned to dataset row order (row *i* = *i*-th row of the benchmark
dataset). Each file holds `refs` (reference transcripts), `hyps` (model output), `durs`
(clip durations in seconds), plus `model`/`bench`/`beams` metadata. This lets you recompute WER under any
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

The evaluation **code** in this repository (`evaluation.py`, `normalizer.py`, `benchmarks.py`,
`rescore_predictions.py`) is Apache 2.0.

Everything under [`predictions/`](predictions/) is **data, not code, and is not covered by the
Apache license**:

- Reference transcripts remain under the licenses of their source corpora — Kathbath, MUCS,
  GramVaani, and IndicTTS via the AI4Bharat [Vistaar](https://github.com/AI4Bharat/vistaar)
  benchmark, Mozilla Common Voice (CC0), Google FLEURS (CC-BY-4.0), and AI4Bharat IndicVoices
  (CC-BY-4.0).
- Model hypotheses are provided for benchmarking and error analysis only. Outputs from
  proprietary systems (e.g. commercial ASR APIs) remain subject to those providers' terms;
  Tara's own outputs follow the [Trelis/tara](https://huggingface.co/Trelis/tara) model license.

The evaluation datasets on the Hugging Face Hub carry their own licenses as stated on each
dataset card.
