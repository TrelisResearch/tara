"""Canonical text normalizer for Tara's Hindi / code-switch WER numbers.

Applied identically to reference and hypothesis before scoring. Two equivalent
implementations are provided; they are bit-identical on all benchmark data:
  - normalize_category: reference form ("keep only letters, marks, digits")
  - normalize_explicit:  strips an explicit punctuation/symbol list

English benchmarks use the standard Whisper English normalizer instead (see
english_normalize below).

Normalizer sensitivity: Tara's numbers are robust to the exact choice here. We also
measured a stricter Indic-aware variant (IndicNLP Devanagari normalization inserted
before lowercasing): every Tara and Sarvam benchmark moves by at most 0.02 WER, but
that variant's colon-to-visarga rule penalizes ElevenLabs Scribe-v2 by ~0.3 WER on
CommonVoice-hi (Scribe emits headline-style colons, which it converts into spurious
visargas). We therefore publish the simpler normalizer below; feel free to re-score
the published predictions under whichever normalizer suits your comparison
(see rescore_predictions.py).
"""
import re
import unicodedata

REMOVE = set("।,.?!\":;-–—“”<>/~%₹$…()[]|॥") | {"‍", "​", "�", "。"}
_TRANS = {ord(c): " " for c in REMOVE}
_APOS = ("’", "‘", "ʼ", "`", "´")


def normalize_category(text: str) -> str:
    t = re.sub(r"<\|[^|]*\|>", " ", text or "")          # 1. drop Whisper special tokens
    t = unicodedata.normalize("NFC", t)                  # 2. Unicode NFC
    for v in _APOS:                                      # 3. fold apostrophe variants -> '
        t = t.replace(v, "'")
    t = t.lower()                                        # 4. lowercase (Latin only)
    # 5. keep only letters (L), combining marks (M), digits (N), whitespace, apostrophe
    t = "".join(c if (c in " '\t\n" or unicodedata.category(c)[0] in "LMN") else " " for c in t)
    return re.sub(r"\s+", " ", t).strip()                # 6. collapse whitespace


def normalize_explicit(text: str) -> str:
    t = re.sub(r"<\|[^|]*\|>", " ", text or "")
    t = unicodedata.normalize("NFC", t)
    for v in _APOS:
        t = t.replace(v, "'")
    t = t.lower()
    t = t.translate(_TRANS)
    return re.sub(r"\s+", " ", t).strip()


normalize = normalize_category


def english_normalize(text: str) -> str:
    """Standard Whisper English normalizer (used for English benchmarks only)."""
    from whisper_normalizer.english import EnglishTextNormalizer
    return EnglishTextNormalizer()(re.sub(r"<\|[^|]*\|>", " ", text or ""))


def corpus_wer(refs, hyps, nf=normalize_category):
    """Corpus WER (%) with jiwer; references empty after normalization are skipped."""
    import jiwer
    S = N = 0
    for r, h in zip(refs, hyps):
        rn = nf(r)
        if not rn:
            continue
        hn = nf(h)
        if hn:
            o = jiwer.process_words(rn, hn)
            S += o.substitutions + o.deletions + o.insertions
        else:  # empty hypothesis: every reference word is a deletion
            S += len(rn.split())
        N += len(rn.split())
    return round(100 * S / max(1, N), 2)
