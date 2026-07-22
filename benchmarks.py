"""Benchmark registry for Tara evaluation.

Each entry: dataset slug, config, split, reference text column (None = auto-detect),
decode language mode, and which normalizer to score with.

language modes:
  hi        force [sot, <|hi|>, transcribe, notimestamps]
  mixedcode force [sot, <|hi|>, <|mixedcode|>, transcribe, notimestamps]
  en        force [sot, <|en|>, transcribe, notimestamps]
  auto      force [sot] only (model predicts language)
  oracle    per-clip route from the reference script:
              Devanagari only -> hi ; Latin only -> en ; both -> hi+mixedcode
"""

BENCHMARKS = {
    # --- Vistaar Hindi (7 sets), scored with the Indic normalizer ---
    "kathbath":       dict(dataset="Trelis/vistaar-hi-kathbath-test",       config=None, split="test", text=None, language="hi",  normalizer="indic", group="vistaar"),
    "kathbath_hard":  dict(dataset="Trelis/vistaar-hi-kathbath_noisy-test", config=None, split="test", text=None, language="hi",  normalizer="indic", group="vistaar"),
    "mucs":           dict(dataset="Trelis/vistaar-hi-mucs-test",           config=None, split="test", text=None, language="hi",  normalizer="indic", group="vistaar"),
    "gramvaani":      dict(dataset="Trelis/vistaar-hi-gramvaani-test",      config=None, split="test", text=None, language="hi",  normalizer="indic", group="vistaar"),
    "indictts":       dict(dataset="Trelis/vistaar-hi-indictts-test",       config=None, split="test", text=None, language="hi",  normalizer="indic", group="vistaar"),
    "commonvoice":    dict(dataset="Trelis/vistaar-hi-commonvoice-test",    config=None, split="test", text=None, language="hi",  normalizer="indic", group="vistaar"),
    "fleurs":         dict(dataset="Trelis/vistaar-hi-fleurs-test",         config=None, split="test", text=None, language="hi",  normalizer="indic", group="vistaar"),

    # --- IndicVoices spontaneous-speech control (not part of the Vistaar mean) ---
    "iv500":          dict(dataset="Trelis/indicvoices-500-hi-eval",        config=None, split="eval", text=None, language="hi",  normalizer="indic", group="control"),

    # --- Code-switch / mixed-code, scored with the Indic normalizer ---
    "coshe":          dict(dataset="Trelis/CoSHE-500",                      config=None, split="eval",       text=None, language="oracle",    normalizer="indic", group="mixedcode"),
    "cs_fleurs":      dict(dataset="Trelis/cs-fleurs-hineng-read-test",     config=None, split="test",       text=None, language="mixedcode", normalizer="indic", group="mixedcode"),
    "hiacc_adult":    dict(dataset="Trelis/hiacc-adult-test-eval",          config=None, split="adult_test", text=None, language="hi",        normalizer="indic", group="mixedcode"),
    "hiacc_child":    dict(dataset="Trelis/hiacc-child-test-eval",          config=None, split="child_test", text=None, language="hi",        normalizer="indic", group="mixedcode"),

    # --- English, scored with the Whisper English normalizer (public sources) ---
    "commonvoice_en": dict(dataset="fsicoli/common_voice_17_0",             config="en",    split="test", text="sentence",      language="en", normalizer="english", group="english", cap=300),
    "fleurs_en":      dict(dataset="google/fleurs",                         config="en_us", split="test", text="transcription", language="en", normalizer="english", group="english", cap=300),
}
