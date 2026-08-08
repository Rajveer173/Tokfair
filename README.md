# tokfair

**Measuring — and diagnosing the cause of — the tokenization tax on Indian languages.**

Saying the same thing costs a Hindi speaker up to **6.6× more tokens** than an
English speaker, a Kannada speaker **14.6×**, and a Tamil speaker **15.0×**.
That is a direct multiplier on API cost and latency, and a divisor on usable
context window, for roughly a billion people.

That much is folklore. This project does three things folklore does not:

1. **Measures it defensibly**, on parallel text, with confidence intervals.
2. **Explains it mechanistically** — separating "the vocabulary lacks your
   language" from "the pre-tokenizer *forbids* your language", which are
   different problems with different fixes.
3. **Proves the mechanism causally**, with a controlled experiment where one
   character of a regex is the only thing that varies.

> **Status:** results below are on OPUS-100 (English↔X parallel, ungated).
> FLORES-200 is n-way parallel and preferred, but is gated on the Hub; the loader
> is written and switches over automatically once access is granted. Cross-language
> comparisons are only reported where the corpus supports them — see
> [Method](#method-why-most-versions-of-this-claim-are-unreliable).

---

## The headline

Tokens spent per token of equivalent English, on parallel text (OPUS-100 test,
≤400 segments/language, 95% bootstrap CIs over segments):

| Tokenizer | Vocab | Hindi | Mean across 7 Indic languages |
|---|---:|---:|---:|
| **IndicBERT v2** | 250k | **1.14** | 1.64 |
| **BLOOM** | 251k | 1.28 | 1.99 |
| **Sarvam-1** | **68k** | 1.28 | 2.20 |
| NLLB-200 | 256k | 1.20 | 2.20 |
| mT5 | 250k | 1.57 | 2.64 |
| **GPT-4o** | 200k | 1.54 | 2.77 |
| Gemma 2 | 256k | 1.77 | 3.88 |
| Qwen 2.5 | 152k | 4.14 | 8.60 |
| **Llama 3** | 128k | 2.37 | **9.50** |
| Mistral 7B | 32k | 4.27 | 10.08 |
| **GPT-4** | 100k | 4.39 | 10.22 |
| Llama 2 | 32k | 4.34 | 11.31 |
| DeepSeek-V2 | 100k | 5.58 | 13.07 |
| **GPT-2** | 50k | 6.55 | 16.88 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/parity-dark.png">
  <img alt="Parity heatmap: tokens spent per token of equivalent English, 14 tokenizers x 14 languages" src="docs/figures/parity-light.png">
</picture>


Three things fall out immediately:

- **Vocabulary size does not predict the outcome.** Sarvam-1 beats Gemma 2 on
  Indic fertility with **a quarter of the vocabulary**. Allocation beats scale.
- **Llama 3 is not one story.** Hindi is 2.5 tokens/word but Malayalam is 14.0
  and Kannada 14.9. It substantially improved Devanagari while leaving Dravidian
  scripts roughly where Llama 2 left them.
- **GPT-4 → GPT-4o is the largest single-generation improvement** in the table,
  from 4.39 to 1.54 on Hindi. The reason is not vocabulary size. See below.

---

## The mechanism

Before BPE merges anything, a **pre-tokenizer** splits text into chunks, and
**merges can never cross a chunk boundary**. Whatever the pre-tokenizer emits is
therefore a hard *floor* on token count that no vocabulary, at any size, can go
below.

Most byte-level BPE tokenizers grab word runs with `\p{L}+`. Unicode combining
marks are category **M**, not L. In an abugida this is fatal — `विशाल` is
व(Lo) ि(Mc) श(Lo) ा(Mc) ल(Lo):

```
GPT-2    \p{L}++                       →  ['व', 'ि', 'श', 'ा', 'ल']    5 chunks
GPT-4    [^\r\n\p{L}\p{N}]?+\p{L}++    →  ['व', 'िश', 'ाल']            3 chunks
GPT-4o   …\p{M}…                       →  ['विशाल']                    1 chunk
```

Every matra is severed from its consonant **before BPE runs**. GPT-4's optional
leading non-letter lets exactly one mark reattach — an incidental half-fix.
GPT-4o's regex admits `\p{M}` and keeps the word whole. **That is the GPT-4o
improvement**, not the vocabulary.

Who has the ceiling, measured behaviourally by pre-tokenizing probe words in four
scripts:

| Has the ceiling | No ceiling |
|---|---|
| GPT-2, GPT-4, **Llama 3**, **Qwen 2.5** | GPT-4o, BLOOM, DeepSeek, Gemma 2, mT5, NLLB, IndicBERT, Sarvam-1, Llama 2, Mistral |

Llama 3 and Qwen 2.5 shipped in 2024 with 128k and 152k vocabularies **and the
mark-severing regex**. Their vocabulary budget is structurally prevented from
helping.

### The floor is real

Across 112 (tokenizer × language) cells, measured fertility fell below the
predicted floor **zero times**. On Hindi, Llama 3's floor is 2.26 and its measured
fertility is 2.54 — **81% of its excess cost is the regex**, not the vocabulary.

That yields the decomposition this project is really about:

```
excess cost  =  structural (pre-tokenizer)  +  vocabulary
```

| Tokenizer | Hindi floor | Hindi fertility | structural | vocabulary | verdict |
|---|---:|---:|---:|---:|---|
| Llama 3 | 2.26 | 2.54 | 1.26 | 0.29 | **81% regex** |
| GPT-4 | 2.26 | 4.71 | 1.26 | 2.46 | both |
| Qwen 2.5 | 2.26 | 4.45 | 1.26 | 2.20 | both |
| GPT-2 | 2.87 | 7.09 | 1.87 | 4.22 | both |
| Llama 2 | 0.05 | 5.24 | 0.00 | 4.24 | 100% vocabulary |
| DeepSeek | 1.00 | 6.06 | 0.00 | 5.06 | 100% vocabulary |
| IndicBERT | 1.00 | 1.22 | 0.00 | 0.22 | near-optimal |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/decomposition-dark.png">
  <img alt="Excess Hindi token cost per tokenizer, split into pre-tokenizer and vocabulary causes" src="docs/figures/decomposition-light.png">
</picture>

Llama 2 and Llama 3 look similar in a benchmark and need **opposite** fixes.
A fertility table alone cannot tell you that.

**Estimated saving from the regex change alone, zero vocabulary change:**
GPT-2 −23.8%, GPT-4 −23.4%, Llama 3 −25.2%, Qwen 2.5 −27.9% mean Indic tokens.

---

## Method: why most versions of this claim are unreliable

**Parallel text only.** Comparing a Hindi news dump against an English news dump
measures whichever corpus happens to be wordier. Every number here is computed on
translations of the *same* sentences, so semantic content is constant by
construction and the difference is attributable to the tokenizer.

**Ratio of sums, never mean of ratios.** Corpus fertility is
`sum(tokens)/sum(words)`. Averaging per-sentence ratios weights a four-word
sentence like a forty-word one, and short segments are both noisier and
systematically higher. The ratio of sums is what a user's bill reflects.

**Bootstrap CIs resampling *segments*, paired.** The segment is the unit of
independent sampling; resampling tokens would treat one sentence as 40
independent draws and produce intervals several times too narrow. Paired
quantities resample both languages on shared segment ids, since Hindi and English
measured on the same sentence are correlated.

**Character counts, not byte counts, for headline claims.** UTF-8 spends 1 byte
per ASCII character and 3 per Devanagari character. Any "bytes per token" table
flatters Indic tokenizers ~3× for reasons unrelated to the tokenizer. Byte
metrics are reported for reconciliation only, always beside `utf8_bytes_per_char`.

**Lossiness measured, not assumed.** A tokenizer that maps a script to `<unk>`
scores *beautifully* on fertility while being useless. Reconstruction loss is
measured as the fraction of input characters that fail to survive
encode-then-decode — directionally, so a decoder that *adds* markers (IndicBERT
emits WordPiece `##`) is not scored as loss, while a normaliser that *deletes*
characters (NLLB drops `“` and `–`) is.

**Corpus filtering is reported, never silent.** Web Indic corpora are full of
English and Latin-script transliteration. Segments below 90% script purity are
rejected, and per-language keep rates ship in every run manifest — a language
with a 34% keep rate is itself a finding.

---

## Experiment A — the controlled test

Two tokenizers. **Byte-identical training data in identical order, same
algorithm, same vocabulary size, same seed.** The only difference is whether the
pre-tokenizer word class is `\p{L}+` or `[\p{L}\p{M}]+`.

A unit test asserts the two `TrainSpec`s differ in exactly one field, and that
the two patterns differ by exactly that substring — so the experiment cannot
silently stop being controlled.

**32k vocab, 80 MB, 12 languages. Both verified lossless.**

| Language | `\p{L}+` | `[\p{L}\p{M}]+` | change |
|---|---:|---:|---:|
| Tamil | 4.57 | 3.06 | **−33.0%** |
| Telugu | 3.83 | 2.68 | −30.0% |
| Marathi | 3.14 | 2.24 | −28.6% |
| Bengali | 3.07 | 2.24 | −27.2% |
| Kannada | 4.30 | 3.13 | −27.2% |
| Hindi | 2.47 | 1.81 | −26.7% |
| Malayalam | 4.49 | 3.47 | −22.8% |
| **Indic mean** | **3.70** | **2.66** | **−28.0%** |
| English | 1.54 | 1.68 | +9.3% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/experiment-dark.png">
  <img alt="Dumbbell chart: fertility before and after adding p{M} to the pre-tokenizer word class" src="docs/figures/experiment-light.png">
</picture>

One character of regex buys a **28% token reduction across seven Indic
languages**, for a 9.3% English cost. The English regression is real and is the
honest trade: letting Indic words stay whole means they consume merges English
would otherwise take.

## Experiment B — is a bigger vocabulary the answer?

Mark-aware regex held constant; only the budget changes.

| Vocab | English | Indic mean |
|---|---:|---:|
| 8k | 2.14 | 3.43 |
| 16k | 1.91 | 3.01 |
| 32k | 1.68 | 2.66 |
| 64k | 1.53 | 2.36 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/vocab_sweep-dark.png">
  <img alt="Fertility against vocabulary size under a mark-aware pre-tokenizer" src="docs/figures/vocab_sweep-light.png">
</picture>

**The sharpest result in the project:** mark-aware at **8k** vocabulary (3.43)
beats mark-severing at **32k** (3.70). Fixing the regex is worth more than
quadrupling the vocabulary — and the regex fix is free at inference time, while
a 4× vocabulary costs embedding parameters and memory.

## Experiment C — multilingual sampling temperature

Sampling probability ∝ `n^(1/T)` over each language's **upstream** corpus size
(75 MB Odia to 20 GB English — a 269× spread).

| T | English | Indic mean | Hindi parity |
|---|---:|---:|---:|
| 1 (proportional to data) | 1.41 | 2.87 | 1.59 |
| 2 | 1.50 | 2.72 | 1.42 |
| 5 (toward uniform) | 1.59 | 2.68 | 1.32 |

A clean monotonic trade: up-weighting low-resource languages improves Indic
fertility and costs English, with no free lunch in either direction.

> **A bug worth recording.** The first run of this experiment returned
> *byte-identical* results for T=1, 2 and 5. That was not a null finding — it was
> a design error: every language's cache was capped at the same ~20 MB, which
> erased the size disparity temperature exists to modulate, making all weights
> equal by construction. `build_mix` now weights on upstream corpus size and caps
> only the *draw*; a regression test pins the degenerate case, and `build_mix`
> logs a warning if all upstream sizes ever come back equal again.

---

## Experiment D — does the token saving produce a better *model*?

Fertility is a compression statistic. A tokenizer could compress well and model
badly, so the argument is not finished until a language model is trained on it.

Four identical 23M-parameter decoder-only LMs, one per condition, trained on the
same Wikipedia text and evaluated on held-out Indic OPUS-100. Scored in **bits
per byte** — the denominator is a property of the text, not the tokenizer, so it
is comparable across vocabularies.

| Budget | severing | mark-aware | change | seeds |
|---|---:|---:|---:|---:|
| `equal_tokens` (equal compute) | 2.0614 | 1.9470 | −5.6% | 1 |
| `equal_bytes` (equal information) | 2.0441 ±0.0414 | 1.9537 ±0.0015 | **−4.4%** | 3 |

The `equal_bytes` result is the stronger claim: both models saw exactly 16 MB of
text, so the gain cannot be attributed to the better tokenizer having read more.
Under `equal_tokens` the mark-aware model consumed 30.3 MB against 21.2 MB for
the same compute — the fertility advantage showing up as extra data, which is
what it buys in practice.

**Per-seed, `equal_bytes`:**

| Seed | severing | mark-aware | change |
|---|---:|---:|---:|
| 20240817 | 2.0842 | 1.9522 | −6.3% |
| 7 | 2.0466 | 1.9552 | −4.5% |
| 1234 | 2.0016 | 1.9538 | −2.4% |

**How much to trust this.** Mark-aware wins in all three seeds, so the
*direction* is solid. The *magnitude* is not pinned down: per-seed effects range
from −2.4% to −6.3%, and the between-condition gap of 0.090 BPB is **2.2× the
worst within-condition standard deviation** — over the 2 sd bar, but not
comfortably. Read this as "the token saving does translate into better
modelling, by an amount this experiment cannot resolve precisely." More seeds
would tighten it.

`run_downstream.py --seeds` prints this comparison automatically and labels the
gap `NOT CLEAR` whenever it fails to exceed 2 sd, so an underpowered result
reports itself as one instead of being quoted as fact.

One incidental observation, offered as an observation rather than a finding
(n=3): the mark-severing runs varied ~28× more across seeds (sd 0.0414 vs
0.0015). If that holds up, fragmenting pre-tokenization also makes training less
stable — but three seeds cannot support that claim.

### Why per-token perplexity would have inverted this conclusion

The same runs, scored the way tokenizer comparisons are often reported:

| | severing | mark-aware |
|---|---:|---:|
| bits per byte (comparable) | 2.084 | **1.952** ✓ better |
| perplexity per token (**not** comparable) | **1,965** ✓ "better" | 17,675 |

Per-token perplexity says the mark-severing tokenizer is **10× better**. It is
not. Coarser tokens carry more information each and are individually harder to
predict, so per-token perplexity mechanically rewards whichever tokenizer
fragments more — exactly backwards for this question. This is why
`LMResult.summary()` emits the field under the name
`ppl_per_token_NOT_COMPARABLE`, and why it is never used for a claim here.

## What's here

```
src/tokfair/
  scripts.py            Unicode script detection for 14 writing systems
  languages.py          25 languages: 22 Eighth Schedule + English + contrasts
  corpora/              parallel corpus loaders (FLORES, OPUS-100) + filtering
  tokenizers/           uniform adapters over tiktoken / HF / locally trained
  metrics/              fertility, parity, Rényi efficiency, vocab allocation, cost
  analysis/             pre-tokenizer ceiling and two-cause decomposition
  training/             controlled tokenizer training + multilingual sampling
  downstream/           small-LM training scored in bits per byte
  report/               figures (validated palette, light + dark)
  harness.py            the benchmark matrix, with full run provenance
```

**125 tests, no network access required**, running in ~3 seconds. They pin metric
correctness against hand-computed values, the statistical choices, the regex
mechanism, and the controlled experiment's own validity. Several exist because
they caught real bugs:

- Devanagari resolved to *no script* because Arabic Extended-A ends at U+08FF
  where Devanagari begins at U+0900, and a boundary-event index let the
  range-end event overwrite the range-start event. Hindi — the largest language
  in the study — measured as scriptless.
- A sample rejected for its English side still registered its Hindi side's hash
  in the dedup set, silently discarding later valid samples as duplicates of
  something never kept.
- Reconstruction loss compared strings for equality, so IndicBERT's WordPiece
  `##` markers registered as 55% Hindi data loss — a false accusation against one
  of the study's own reference tokenizers.
- Temperature sampling was a no-op because every language's cache was capped at
  the same size, erasing the disparity the parameter modulates.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"

tokfair doctor                      # what this machine can reach, and why not
tokfair bench --corpus opus100      # the baseline matrix
tokfair decompose                   # structural vs vocabulary split
tokfair figures                     # light + dark figures

python scripts/run_ablations.py --experiment all   # the controlled experiment
pytest -q
```

Every run writes a directory under `runs/` containing per-segment records
(not just aggregates), plus a manifest recording library versions, corpus,
filters, seeds, per-language keep rates, and which tokenizers failed to load.

## Limitations

- **OPUS-100 is bilingual, not n-way.** Valid for "Hindi costs N× English"; not
  valid for "Hindi costs M× Tamil". The code tracks this on
  `ParallelCorpus.is_n_way` and the run manifest records
  `cross_language_comparisons_valid`. FLORES-200 removes the restriction once
  ungated.
- **OPUS-100 is noisy** (subtitles, localisation strings). Keep rates run 11–76%
  by language, and the low end is thin: Kannada retains 44 segments and Punjabi
  50, so their point estimates deserve more caution than the CIs alone suggest.
  FLORES is professionally translated and will move absolute numbers.
- **Training corpus is Wikipedia** — formal prose, under-representing colloquial
  and code-mixed usage. Ablations are internally controlled, so this biases
  absolute fertility but not the differences between conditions.
- **Gated mirrors.** Llama 2/3 and Gemma 2 load from community mirrors;
  `verify_mirrors()` hash-checks them against the official repos.
- **Downstream evidence is small-scale and only just resolved.** 23M parameters,
  1500 steps, ~16 MB of training text — enough to compare two conditions under
  identical settings, not enough to say anything about production-scale models.
  `equal_bytes` is replicated across 3 seeds and the gap is 2.2 sd, which clears
  the bar without much margin; `equal_tokens` is single-seed. Absolute
  bits-per-byte values are meaningless at this scale; only the
  between-condition difference is interpretable.
- **Prices go stale.** `configs/pricing.yaml` carries an `as_of` date and warns
  past 180 days. Cost *ratios* are tokenizer properties and don't move with price.

## References

- Zouhar et al. (2023), *Tokenization and the Noiseless Channel* — Rényi efficiency.
- NLLB Team (2022), *No Language Left Behind* — FLORES-200.
- Zhang et al. (2020) — OPUS-100.
- Census of India 2011 — speaker counts.
