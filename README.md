# 📜 Dorabella AI Decoder

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Agentic AI](https://img.shields.io/badge/Agentic%20AI-56--Agent%20Council-0F766E)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-111827)
![Qiskit](https://img.shields.io/badge/Qiskit-Quantum%20(Legacy)-6929C4?logo=qiskit&logoColor=white)
![IBM Quantum](https://img.shields.io/badge/IBM%20Quantum-Runtime%20(Legacy)-052FAD?logo=ibm&logoColor=white)
![Status](https://img.shields.io/badge/status-active--research-orange)

A multi-strategy, assumption-free AI and neuro-symbolic cryptanalysis toolkit for
investigating the Dorabella cipher—featuring an **Assumption-Free 56-Agent Open
Cryptanalysis Council**, a **56-Agent Constrained 4-Alphabet Swarm**, calibrated
**Elastic `±45°` Viterbi EM**, local **Ollama LLM** semantic auditing, model-free
statistical forensics, and preserved legacy quantum-hybrid baselines.

**Author:** Emiliano Orlando  
**Repository:** `emilianorlando-collab/dorabella_ai_decoder`

> This repository is an experimental cryptanalysis framework. It does **not**
> claim a solution to the Dorabella cipher. Private hypotheses, anchors,
> candidate plaintexts, and research notes are intentionally excluded from the
> public repository.

---

## 🔬 Latest Research Findings, Agentic AI Methodology & Conclusions

### How Agentic AI was used (and why it changed the investigation)
Rather than relying on random brute force or a single hardcoded cipher assumption,
this project uses **Agentic AI** as a structured scientific research team:
**56 distinct, specialized AI agents (`A01–A56`) organized across 8 divisions**
collaborating over an assumption-free shared Blackboard (`open_blackboard.py`)
with **local Ollama (`qwen2.5:3b`)** providing real sentence-level semantic
reasoning and cycle-to-cycle strategy.

Each division plays a distinct expert role:
- **Forensic & calibration agents (`A01–A08`)** measure raw ciphertext invariants
  (IoC, Row 3 distribution shifts, Kasiski repeats, geometric transitions,
  Sukhotin contact graphs) and establish strict **unseen 87-character synthetic
  controls** plus **matched Shuffled-Dorabella Null Floors** so no agent can
  mistake overfitting for signal.
- **Cryptanalytic solver divisions (`A09–A40`)** independently test exact
  transpositions, low-DOF polyalphabetic wheels, Row-3 / two-regime models, and
  digraphic/grid ciphers—without taking `k=4`, keywords, or any single family
  for granted.
- **Crossbreeding & elastic refinement agents (`A41–A46`)** combine top leads
  across divisions (e.g., stacking calibrated **Elastic `±45°` Viterbi EM** on
  top of transposition/polyalphabetic leaders) and mutate promising directions
  across cycles.
- **Skeptical 6-critic tribunal (`A47–A52`) & local Ollama semantic council
  (`A53–A56`)** audit every candidate for null margin, calibration integrity,
  lexical purity, syntax, 1897 register, DOF/BIC parsimony, and real English
  coherence (`REJECTED_WORD_SALAD` veto).

### 1. Clear Conclusions Reached
1. **No fluent English decipherment has been recovered yet** (`Ollama = 0.0–1.0/10`
   across all top candidates). Every apparent high-coverage word string produced
   by unconstrained solvers was exposed by our null controls and Ollama critic
   as disconnected word salad.
2. **>25 classical 1897 cipher families are now mathematically ruled out** under
   calibrated solvers (`61%–100%` verified recovery on unseen 87-char controls),
   including plain and `±45°`-noisy monoalphabetic `k=1`, homophonic `1–4`
   merges, exhaustive keyed columnar up to `w=6` (`1,440` searches across both
   transcriptions), Myszkowski, wide-beam Quagmire III `mod 24`/`mod 8`/`mod 3`,
   Quagmire I/II, keyword Vigenère/Beaufort, Porta, Gronsfeld 1897 dates,
   mixed-alphabet Autokey, differential chains, and simple two-regime splits.
3. **Dorabella exhibits four hard, model-free statistical properties** (confirmed
   independently in both our transcription and Sams/Schmeh) that any true future
   solution must explain simultaneously—most notably an atomic `3×8` symbol
   structure (`p < 0.0001`), weak `lag=1` sequential mutual information compared
   to real `k=1` English, and a statistically significant **Row 3 regime anomaly
   (`p = 0.020–0.047`)** where Row 3 collapses to only 11 distinct symbols.
4. **Only a narrow, well-defined set of open boundaries remains unclosed:**
   free-grid digraphic squares on 86 chars (below blind SA convergence),
   non-keyword keyed columnar of width `w ≥ 7`, 2-layer combined ciphers
   (polyalphabetic + transposition), or non-standard/abbreviated/phonetic or
   bespoke personal encodings.

### 2. Model-Free Statistical Discoveries (Confirmed Across Both Transcriptions)
Comparing our primary transcription alongside the independently published
Sams/Schmeh transcription revealed four structural invariants that do not depend
on any guessed key or cipher rule:

1. **Atomic `3 × 8` Symbol Structure (`p < 0.0001`):**
   A contingency test of loop count (`1, 2, 3`) versus compass angle (`8`
   directions) gives **`χ² = 45.70` (`df = 14`, random expected `~14.0`)**. Loops
   and orientations are strongly coupled—evidence that each `(loops, angle)` pair
   behaves as an atomic symbol rather than fractionated independent coordinates.
2. **Monoalphabetic-Like Unigram Profile + Aligned Identical Doubles:**
   Single-symbol Index of Coincidence is elevated (**`IoC = 0.0615`** on 18
   distinct symbols; **`0.0567`** on Sams/Schmeh's 21 distinct symbols—close to
   English `0.0680` and well above random `0.0417`). Two symbols (`3SW`, `1W`)
   are absent in both transcriptions, and **4–5 adjacent identical-symbol doubles**
   appear (including aligned doubles in both even/odd pair offsets, weighing
   against classical Playfair).
3. **Weak `lag=1` Sequential Mutual Information (Model-Free Test):**
   Real 87-character `k=1` English lifts adjacent-symbol mutual information
   `I(X_t; X_{t+1})` by **`+0.228 bits`** over shuffled text (`BigramIoC = 0.00826`).
   Dorabella lifts only **`+0.115 bits` (`p = 0.057`)** in our transcription and
   **`+0.073 bits` (`p = 0.137`)** in Sams/Schmeh—consistent with adjacent
   ciphertext symbols *not* being direct unscrambled `k=1` English prose. Across
   lags `d = 1..35`, moderate spikes appeared at `lag = 15/16` (`p = 0.008–0.028`),
   but direct `w = 15..22` columnar/snake/stride probes returned pure noise
   (`-2.898`), consistent with look-elsewhere noise across 35 lags.
4. **The Row 3 Regime Anomaly (`p = 0.020–0.047` in Both Transcriptions):**
   A blind change-point scan flagged **`t = 59`**—the exact boundary between
   Rows 1+2 (`60` symbols) and Row 3 (`27` symbols). Permutation testing (5,000
   shuffles) confirmed a statistically significant shift in **both** independent
   transcriptions:
   - Rows 1 and 2 have closely matched symbol distributions
     (**`Cos(R1, R2) = 0.767 / 0.756`**) and **both end with the identical
     bigram `3SE, 3NW`**.
   - Row 3 collapses to **only 11 distinct symbols** out of 27
     (**`IoC = 0.0940 / 0.0826`**, `p = 0.055 / 0.020`) with a sharply shifted
     distribution (**`Cos(R1+R2, R3) = 0.564 [p=0.047] / 0.515 [p=0.025]`**).
   - Solving Rows 1+2 alone (60 chars) as `k=1` or Elastic `±45°` still fell at
     the shuffled null floor (`-2.704` vs null `-2.686`), showing the underlying
     mechanism is non-trivial across Rows 1+2 as well.

### 3. Master Falsification Ledger (>25 Calibrated Cipher Families Ruled Out)

| Cipher Family Tested | Synthetic 87-Char Control | Shuffled Null Floor | Best Dorabella Score | Ollama Judge | Verdict |
| --- | --- | --- | --- | --- | --- |
| **Rigid `k=1` Monoalphabetic** (both transcriptions) | **`98.8%` acc** (`-2.23`, `100%` Tier-1) | `-2.82` | `-2.881` / `-2.992` | `1.0/10` | ❌ Ruled out |
| **Elastic `±45°` `k=1` v2** (direct, Sams, slash-only, rev, boustro, spiral) | **`60.9%–63.2%` acc** (`raw=-2.26`, phrases rescued) | `-2.754` to `-2.847` | `-2.728` to `-2.884` | `0.2/10` | ❌ Ruled out |
| **Homophonic / `±45°` Split-Symbol `k=1`** (`m=1..4` merges) | **3-homophone ctrl: `77.0%` acc** (`-2.419`) | `-2.706` to `-3.108` | `-2.685` to `-3.064` | `0.2–1.0/10` | ❌ Ruled out |
| **78 Geometric Transpositions + 54 Affine Decimations + 20 Card Routes** | **`98.9%` acc** (`-2.346`, `0` unk) | `-2.82` | `-2.843` / `-2.952` / `-3.042` | `0.2/10` | ❌ Ruled out |
| **Exhaustive Keyed Columnar `w=4` (`24`), `w=5` (`120`), & `w=6` (`720` × 2 = `1,440`)** | **`92.0%–100.0%` acc** (`-2.279`) | `-3.085` | `w4/5: -2.83`, `w6: -2.860 / -2.889` | `0.2/10` | ❌ Exhaustively ruled out (`w ≤ 6`) |
| **Lag-15/16 Columnar (`w=15..22`), Snake/Boustro (`w=4..7`), Block Rev (`b=2..16`), Per-Row Columnar** | **`100.0%` acc** | `-2.85` | `-2.892` to `-3.025` | — | ❌ Ruled out |
| **Myszkowski (Repeated-Letter Keys)**, **Double Columnar**, **Irregular Trims** | **`100.0%` acc** | `-3.085` | `-2.764` to `-2.954` | `0.0–0.2/10` | ❌ Ruled out |
| **Wide-Beam Quagmire III `mod 24` (`k=2,3,4,8`)**, **Angle `mod 8`**, **Loop `mod 3`** | **`mod 8: 85.1%`**, **`mod 24: 78.2%`** (exact shifts) | `-2.926` to `-3.346` | `-2.889` to `-3.437` | `0.2/10` | ❌ Ruled out (global & row-reset) |
| **64 Geometric Wheels × Vig/Beau (`k=1..8`)**, **Quagmire I/II**, **Keyword Vig/Beau (2,000 pairs)**, **Porta**, **1897 Gronsfeld Dates**, **Running-Key Literature** | Exact algebraic (`100%`) | `-3.10` | `-3.208` to `-4.871` | — | ❌ Ruled out |
| **Mixed-Alphabet Autokey (PT/CT, wheel & angle)** & **12 Differential Chains** | **`80.5%` acc** (exact primer) | `-3.342` to `-3.808` | `-3.012` to `-3.584`; diff IoC dropped to `0.045–0.055` | — | ❌ Ruled out |
| **Structured Keyword `k=4` (`1,728` triples)** & **96 Dihedral Symmetries of `A1`** | Exact algebraic (`100%`) | `-3.10` | `-4.657` / `0` hits `> -3.55` | — | ❌ Ruled out |
| **Two-Regime (`R1+R2` vs `R3`)**, **Dot Pivot (`pos 65`)**, **Row-End Bigram Pinning**, **Card `180°`/Mirror**, **Word-Space Separator** | **`85%–100%` acc** | Matched split null `-2.63` | `-2.583` to `-3.019` | `0.0–0.2/10` | ❌ Ruled out (Ollama word-salad veto) |
| **Bifid `3×8`**, **Staggered `(loop, angle)`**, **Keyword Two-Square (`2,304` pairs)**, **Hill `2×2`**, **Musical 3-Octave Melody** | Exact / Permutation test | `-3.085` | `-3.078` to `-4.995`; Music `p=0.841` | — | ❌ Ruled out |
| **Elastic `±45°` v2 Stacked on Top of Div 2–5 Leaders** | `61%` acc | `-2.80` | `-2.672` to `-2.799` | `0.2/10` | ❌ Ruled out |

### 4. Honest Open Boundaries (NOT Yet Ruled Out)
Thanks to strict synthetic controls, we explicitly separate *falsified* families
from *under-calibrated / unclosed* boundaries:

1. **Free-Grid Digraphic Ciphers on 86 Chars (`Playfair`, `Two-Square`, `Four-Square`):**
   Even at `432,000` SA steps, blind Playfair SA only achieved `7.0%–12.8%` on an
   86-character synthetic control (86 chars sits below blind SA convergence for a
   24-cell digraphic grid, though Dorabella's 4–5 aligned doubles independently
   weigh against standard Playfair).
2. **Non-Dictionary Keyed Columnar of Width `w ≥ 7`:**
   `w = 4, 5, 6` are 100% exhaustively closed, and 60 Victorian keywords were
   tested for `w ≥ 6`, but arbitrary non-keyword permutations for `w = 7, 8, 9`
   remain open (joint SA control `8.0%`).
3. **Two-Layer / Non-Standard Encodings:**
   Combined polyalphabetic substitution + transposition, phonetic/abbreviated/shorthand
   1897 English, or a bespoke personal parlor code outside textbook cipher families.

---

## 🧭 Full Research Journey & Strategies Traversed

Over the course of the project, the investigation evolved through **four distinct
architectural stages**, keeping every earlier engine reproducible while
upgrading methodology whenever a bottleneck or false-positive trap was exposed:

### Stage 4 (Current) — 56-Agent Assumption-Free Open Cryptanalysis Council (`open_council.py`)
Designed to eliminate confirmation bias and single-hypothesis tunnel vision.
**56 distinct specialized agents (`A01–A56`) across 8 Divisions** collaborate
over an assumption-free shared Blackboard (`open_blackboard.py`) in multi-cycle
loops:
1. **Div 1 — Forensic, Statistical & Calibration Analysts (`A01–A08`):** IoC
   profiling, Row 3 anomaly detection, Kasiski factoring, geometric transitions,
   transcription uncertainty mapping, Sukhotin contact-graph vowel prediction,
   matched synthetic + null-floor calibration, and cumulative falsified-family memory.
2. **Div 2 — Exact Transposition Specialists (`A09–A18`):** 6 parallel shards
   covering all `6! = 720` `w=6` permutations, Sams `w≥6` & inverse columnar,
   double columnar, Myszkowski, and irregular card routes/trims.
3. **Div 3 — Polyalphabetic & Structured-Wheel Specialists (`A19–A28`):** Wide-beam
   Friedman cross-IoC Quagmire III `mod 24` (`k=2,3,4,8`), Quagmire I/II,
   keyword-mixed Vigenère/Beaufort, Porta reciprocal, 1897 running-key literature,
   structured low-DOF `k=4`, and non-periodic schedules.
4. **Div 4 — Row-3 Anomaly & Two-Regime Specialists (`A29–A34`):** Dedicated
   11-symbol Row 3 solver, independent `R1+R2` vs `R3` regimes, dot-pivot switch,
   row-end bigram pinning, musical pitch-interval smoothness test, and `180°`/mirror flip.
5. **Div 5 — Digraphic & `3×8`/`4×6` Grid Specialists (`A35–A40`):** Playfair
   `4×6` & `3×8`, Two-Square, Bifid `3×8`, staggered `(loop, angle)`, and Hill `2×2 mod 24`.
6. **Div 6 — Crossbreeding, Elastic Refiner & Adaptive Mutators (`A41–A46`):**
   Stacks Elastic `±45°` v2 on top of leaders from Div 2–5, tests `±45°` symbol
   merges, runs Tier-1 word-lattice polishing, Sukhotin reseeding, cross-transcription
   validation, and adaptive inter-cycle mutation.
7. **Div 7 — 6-Critic Skeptical Anti-Overfitting Tribunal (`A47–A52`):** Audits
   null-margin `Δ`, calibration integrity, Tier-1 lexical purity, grammar/bigrams,
   1897 historical register, and DOF/BIC parsimony.
8. **Div 8 — Live Local Ollama Semantic Council (`A53–A56`):** Strategist (`A53`),
   strict `0–10` semantic coherence judge with hard word-salad veto (`A54`),
   triggered Pin-and-Reclimb letter refiner (`A55`), and chief synthesizer (`A56`).

### Stage 3 — Calibrated N-gram Arena, Elastic `±45°` Viterbi EM & Autonomous Researcher
- **Hierarchical Backoff 1/2/3/4-Gram Engine (`ngram_model.py`):** precomputes
  all `24³ = 13,824` conditional trigrams + quadgram lift, raising unseen 87-char
  `k=1` calibration accuracy from `16.1%` to **`98.8%`**.
- **Elastic `±45°` Viterbi EM v2 (`elastic_viterbi.py`):** flat integer-indexed
  Viterbi-in-the-loop SA + Homotopy EM proving that 10–15% angular reading noise
  blinds rigid solvers—and rescuing 10–15%-corrupted English ciphers (`61–63%`)
  while honestly confirming Dorabella still stays at the shuffled null floor.
- **Unified Open-Hypothesis Arena (`unified_arena.py`) & Unattended Multi-Wave Daemon (`run_autonomous_researcher.py`):**
  competes `k = 1, 2, 3, 4, 8` with grounded Ollama Pin-and-Reclimb verification
  gates and live Markdown checkpointing.

### Stage 2 — 56-Agent Constrained 4-Alphabet Neuro-Symbolic Swarm + Local Ollama (`agents.py` / `orchestrator.py`)
- Exact 4-alphabet `CipherKernel` (strict bijection, AC-3 propagation, exact
  backtracking over ambiguous orientations, dynamic coupled-variable hypergraph)
  paired with 56 agents across 7 divisions and local **Ollama (`llm_client.py`)**
  for top-down coherent 1897 phrase generation, phrase repair, and word-salad
  vetoing across `strict_h0`, `row_wrap_h1`, `orientation_tol_h2`, and `anchor_free_h3`.
- **Why local Ollama (`qwen2.5:3b` on Apple Silicon)?** `$0` API cost, unlimited
  local cycles, **100% on-device privacy** (private hypotheses never leave the
  machine), zero extra Python dependencies (`urllib.request` + prompt cache + GPU
  lock), and honest rejection of dictionary word salads.

### Stage 1 (Legacy & Superseded) — Classical Statistics, Quantum Sampling, QNNs & Linear LLM Loops
Preserved in full at the bottom of this README for reproducibility, and superseded
as primary search engines for clear technical reasons:
- **Pure statistical / genetic solvers on `k=4`:** data scarcity (~22 chars per
  alphabet) caused n-grams to overfit into high-scoring gibberish.
- **Quantum block sampling (Qiskit Aer / IBM Quantum Runtime):** current public
  QPUs cannot encode an 87-character semantic Grover oracle; small Hadamard block
  circuits behaved as uniform random samplers reliant on classical filtering.
- **Lightweight variational QNNs & unabridged wordlists:** rewarded dense
  2–4 letter obscure dictionary noise over coherent sentences.
- **Small linear LLM chains (2–4 agents):** lacked global constraint propagation,
  drifted on character counts, and missed cross-row symbol couplings.

---

## 📊 Progress & Benchmarks Summary

| Strategy / Stage | Status | Best Verified Result | Key Scientific Takeaway |
| --- | --- | --- | --- |
| **Stage 4: 56-Agent Open Cryptanalysis Council + Model-Free Forensics** | **Active** | **>25 cipher families calibrated (`61%–100%` ctrl) & ruled out; Row 3 anomaly (`p=0.02–0.047`) & `lag=1` MI deficit discovered** | Assumption-free multi-division collaboration with strict null floors, BIC parsimony, and Ollama word-salad veto. |
| **Stage 3: Calibrated N-gram Arena + Elastic `±45°` v2** | **Active** | **`98.8%` unseen `k=1` ctrl; `61–63%` 15%-noise Elastic rescue; `85.1%` Quagmire angle ctrl; `80.5%` Autokey ctrl** | Established trustworthy, anti-overfitting instruments before drawing any negative conclusion. |
| **Stage 2: 56-Agent Constrained 4-Alphabet Swarm + Ollama** | **Active** | **100% structural fill (87/87 bijection-valid; no fluent English yet); ~85–93% Tier-1 share + live word-salad veto** | Eliminated unparsed gaps, isolated coupled-variable bottlenecks, and proved top-down phrase alignment under exact bijection. |
| **Stage 1: Legacy Quantum / QNN / Lattice Baselines** | Superseded (legacy) | ~57%–85.7% structural coverage; IBM Runtime `<50%` smoke tests | Validated symbolic bijection constraints and QPU integration, but unsuitable as primary semantic search drivers. |

---

## 🧩 What is the Dorabella cipher?

The Dorabella cipher is a short encrypted note written in July 1897 by the
English composer Edward Elgar to his friend Dora Penny ("Dorabella"). It consists
of 87 curved symbols arranged across three rows (`29`, `31`, and `27` symbols),
combining loop count (`1–3`) and compass orientation (`8` directions) into a
24-symbol alphabet, with no universally accepted decipherment.

---

## 🧱 Repository Structure

```text
scripts/
  run_open_56_agent_council.py           Active (Stage 4): 56-agent assumption-free council CLI
  run_model_free_forensics_and_cycle3.py Active: Model-free MI lag spectrum (d=1..35) & Gronsfeld/Playfair probes
  run_deep_hypotheses_arena.py           Active: 4-arena calibrated suite (Homophonic, Quagmire, Routes/Elastic, Autokey)
  run_quagmire_and_columnar_probe.py     Active: Friedman Quagmire, joint columnar & change-point scan
  run_autonomous_researcher.py           Active: Long-running unattended multi-wave researcher
  run_unified_ai_decoder.py              Active: Open-hypothesis tournament (k=1,2,3,4,8) + grounded Ollama
  run_agentic_swarm.py                   Active (Stage 2): Constrained 4-alphabet 56-agent swarm CLI
  run_options12_sweep.py                 Active: 78 transpositions & geometric wheel/row shift sweep
  run_three_probes.py                    Active: ±45° noise curve, digraphic fingerprint & keyed columnar w=4,5
  run_quantum_solver.py                  Legacy: quantum-hybrid solver wrapper
  run_qnn_cycles.py                      Legacy: repeated memory/QNN cycles
  run_phrase_solver.py                   Legacy: phrase-first search experiment

solvers/dorabella_agents/                Active neuro-symbolic & assumption-free multi-agent suite
  open_council.py                        56-agent assumption-free council across 8 divisions (A01-A56)
  open_blackboard.py                     Assumption-free Blackboard, controls, critiques & falsified memory
  open_engines.py                        Calibrated engines (Sukhotin, w=6, Myszkowski, wide Quagmire, grids)
  elastic_viterbi.py                     Calibrated Elastic ±45° v2 Viterbi-in-the-loop SA + Homotopy EM
  ngram_model.py                         Fast 24-letter hierarchical backoff 1/2/3/4-gram engine (24^3 table)
  unified_arena.py                       Unified open-hypothesis solver with Ollama Pin-and-Reclimb gate
  cipher_kernel.py                       Exact 4-alphabet bijection, AC-3, backtracking & H0-H3 modes
  lexicon_engine.py                      Tiered everyday/1897 English lexicon, Viterbi DP & fluency
  llm_client.py                          Zero-dependency local Ollama & optional Gemini LLM client
  blackboard.py                          Shared Blackboard for the constrained 4-alphabet swarm
  agents.py                              Constrained 4-alphabet 56-agent roster (7 divisions)
  orchestrator.py                        Constrained 4-alphabet evolutionary orchestrator

solvers/dorabella/                       Shared transcription/constraints & legacy quantum/QNN modules
  dorabella_data.py                      Public neutral transcription, alphabet cycle & private config hook
  dorabella_constraints.py               Symbol parsing, normalization & bijection checks
  dorabella_elgar_context.py             Soft period vocabulary priors
  dorabella_quantum.py, dorabella_qnn.py, dorabella_lexical_lattice.py,
  dorabella_word_inference.py, dorabella_semantics.py, dorabella_memory.py,
  dorabella_memory_ai.py, dorabella_phrase_solver.py, dorabella_solver.py

tests/
  test_open_56_agent_council.py          Unit tests for 56-agent open council, Myszkowski, 180° & Sukhotin
  test_agentic_swarm.py                  Unit tests for constrained 56-agent roster, kernel & bijection soundness
```

---

## 🚀 Quick Start

Python 3.10+ is recommended. All active agentic engines use **only the Python
standard library** (plus `/usr/share/dict/words` when available on macOS/Linux)
and optional **Ollama** (`qwen2.5:3b`) for local `$0` semantic evaluation.

### 1. Run the 56-Agent Assumption-Free Open Council (Recommended)

```bash
ollama pull qwen2.5:3b

python3 scripts/run_open_56_agent_council.py \
  --cycles 2 \
  --budget-scale 1.0 \
  --llm-provider ollama \
  --llm-model qwen2.5:3b
```

### 2. Run Model-Free Forensics & Calibrated Multi-Hypothesis Arenas

```bash
# Model-free Mutual Information lag spectrum (d=1..35), doubles, Gronsfeld & Playfair check
python3 scripts/run_model_free_forensics_and_cycle3.py

# 4-Arena calibrated sweep (Homophonic, Quagmire III, Decimations/Routes/Elastic v2, Mixed Autokey)
python3 scripts/run_deep_hypotheses_arena.py

# Long-running unattended multi-wave researcher (Ctrl+C checkpoints cleanly)
python3 scripts/run_autonomous_researcher.py --hours 2 --llm-provider ollama --llm-model qwen2.5:3b
```

### 3. Run the Constrained 4-Alphabet 56-Agent Swarm (`H0`–`H3`)

```bash
python3 scripts/run_agentic_swarm.py \
  --mode strict_h0 \
  --rounds 2 \
  --budget-scale 0.85 \
  --llm-provider ollama \
  --llm-model qwen2.5:3b \
  --stress-tests
```

### 4. Run Full Verification Test Suite (`7/7` tests)

```bash
python3 -m unittest tests/test_agentic_swarm.py tests/test_open_56_agent_council.py -v
```

Generated reports (`reports/*.json`) and Markdown dossiers (`reports/*.md`) are
gitignored by default.

---

## 🔐 Private Hypotheses & Security

The repository intentionally ships with a neutral public skeleton. Private
hypotheses live locally in a gitignored file:

```text
solvers/dorabella/dorabella_private_data.py
```

Use `solvers/dorabella/dorabella_private_data.example.py` as a template. Never
commit API keys, notebook outputs, private notes, generated reports, or private
hypothesis files.

---

## 🗄️ Legacy & Superseded Approaches (Preserved for Reproducibility)

All earlier experimental paradigms remain intact in `solvers/dorabella/` and
`scripts/` so past hypotheses and benchmarks stay reproducible and comparable
against the active multi-agent architecture.

- **Quantum runtime integration (`dorabella_quantum.py`):** supports `local`,
  `qiskit-aer`, and `ibm-runtime` (with backend-specific transpilation) as a
  structured block sampler and extension point for future Grover oracle work.
- **Lexical lattice & active memory (`dorabella_lexical_lattice.py`,
  `dorabella_memory.py`, `dorabella_memory_ai.py`):** proposed word-level paths
  under bijection and persisted JSON memory (rejections, symbol-letter priors,
  neural replay buffers, and QNN parameter-shift updates).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
# Optional for real IBM hardware:
pip install -U qiskit-ibm-runtime

# Inspect legacy model
python scripts/run_quantum_solver.py --dry-run

# Local bounded QNN cycle search
python scripts/run_qnn_cycles.py \
  --cycles 1 --cycle-minutes 5 --quantum-mode local \
  --memory reports/local_memory.json --report reports/local_report.json

# Qiskit Aer simulation
python scripts/run_qnn_cycles.py \
  --cycles 1 --cycle-minutes 5 --quantum-mode qiskit-aer --shots 128 \
  --memory reports/aer_memory.json --report reports/aer_report.json

# IBM Quantum Runtime smoke test
export IBM_QUANTUM_TOKEN="..."
export IBM_QUANTUM_INSTANCE="..."
python scripts/run_qnn_cycles.py \
  --cycles 1 --cycle-minutes 1 --quantum-mode ibm-runtime \
  --backend ibm_fez --ibm-instance "$IBM_QUANTUM_INSTANCE" \
  --shots 8 --block-size 1 --no-lexical-lattice --global-refine-seconds 0 \
  --memory reports/ibm_smoke_memory.json --report reports/ibm_smoke_report.json
```

---

## 🧪 Status

This is an active research codebase designed for systematic, falsifiable, and
auditable cryptanalysis—not to assert a final plaintext. Contributions should
preserve strict separation between:

1. model-free statistical evidence and synthetic calibration controls;
2. hard cryptographic constraints vs. open-hypothesis exploration;
3. private hypotheses (kept strictly local/gitignored);
4. multi-agent collaboration and live LLM semantic falsification;
5. legacy quantum/QNN baselines.
