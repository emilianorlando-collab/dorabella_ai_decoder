# 📜 Dorabella AI Decoder

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Agentic AI](https://img.shields.io/badge/Agentic%20AI-56--Agent%20Swarm-0F766E)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-111827)
![Qiskit](https://img.shields.io/badge/Qiskit-Quantum%20(Legacy)-6929C4?logo=qiskit&logoColor=white)
![IBM Quantum](https://img.shields.io/badge/IBM%20Quantum-Runtime%20(Legacy)-052FAD?logo=ibm&logoColor=white)
![Status](https://img.shields.io/badge/status-research--prototype-orange)

A multi-strategy AI and neuro-symbolic cryptanalysis toolkit for exploring the
Dorabella cipher with strict symbolic constraints, a **56-agent multi-agent AI
swarm**, local **Ollama LLM** semantic reasoning, and preserved legacy
quantum-hybrid baselines.

**Author:** Emiliano Orlando  
**Repository:** `emilianorlando-collab/dorabella_ai_decoder`

> This repository is an experimental cryptanalysis framework. It does **not**
> claim a solution to the Dorabella cipher. Private hypotheses, anchors,
> candidate plaintexts, and research notes are intentionally excluded from the
> public repository.

---

## 🧭 Current Direction, Why This Architecture & What Was Superseded

### What I am actively working on now
- **56-Agent Neuro-Symbolic Swarm (`solvers/dorabella_agents/`):** a formal
  cryptographic kernel (`CipherKernel` with strict 4-alphabet bijection, AC-3
  propagation, and exact backtracking over ambiguous symbol orientations)
  paired with 56 specialized agents organized across 7 divisions sharing a
  common Blackboard.
- **Local Ollama LLM Semantic Loop (`llm_client.py`):** free, offline,
  100% private local language models (e.g., `qwen2.5:3b` on Apple Silicon)
  running directly inside the evolutionary loop for **top-down coherent 1897
  English phrase generation**, **semantic repair**, and an explicit
  **word-salad veto** (`REJECTED_WORD_SALAD`).
- **Automated Structural Diagnostics & Stress-Testing:** dynamic coupled-variable
  bottleneck detection and comparative ablation testing across controlled
  diagnostic modes (`strict_h0`, `row_wrap_h1`, `orientation_tol_h2`,
  `anchor_free_h3`).

### Why I chose this neuro-symbolic multi-agent solution
Solving a short, tightly constrained polyalphabetic cipher is simultaneously a
**hard combinatorial constraint problem** (where one wrong symbol breaks the
entire cipher) and a **deep semantic comprehension problem** (where only real
sentence meaning separates English prose from random dictionary words). Neither
pure math solvers nor standalone LLMs can solve both sides alone:

- **Formal kernel for exact math:** Python enforces 100% bijection soundness,
  AC-3 propagation, and exact backtracking over ambiguous orientations in
  milliseconds—eliminating hallucinated lengths or symbol collisions.
- **56 specialized agents + Blackboard for breadth and adversarial critique:**
  inspired by multi-agent scientific/mathematical discovery pipelines, distinct
  divisions explore rows, thematic priors, cross-row bridges, evolutionary
  repairs, and multi-angle falsification in parallel instead of getting trapped
  in one narrow search path.
- **Local Ollama LLMs for real sentence semantics (at $0 and 100% privacy):**
  injecting local LLMs directly inside the loop allows top-down generation of
  coherent 1897 English phrases and real sentence-level judgment that
  immediately vetoes disconnected word salads, with zero API costs, no rate
  limits, and zero external data exposure.

### Techniques tested, discarded as primary solvers, and why
The underlying cryptographic hypotheses (rotating alphabets, strict bijection,
ambiguous orientations, and separation between hard constraints and soft
semantics) have **not** been discarded. However, these earlier **search
techniques** were superseded as the primary engine (full details and runnable
code remain preserved in the [Legacy & Superseded Approaches](#-legacy--superseded-approaches-preserved-for-reproducibility)
section at the bottom):

- **Pure statistical / genetic / n-gram solvers — discarded because of data
  scarcity:** with only 87 characters split across 4 rotating alphabets (~22
  characters per alphabet), letter frequencies and n-grams collapse into
  high-scoring gibberish local optima.
- **Quantum block sampling (Qiskit Aer / IBM Quantum Runtime) — discarded as
  primary solver because current QPUs act as uniform samplers:** public quantum
  hardware cannot yet encode an 87-character semantic Grover oracle; in
  practice, small block circuits generated random samples that still depended
  entirely on classical filtering.
- **Lightweight variational QNNs & broad wordlist scoring — discarded because
  they reward word salad:** a 4-qubit QNN over scalar features and unabridged
  wordlists lacked sentence comprehension and favored high-coverage noise made
  of obscure 2–4 letter entries.
- **Small linear LLM chains (2–4 agents) — discarded because they lack global
  constraint propagation:** small prompt chains drifted on character counts,
  missed cross-row symbol couplings, and collapsed onto a tiny corner of the
  search space.

---

## 📊 Progress & Benchmarks

The framework has produced measurable engineering and diagnostic progress, but
**has not produced a validated decipherment**. Metrics below measure internal
structural fill, lexical cleanliness, and semantic filtering under the solver's
constraints—not historical plaintext solved.

| Strategy | Status | Best observed result | Takeaway |
| --- | --- | --- | --- |
| **56-Agent Swarm + Local Ollama LLM** | **Active** | **100% structural fill (87/87 bijection-valid; no fluent English solution yet); ~85–93% Tier-1 lexical share + live word-salad veto** | Eliminates unparsed gaps, aligns coherent top-down phrases under bijection, isolates coupled-variable bottlenecks, and honestly rejects disconnected word salads. |
| Integrated local search & lattice | Superseded (legacy) | ~85.7% structural coverage | Preserved strict bijection, but struggled to discriminate real prose from dictionary noise. |
| Semantic scoring pass | Superseded (legacy) | ~57.1% semantic coverage | Confirmed that fluent sentence semantics—not raw coverage—is the real bottleneck. |
| IBM Quantum Runtime smoke tests | Superseded (legacy) | <50% coverage in short runs | Proved technical QPU integration, but unsuitable as the primary search driver. |

---

## 🧩 What is the Dorabella cipher?

The Dorabella cipher is a short encrypted note associated with the English
composer Edward Elgar and addressed to Dora Penny ("Dorabella"). It consists of
87 curved symbols arranged across three rows, combining loop count (1–3) and
compass orientation (8 directions) into a compact 24-symbol alphabet, with no
universally accepted decipherment.

Computationally, it is small enough to model with exact mathematical constraints
yet ambiguous enough to create an enormous combinatorial search space—making it
an ideal testbed for neuro-symbolic multi-agent cryptanalysis.

---

## 🤖 Active Architecture: 56-Agent Neuro-Symbolic Swarm

The active engine under `solvers/dorabella_agents/` runs closed-loop
evolutionary cycles across **7 specialized divisions**:

1. **Division 1 — Cryptographic & Structural Analysts (8 agents):** maps the
   coupled-variable hypergraph across all rotating alphabets, computes AC-3
   domain reductions, audits orientation ambiguity cliques, and proves local
   Tier-1 lexical bottlenecks dynamically.
2. **Division 2 — Row Lexical & Pattern Explorers (12 agents):** runs 4
   distinct bijection-exact lexical beam regimes per row over a cached
   span-matching index.
3. **Division 3 — Period Thematic Hypothesis Generators (12 agents):** explores
   full-cryptogram candidates across 12 distinct 1897 stylistic/thematic priors
   (music, outings, social visits, correspondence, riddles, everyday direct
   English, contractions, etc.).
4. **Division 4 — Joint CSP, Evolutionary & Repair Solvers (8 agents):**
   combines coupled-variable-first CSP, multi-directional cross-row bridges,
   meet-in-the-middle tiling intersection, bijection-preserving Simulated
   Annealing, genetic alphabet crossover, and exhaustive 1-symbol Tabu repair.
5. **Division 5 — Adversarial Linguistic & Historical Critics (6 agents):**
   independently audits finalists on Tier-1 everyday vocabulary, clause syntax
   and verb presence, word boundaries, character n-gram phonotactics, period
   plausibility, and adversarial falsification.
6. **Division 6 — Meta-Coordination, Diversity & Stress-Testing (6 agents):**
   curates the shared Blackboard, guards beam diversity, diagnoses cross-row
   collision pressure, aggregates weighted consensus votes, and runs comparative
   ablation sweeps across `strict_h0`, `row_wrap_h1`, `orientation_tol_h2`, and
   `anchor_free_h3`.
7. **Division 7 — Real Semantic LLM Agents (4 agents, Ollama / Gemini / offline):**
   - `A53_SemanticSentenceArchitect`: top-down generator that produces coherent
     1897 English sentences and aligns bijection-valid multi-word phrases onto
     the Blackboard before joint synthesis;
   - `A54_SemanticPhraseRepair`: proposes coherent English phrase replacements
     validated by `CipherKernel` in each evolutionary cycle;
   - `A55_SemanticCoherenceJudge`: scores true sentence-level meaning (0–10)
     with 44% consensus weight and a hard word-salad veto (`REJECTED_WORD_SALAD`
     below 2.5/10);
   - `A56_HistorianFinalVerdict`: produces an independent 1897 epistolary and
     cryptanalytic review of the top finalists.

### 🦙 Why local Ollama LLM integration?

Running a multi-round 56-agent swarm against cloud LLM APIs introduces separate
billing/rate limits, network latency, and sends private research hypotheses
off-device. Integrating **local Ollama** (`llm_client.py`) resolves all three
on consumer hardware (e.g., Apple Silicon Mac with 8 GB RAM running quantized
3B–4B models like `qwen2.5:3b` or `llama3.2:3b`):

- **Zero API cost & no rate limits:** unlimited evolutionary iterations locally.
- **100% local privacy:** private hypotheses and candidate plaintexts never
  leave the researcher's machine.
- **Zero extra Python dependencies:** implemented with Python's standard
  library (`urllib.request`), prompt caching, and a GPU serialization lock.
- **True semantic falsification:** even compact 3B models reliably catch
  disconnected dictionary word salads, closing the blind spot of purely
  statistical scorers.

Cloud Gemini API remains supported as an optional alternative via
`--llm-provider gemini` (`GEMINI_API_KEY` env var), and `--llm-provider none`
runs fully offline for CI and fast structural sweeps.

### 🧠 Core Symbolic Rules (Non-Negotiable Across All Strategies)

- **Strict bijection:** never maps one symbol to multiple letters or two symbols
  to the same canonical letter (`I/J`, `U/V` merged) within a rotating alphabet.
- **Rotating alphabets:** positions map to one of four alphabets by global index.
- **Exact backtracking on ambiguous orientations:** ambiguous symbol readings
  are kept explicit and verified with exact backtracking—never flattened greedily.
- **Tiered lexical discrimination:** high-frequency everyday/Victorian English
  (Tier 1) is strictly separated from rare dictionary entries (Tier 2), banning
  obscure 2-letter noise.

---

## 🧱 Repository Structure

```text
scripts/
  run_agentic_swarm.py       Active: 56-agent neuro-symbolic + Ollama swarm CLI
  run_quantum_solver.py      Legacy: quantum-hybrid solver wrapper
  run_qnn_cycles.py          Legacy: repeated memory/QNN cycles
  run_phrase_solver.py       Legacy: phrase-first search experiment

solvers/dorabella_agents/    Active neuro-symbolic multi-agent architecture
  cipher_kernel.py           Exact 4-alphabet bijection, AC-3, backtracking & H0-H3 modes
  lexicon_engine.py          Tiered everyday/1897 English lexicon, Viterbi DP & fluency
  llm_client.py              Zero-dependency local Ollama & optional Gemini LLM client
  blackboard.py              Thread-safe shared Blackboard, critiques, votes & diagnostics
  agents.py                  56 specialized agents across 7 divisions + semantic LLM loop
  orchestrator.py            Multi-round parallel evolutionary loop & dossier generator

solvers/dorabella/           Shared transcription/constraints & legacy quantum/QNN modules
  dorabella_data.py          Public transcription, alphabet cycle, private config hook
  dorabella_constraints.py   Symbol parsing, normalization, bijection checks
  dorabella_elgar_context.py Soft period vocabulary priors
  dorabella_quantum.py       Legacy: Local, Qiskit Aer, and IBM Runtime block samplers
  dorabella_qnn.py           Legacy: Lightweight variational quantum policy
  dorabella_lexical_lattice.py, dorabella_word_inference.py, dorabella_semantics.py,
  dorabella_memory.py, dorabella_memory_ai.py, dorabella_phrase_solver.py,
  dorabella_solver.py

tests/
  test_agentic_swarm.py      Unit test suite for 56-agent roster, kernel & bijection soundness
```

---

## 🚀 Quick Start (Active Swarm)

Python 3.10+ is recommended. The active 56-agent swarm requires **only the
Python standard library** (plus `/usr/share/dict/words` when available on
macOS/Linux) and optional **Ollama** for local LLM semantics.

### 1. Run with local Ollama LLM (recommended)

```bash
ollama pull qwen2.5:3b

python3 scripts/run_agentic_swarm.py \
  --mode strict_h0 \
  --rounds 2 \
  --budget-scale 0.85 \
  --llm-provider ollama \
  --llm-model qwen2.5:3b
```

### 2. Run comparative hypothesis stress-tests (`H0`–`H3`)

```bash
python3 scripts/run_agentic_swarm.py \
  --mode strict_h0 \
  --rounds 2 \
  --budget-scale 0.65 \
  --llm-provider ollama \
  --llm-model qwen2.5:3b \
  --stress-tests
```

### 3. Run offline (no LLM) or with optional Gemini API

```bash
# 100% offline deterministic/symbolic swarm
python3 scripts/run_agentic_swarm.py --mode strict_h0 --rounds 2 --stress-tests

# Optional Gemini API (key read strictly from environment variable)
export GEMINI_API_KEY="your-key"
python3 scripts/run_agentic_swarm.py \
  --mode strict_h0 \
  --rounds 3 \
  --llm-provider gemini \
  --llm-model gemini-2.5-flash
```

### 4. Run verification tests

```bash
python3 -m unittest tests/test_agentic_swarm.py -v
```

Generated reports (`reports/*.json`) and Markdown dossiers (`reports/*.md`) are
ignored by git and include bottleneck diagnostics, top bijection-valid
candidates, per-critic breakdowns, LLM semantic scores, and ablation tables.

---

## 🔐 Private Hypotheses & Security

The repository intentionally ships with a neutral public skeleton. Private
hypotheses should live locally in a gitignored file:

```text
solvers/dorabella/dorabella_private_data.py
```

Use `solvers/dorabella/dorabella_private_data.example.py` as a template. Both
the active 56-agent swarm and the legacy solvers load this file automatically
when present. Never commit API keys, notebook outputs, private notes, generated
reports, or private hypothesis files.

---

## 🗄️ Legacy & Superseded Approaches (Preserved for Reproducibility)

All earlier experimental paradigms remain intact in `solvers/dorabella/` and
`scripts/` so past hypotheses and benchmarks stay reproducible and comparable
against the active agentic architecture.

### Why earlier search paradigms were superseded

1. **Statistical / Genetic / N-gram search:** with only 87 characters divided
   across 4 rotating alphabets (~22 samples per alphabet), frequency and n-gram
   metrics collapse into statistically plausible gibberish.
2. **Quantum-hybrid block sampling (Qiskit Aer & IBM Runtime):** current public
   QPUs cannot host an 87-character semantic Grover oracle. Small block
   superposition circuits effectively served as uniform random samplers whose
   outputs still depended on classical symbolic filtering.
3. **Lightweight variational QNNs & broad lexical lattices:** a 4-qubit QNN
   trained on coarse scalar features could not reliably distinguish coherent
   Victorian prose from obscure wordlist entries, letting incoherent
   high-coverage candidates dominate the beam.
4. **Small linear LLM loops:** 2–4 prompted agents operating without a shared
   Blackboard and exact backtracking propagation drifted on character counts
   and missed global cross-row symbol couplings.

### Legacy quantum-hybrid & memory layer details

- **Quantum runtime integration (`dorabella_quantum.py`):** supports `local`,
  `qiskit-aer`, and `ibm-runtime` (with backend-specific transpilation) as a
  structured block sampler and extension point for future Grover oracle work.
- **Lexical lattice & active memory (`dorabella_lexical_lattice.py`,
  `dorabella_memory.py`, `dorabella_memory_ai.py`):** proposed word-level paths
  under bijection and persisted JSON memory (rejections, symbol-letter priors,
  neural replay buffers, and QNN parameter-shift updates).

### Running legacy quantum / QNN experiments

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
# Optional for real IBM hardware:
pip install -U qiskit-ibm-runtime
```

```bash
# Inspect model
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

This is an active research codebase designed for systematic, auditable
cryptanalysis experiments—not to assert a final plaintext. Contributions should
preserve the strict separation between:

1. hard cryptographic constraints;
2. private hypotheses;
3. multi-agent synthesis and live LLM semantic falsification;
4. comparative ablation stress-testing;
5. legacy quantum/QNN baselines;
6. generated experimental evidence.
