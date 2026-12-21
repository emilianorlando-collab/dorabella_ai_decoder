# 📜 Dorabella AI Decoder

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Agentic AI](https://img.shields.io/badge/Agentic%20AI-56--Agent%20Swarm-0F766E)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-111827)
![Qiskit](https://img.shields.io/badge/Qiskit-Quantum%20(Legacy)-6929C4?logo=qiskit&logoColor=white)
![IBM Quantum](https://img.shields.io/badge/IBM%20Quantum-Runtime%20(Legacy)-052FAD?logo=ibm&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Numerics-013243?logo=numpy&logoColor=white)
![Status](https://img.shields.io/badge/status-research--prototype-orange)

A multi-strategy AI and neuro-symbolic research toolkit for exploring the
Dorabella cipher with strict symbolic constraints, a **56-agent multi-agent AI
swarm**, local **Ollama LLM** semantic reasoning, lexical search, persistent
memory, and preserved Qiskit / IBM Quantum Runtime baseline experiments.

**Author:** Emiliano Orlando  
**Repository:** `emilianorlando-collab/dorabella_ai_decoder`

This repository is an experimental cryptanalysis framework. It does not claim a
solution to the Dorabella cipher. Its purpose is to make hypotheses testable,
repeatable, and auditable while keeping the hard cryptographic constraints
separate from semantic ranking, multi-agent reasoning, and sampling layers.

## 🧩 What is the Dorabella cipher?

The Dorabella cipher is a short encrypted note associated with the English
composer Edward Elgar and addressed to Dora Penny, whom Elgar nicknamed
"Dorabella." The message is famous because it uses a compact alphabet of curved
symbols rather than ordinary letters, and because no universally accepted
solution has been established.

From a computational perspective, the cipher is attractive because it is small
enough to model exactly but ambiguous enough to create a large combinatorial
search space. That makes it a useful case study for hybrid cryptanalysis:
symbolic constraints can rule out impossible mappings, while statistical,
linguistic, neural, multi-agent, and quantum-inspired methods can prioritize
the most plausible remaining branches.

## 📊 Results so far

The current framework has produced measurable search progress, but it has not
produced a validated decipherment. Percentages below describe internal candidate
coverage or lexical quality under the solver's constraints; they should not be
read as proof that the same percentage of the historical plaintext has been
solved.

| Experiment | Phase | Best observed result | What it means |
| --- | --- | ---: | --- |
| Integrated local search | Quantum-hybrid (legacy) | ~85.7% structural coverage | The symbolic engine can fill a large portion of the cipher while preserving strict consistency rules. |
| Semantic scoring pass | Quantum-hybrid (legacy) | ~57.1% semantic coverage | Fluent English remains the hard bottleneck; many high-coverage candidates are still linguistically weak. |
| IBM Quantum Runtime smoke tests | Quantum-hybrid (legacy) | <50% coverage in short runs | Real QPU execution is working, but current hardware acts as a uniform sampler rather than a full-message oracle. |
| **56-Agent Neuro-Symbolic Swarm** | **Agentic AI (current)** | **100% structural fill (87/87 bijection-valid; no fluent English solution yet); ~85–93% Tier-1 lexical share + local Ollama semantic tribunal** | Separating exact backtracking verification from tiered English fluency, evolutionary repair, and an adversarial tribunal (with optional local Ollama / Gemini semantic veto) eliminates unparsed gaps and isolates structural constraint tensions across hypothesis modes. |

Main conclusions:

- strict bijection and rotating alphabets remain first-class, non-negotiable
  constraints across both the legacy and agentic architectures;
- ambiguous symbol orientations are now validated with **exact backtracking**
  rather than greedy single-branch selection, preventing false rejections;
- quantum execution was technically integrated through Qiskit Aer and IBM
  Quantum Runtime, but proved ill-suited as the primary search driver for a
  short, semantically constrained cipher;
- the project has now pivoted its active search paradigm to a **56-agent
  neuro-symbolic swarm** combining formal CSP verification, tiered English
  modeling, evolutionary alphabet repair, adversarial critique, and automated
  ablation stress-testing;
- integrating **local Ollama LLMs** (e.g. `qwen2.5:3b` on Apple Silicon)
  directly inside the evolutionary loop introduced genuine sentence-level
  semantic judgment: the swarm can now align coherent top-down 1897 English
  phrases under bijection and **explicitly veto disconnected word salads**
  (`REJECTED_WORD_SALAD`) rather than mistaking real dictionary words for
  meaningful prose;
- **honest progress boundary:** while structural fill, bijection soundness,
  lexical cleanliness, bottleneck diagnosis, and word-salad detection all
  improved substantially, **no fluent, validated English decipherment has been
  achieved yet**;
- private hypotheses, candidate plaintexts, and research notes remain
  intentionally excluded from the public repository.

## 🔄 Evolution of approaches: why earlier methods were superseded

The core cryptographic hypotheses documented in this repository (rotating
alphabets, strict per-alphabet bijection, ambiguous symbol orientations, and
separation between hard math and soft semantics) have **not** been discarded.
What changed is the **computational search strategy** used to explore them:

1. **Why pure statistical / genetic / n-gram solvers stalled:** with only 87
   characters split across four rotating alphabets (~22 characters per
   alphabet), character statistics and n-gram frequencies collapse into noisy
   local optima that maximize common letters without forming coherent English.
2. **Why quantum block sampling & lightweight QNNs were superseded as the
   primary engine:**
   - Current public QPUs cannot encode an 87-character semantic Grover oracle;
     in practice, the small block circuits acted as uniform random samplers
     whose outputs still relied on classical filtering.
   - A 4-qubit variational QNN trained on coarse scalar features lacked the
     linguistic discrimination needed to reject dictionary noise (such as rare
     2–4 letter entries from broad wordlists).
3. **Why small, linear LLM loops were insufficient:** a small chain of 2–4
   prompted agents without a formal constraint kernel drifts on lengths,
   misses cross-row symbol couplings, and quickly collapses onto a narrow
   corner of the search space.

These findings motivated moving to a **neuro-symbolic multi-agent
architecture** inspired by collaborative scientific/mathematical discovery
pipelines: an exact formal kernel guarantees zero mathematical violations while
dozens of specialized agents explore, synthesize, critique, falsify, and repair
candidates over a shared Blackboard.

## 🤖 56-agent neuro-symbolic agentic AI swarm

The active architecture under `solvers/dorabella_agents/` organizes **56
distinct specialized agents across 7 divisions** operating in closed-loop
evolutionary cycles:

1. **Division 1 — Cryptographic & Structural Analysts (8 agents):** maps the
   coupled-variable hypergraph across all rotating alphabets, computes AC-3
   domain reductions, audits orientation ambiguity cliques, and automatically
   proves whether any coupled variable creates a local Tier-1 lexical
   bottleneck.
2. **Division 2 — Row Lexical & Pattern Explorers (12 agents):** runs 4
   distinct bijection-exact lexical beam regimes per row (strict Tier-1
   everyday English, action/correspondence verbs, period/social phrasing, and
   broad hybrid beams) using a cached span-matching index.
3. **Division 3 — Period Thematic Hypothesis Generators (12 agents):** explores
   full-cryptogram candidates across 12 distinct 1897 stylistic/thematic
   priors (music, outings/travel, social visits, correspondence, riddles,
   nature, everyday direct English, natural contractions, etc.).
4. **Division 4 — Joint CSP, Evolutionary & Repair Solvers (8 agents):**
   combines coupled-variable-first CSP, multi-directional cross-row bridges,
   meet-in-the-middle tiling intersection, bijection-preserving Simulated
   Annealing, genetic alphabet crossover, and exhaustive 1-symbol Tabu
   hill-climb repair.
5. **Division 5 — Adversarial Linguistic & Historical Critics (6 agents):**
   independently audits every top candidate across Tier-1 everyday vocabulary,
   clause syntax/verb presence, word boundaries, English character n-gram
   phonotactics, period plausibility, and adversarial falsification.
6. **Division 6 — Meta-Coordination, Diversity & Stress-Testing (6 agents):**
   curates the shared Blackboard, prevents beam collapse, diagnoses cross-row
   collision pressure, runs weighted consensus voting, and executes comparative
   ablation stress-tests across controlled hypothesis modes (`strict_h0`,
   `row_wrap_h1`, `orientation_tol_h2`, and `anchor_free_h3`).
7. **Division 7 — Real Semantic LLM Agents (4 agents, Ollama / Gemini / offline):**
   - `A53_SemanticSentenceArchitect`: top-down generator that produces coherent
     1897 English sentences and aligns bijection-valid multi-word phrases onto
     the Blackboard before joint synthesis;
   - `A54_SemanticPhraseRepair`: suggests coherent English phrase replacements
     for weak fragments during each evolutionary cycle, validated by the kernel;
   - `A55_SemanticCoherenceJudge`: scores true sentence-level meaning (0–10)
     and enforces a hard word-salad veto (`REJECTED_WORD_SALAD` below 2.5/10)
     with 44% weight in the consensus tribunal;
   - `A56_HistorianFinalVerdict`: provides an independent 1897 epistolary and
     cryptanalytic summary of the top finalists.

## 🦙 Why local Ollama LLM integration?

Running a multi-round 56-agent swarm against cloud LLM APIs introduces three
practical issues: separate API billing / strict free-tier rate limits, network
latency, and sending private research hypotheses off-device.

Incorporating **local Ollama** (`solvers/dorabella_agents/llm_client.py`)
solves all three while staying realizable on consumer hardware (such as an
Apple Silicon Mac with 8 GB RAM running quantized 3B–4B models like
`qwen2.5:3b` or `llama3.2:3b`):

- **Zero API cost & no rate limits:** agents can generate, repair, and judge
  candidates across repeated evolutionary rounds without quotas or billing;
- **100% local privacy:** private hypotheses and candidate plaintexts never
  leave the researcher's machine;
- **Zero extra Python dependencies:** implemented with Python's standard
  library (`urllib.request`), prompt caching, and a GPU serialization lock so
  local memory stays responsive;
- **True semantic falsification:** even compact 3B models reliably distinguish
  disconnected dictionary "word salad" from coherent English sentences, closing
  the primary blind spot of purely statistical and lexical-lattice scorers.

Cloud Gemini API remains supported as an optional alternative via
`--llm-provider gemini` and the `GEMINI_API_KEY` environment variable, and
`--llm-provider none` keeps the entire 56-agent swarm runnable offline for CI
and fast structural sweeps.

## ⚛️ Why quantum-hybrid search? (Historical & experimental layer)

The legacy quantum-hybrid layer remains preserved in this repository as a
reproducible research baseline and **structured sampling layer**, not as a
claim that a quantum processor can instantly brute-force the entire cipher.
Current public QPUs are powerful research devices, but the full Dorabella
problem still requires global constraints, semantic scoring, and careful
classical orchestration.

Quantum and quantum-inspired methods remain available in `solvers/dorabella/`
for:

- compact block sampling over many letter assignments;
- future Grover-style oracle experiments for constraint-satisfying states;
- hybrid loops where a classical solver prepares small, meaningful subproblems;
- empirical comparison between local sampling, Qiskit Aer, IBM Quantum
  Runtime, and the new 56-agent neuro-symbolic swarm.

In both layers of this repository, the symbolic engine remains the source of
truth: no candidate—whether from a quantum sampler or an AI agent—is accepted
unless it satisfies the bijection and orientation rules.

## 🔎 What this project does

The Dorabella cipher is modeled as a sequence of oriented symbols arranged in
three rows. Both the legacy and agentic frameworks treat the transcription as a
constrained search problem:

- symbols may have one or more orientation interpretations;
- four substitution alphabets rotate by global position;
- every alphabet is validated as a strict bijection;
- ambiguous symbol readings are propagated consistently with exact backtracking;
- candidate plaintexts are scored with a strictly tiered English lexicon,
  grammar/clause checks, period plausibility, and multi-critic adversarial
  consensus;
- controlled diagnostic modes (`strict_h0`, `row_wrap_h1`,
  `orientation_tol_h2`, `anchor_free_h3`) allow systematic ablation testing of
  structural assumptions;
- repeated runs write auditable JSON reports and Markdown dossiers.

The repository intentionally ships with a neutral public skeleton. Private
plaintext hypotheses, anchors, notes, and generated reports are excluded from
version control.

## 🧱 Architecture

```text
scripts/
  run_agentic_swarm.py       56-agent neuro-symbolic swarm orchestrator CLI
  run_quantum_solver.py      Legacy quantum-hybrid solver wrapper
  run_qnn_cycles.py          Legacy repeated memory/QNN cycles with JSON reports
  run_phrase_solver.py       Legacy phrase-first search experiment

solvers/dorabella_agents/
  cipher_kernel.py           Exact 4-alphabet bijection, AC-3, backtracking & H0-H3 modes
  lexicon_engine.py          Tiered everyday/1897 English lexicon, Viterbi DP & fluency model
  llm_client.py              Zero-dependency local Ollama & optional Gemini LLM client
  blackboard.py              Thread-safe shared Blackboard, critiques, votes & diagnostics
  agents.py                  56 specialized agents across 7 divisions + live semantic LLM loop
  orchestrator.py            Multi-round parallel evolutionary loop & dossier generator

solvers/dorabella/
  dorabella_data.py          Public transcription, alphabet cycle, private config hook
  dorabella_constraints.py   Symbol parsing, normalization, bijection checks
  dorabella_quantum.py       Local, Qiskit Aer, and IBM Runtime block samplers
  dorabella_qnn.py           Lightweight variational quantum policy components
  dorabella_lexical_lattice.py
                             Whole-cryptogram lexical lattice under bijection
  dorabella_word_inference.py
                             Word-window priors and fragment inference
  dorabella_semantics.py     Tokenization, grammar, and semantic scoring
  dorabella_memory.py        Persistent candidate/rejection memory
  dorabella_memory_ai.py     Neural feedback and replay-buffer learning

tests/
  test_agentic_swarm.py      Verification suite for 56-agent roster, kernel & bijection soundness
```

## 🧠 Core ideas

### Strict bijection

The solver never accepts a candidate that maps one symbol to multiple letters
inside the same rotating alphabet, or maps two symbols to the same canonical
letter inside that alphabet. This is the core mathematical rule of the project.

### Rotating alphabets

Positions are assigned to one of four alphabets by global index. The symbolic
layer validates assignments against this rotation before semantic scoring or
agentic synthesis is allowed to influence search.

### Ambiguous orientation & exact backtracking

Some symbols admit multiple orientation readings. The kernel keeps those
possibilities explicit, propagates forced consequences, and validates complete
candidates via exact backtracking over ambiguous positions.

### Tiered lexical discrimination & adversarial tribunal

Rather than treating every word in an unabridged dictionary equally, the
agentic lexicon separates high-frequency everyday/Victorian English (Tier 1)
from rarer dictionary entries (Tier 2), bans obscure 2-letter noise, and
subjects finalists to 6 independent critics before consensus ranking.

### Lexical lattice & active memory (legacy baseline)

The legacy lexical lattice proposes word-level paths across each row and across
the whole cryptogram under the same bijection engine, while persistent JSON
memory tracks rejections, symbol-letter tendencies, neural replay data, and QNN
training summaries.

### Quantum runtime integration (legacy baseline)

The quantum module supports `local`, `qiskit-aer`, and `ibm-runtime` (with
backend-specific transpilation) as a block sampler, while the symbolic and
semantic layers remain responsible for global consistency.

## 🔐 Private hypotheses

Private hypotheses should live in a local file that is intentionally ignored by
git:

```text
solvers/dorabella/dorabella_private_data.py
```

Use `solvers/dorabella/dorabella_private_data.example.py` as a template. Both
the legacy solvers and the new 56-agent swarm automatically load this local
file when present, keeping research assumptions out of the public repository
while preserving a fully reproducible algorithmic framework.

## ⚙️ Installation

Python 3.10+ is recommended. The 56-agent neuro-symbolic swarm runs with the
Python standard library alone (plus `/usr/share/dict/words` when available on
macOS/Linux); optional packages are only needed for the legacy Qiskit/IBM
Runtime experiments.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

For IBM Quantum Runtime (legacy experiments):

```bash
pip install -U qiskit-ibm-runtime
```

## 🚀 Usage

### 1. Run the 56-agent neuro-symbolic swarm (recommended)

Run the 56-agent swarm with comparative hypothesis stress-testing across all
diagnostic modes:

```bash
python scripts/run_agentic_swarm.py \
  --mode strict_h0 \
  --rounds 2 \
  --budget-scale 0.85 \
  --stress-tests
```

Run a deeper evolutionary search on a specific mode:

```bash
python scripts/run_agentic_swarm.py \
  --mode strict_h0 \
  --rounds 4 \
  --budget-scale 1.5
```

Run with a **local Ollama LLM** (free, offline, private — e.g. `qwen2.5:3b` on Apple Silicon) for top-down semantic sentence generation, semantic repair, and word-salad veto inside the evolutionary loop:

```bash
ollama pull qwen2.5:3b
python scripts/run_agentic_swarm.py \
  --mode strict_h0 \
  --rounds 2 \
  --budget-scale 0.85 \
  --llm-provider ollama \
  --llm-model qwen2.5:3b
```

Optionally enable live Gemini reasoning agents in Division 7 (API key read only
from environment variables):

```bash
export GEMINI_API_KEY="your-key"
python scripts/run_agentic_swarm.py \
  --mode strict_h0 \
  --rounds 3 \
  --budget-scale 1.0 \
  --llm-provider gemini \
  --llm-model gemini-2.5-flash
```

Run the verification test suite:

```bash
python -m unittest tests/test_agentic_swarm.py -v
```

### 2. Legacy quantum-hybrid & QNN workflows

Inspect the model without running a search:

```bash
python scripts/run_quantum_solver.py --dry-run
```

Run a local bounded QNN cycle search:

```bash
python scripts/run_qnn_cycles.py \
  --cycles 1 \
  --cycle-minutes 5 \
  --quantum-mode local \
  --memory reports/local_memory.json \
  --report reports/local_report.json
```

Run with Qiskit Aer:

```bash
python scripts/run_qnn_cycles.py \
  --cycles 1 \
  --cycle-minutes 5 \
  --quantum-mode qiskit-aer \
  --shots 128 \
  --memory reports/aer_memory.json \
  --report reports/aer_report.json
```

Run a small IBM Quantum Runtime smoke test:

```bash
export IBM_QUANTUM_TOKEN="..."
export IBM_QUANTUM_INSTANCE="..."

python scripts/run_qnn_cycles.py \
  --cycles 1 \
  --cycle-minutes 1 \
  --quantum-mode ibm-runtime \
  --backend ibm_fez \
  --ibm-instance "$IBM_QUANTUM_INSTANCE" \
  --shots 8 \
  --block-size 1 \
  --no-lexical-lattice \
  --global-refine-seconds 0 \
  --memory reports/ibm_smoke_memory.json \
  --report reports/ibm_smoke_report.json
```

## 📊 Reports

Reports (`reports/*.json`) and Markdown dossiers (`reports/*.md`) are generated
locally and excluded from git. Swarm dossiers include:

- structural bottleneck diagnostics from the formal kernel;
- top strictly bijection-valid candidates with consensus verdicts;
- per-critic audit breakdowns across all 6 linguistic/historical dimensions;
- comparative stress-test tables across diagnostic hypothesis modes;
- full 56-agent roster and activity statistics.

## 🛡️ Security

Do not commit API keys, notebook outputs, private notes, generated reports, or
private hypothesis files. The included `.gitignore` excludes these by default.

## 🧪 Status

This is an active research codebase designed to support systematic, auditable
experiments—not to assert a final plaintext. Contributions should preserve the
strict separation between:

1. hard cryptographic constraints;
2. private hypotheses;
3. multi-agent synthesis and adversarial critique;
4. semantic ranking;
5. legacy quantum sampling baselines;
6. generated experimental evidence.
