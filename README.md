# EcoFraud — Sanity Checks for Agent-Level Attribution

Research software accompanying **“Sanity Checks for Agent-Level Attribution in Multi-Agent LLM Fusion”**, by Areebah Shakeel, Ahmad Alomari, Mariofanna Milanova, and Abdurrahman Elfikky.

EcoFraud provides dataset adapters, local view-specific LLM collection, cached replay, and an attribution audit for four fraud dataset families. Its research workflow implements confidence-weighted fusion, explicit coalition games, exact four-agent Shapley values, and leave-one-out influence. A separate Streamlit application retains the earlier auction demonstration.

**Artifact status:** the commands below run the implemented workflow. Manuscript result tables are **not reproduced or bundled** here. Fresh LLM collection, verification of experimental protocols, and the pending checks below are required before treating this repository as a validated reproduction of the paper. An offline smoke run verifies software plumbing; it supplies no empirical LLM results.

## Architecture

![EcoFraud attribution audit architecture](docs/workflow-diagram.svg)

*Figure 1. Dataset-specific adapters expose label-free views to four agents. Their cached outputs support fusion, coalition games, exact attribution, and replay-based diagnostics. Missing evidence produces explicit abstention. The diagram describes the research CLI; the auction UI follows the legacy workflow.*

## Installation

Use Python **3.10 or later**. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The Python environment runs the data checks, replay audits, and offline smoke workflow without Ollama. For LLM collection, install [Ollama](https://ollama.com), start its service, and download a model:

```bash
ollama serve
```

In a second terminal:

```bash
ollama pull qwen2.5:14b
# For a separate backbone experiment:
ollama pull llama3.1:8b
```

The research default is `qwen2.5:14b`, matching the primary backbone named in the manuscript. Hardware requirements depend on model quantization and context length; select a model that fits your machine and record that choice. The legacy UI defaults to `llama3.2` (`ollama pull llama3.2`).

## Prepare the datasets

The local data directory is **`datasets/`**. CSVs are excluded from Git because of their size and distribution terms. A fresh clone contains only `.gitkeep` to preserve the directory. Download the files yourself from the original sources; sign in to Kaggle and accept any applicable competition rules or dataset terms. Extract archives before copying files. Keep original filenames, including spaces in BAF variant names. Do not nest extracted files in extra subdirectories.

| Dataset family | Download source | Files to place directly in `datasets/` |
| --- | --- | --- |
| IEEE-CIS | [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data?select=train_transaction.csv) | `train_transaction.csv`, `train_identity.csv`, `test_identity.csv`, `sample_submission.csv` |
| Sparkov | [Credit Card Transactions Fraud Detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection?select=fraudTrain.csv) | `fraudTrain.csv`, `fraudTest.csv` |
| PaySim | [Synthetic Financial Datasets for Fraud Detection](https://www.kaggle.com/datasets/ealaxi/paysim1) | `PS_20174392719_1491204439457_log.csv` |
| BAF | [Bank Account Fraud Dataset Suite, NeurIPS 2022](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022/data) | `Base.csv`, `Variant I.csv`, `Variant II.csv`, `Variant III.csv`, `Variant IV.csv`, `Variant V.csv` |

Expected layout:

```text
datasets/
├── .gitkeep
├── train_transaction.csv
├── train_identity.csv
├── test_identity.csv
├── sample_submission.csv
├── fraudTrain.csv
├── fraudTest.csv
├── PS_20174392719_1491204439457_log.csv
├── Base.csv
├── Variant I.csv
├── Variant II.csv
├── Variant III.csv
├── Variant IV.csv
└── Variant V.csv
```

Check all 13 requested files:

```bash
python -m ecofraud.research check-data
```

This reports presence per file and exits nonzero if any requested file is absent. Schema validation happens when each dataset is loaded. IEEE research uses labeled training transactions and optionally joins `train_identity.csv` by `TransactionID`; the identity join is validated as one-to-one. `test_identity.csv` and `sample_submission.csv` are included in the inventory but are **not evaluation data**: neither provides labeled test transactions. `test_transaction.csv` is not required by this artifact. Sparkov's `fraudTest.csv` can be selected with `--split test`; each invocation partitions its chosen source independently. BAF variants are separate experiments and are never concatenated with Base.

## Run the research workflow

### 1. Smoke check without model inference

```bash
python -m ecofraud.research collect --dataset ieee --rows 1000 --cases 5 --offline --output runs/ieee-smoke
python -m ecofraud.research audit --run runs/ieee-smoke
```

Offline collection emits explicit `offline` records with zero confidence for available views. Missing views are marked `abstain`. All-abstaining fusion uses the recorded prior. These outputs test file formats and arithmetic, and must not be reported as model performance. Choose a **new output directory** for each collection; existing directories are rejected to prevent mixing runs.

### 2. Collect local LLM outputs

Examples for the four dataset families:

```bash
python -m ecofraud.research collect --dataset ieee --cases 100 --output runs/ieee-qwen-s42
python -m ecofraud.research collect --dataset sparkov --cases 100 --output runs/sparkov-qwen-s42
python -m ecofraud.research collect --dataset paysim --cases 100 --output runs/paysim-qwen-s42
python -m ecofraud.research collect --dataset baf --variant Base.csv --cases 100 --output runs/baf-base-qwen-s42
```

For a variant, use `--variant "Variant I.csv"` through `"Variant V.csv"`. For Sparkov's separate test source, add `--split test` and use a new run directory. For backbone comparisons use `--model llama3.1:8b` with identical source, row limit, case count and seed. For inference seed experiments vary `--seed` and keep `--sample-seed` fixed (default `42`) to preserve case selection.

Defaults: inference and sampling seeds `42`, temperature `0.1`, maximum generation length `800` tokens, local endpoint `http://localhost:11434`, request timeout `180` seconds. All are configurable; see `python -m ecofraud.research collect --help`. Collection uses one common prompt template across datasets and no heuristic fallback. Model errors, malformed schemas and invalid numeric outputs are logged as `failed` with zero confidence. Raw responses and completion stop reasons are retained when returned.

`--cases` is the maximum number sampled **per partition**, not total. The default reads the complete source CSV into memory, computes history, then selects cases. Use `--rows N` for a bounded development run; it reads a file prefix before sorting and **does not** represent a random sample of the full dataset. Full IEEE loads and identity merging require substantial RAM. Collection is sequential and can take a long time on a local model.

### 3. Replay the audit

```bash
python -m ecofraud.research audit --run runs/ieee-qwen-s42
```

Replay performs no new LLM calls. Each run directory contains:

| Artifact | Contents |
| --- | --- |
| `manifest.json` | Source SHA-256 (and IEEE identity hash when used), dataset/source, row count, split boundaries, sampling description, prior, prompt and its hash, model inventory/digests returned by Ollama, decoding settings, seed, Git revision/dirty state, Python/package versions and run mode |
| `outputs.jsonl` | Case ID, original source row, chronology, split, label, four ordered agent outputs, serialized evidence, status, raw response, and latency |
| `audit.json` | Game and estimator settings, calibration maps/status, predictive metrics, audit results and pending checks |
| `attributions.jsonl` | Per-test-case signed exact Shapley vector, unanchored LOO diagnostics, frozen anchor weight and unanchored fusion score |

Collection creates the manifest/cache; audit creates or replaces its two derived reports. Run directories are ignored by Git. Archive the exact code revision and environment with the run outputs when preparing a public artifact; caches can contain data-derived evidence and should be reviewed against source terms before redistribution. The SHA-256 checks link reports to their precise cache and manifest.

### 4. Compare inference seeds or backbones

Collect another run with the same dataset, sample seed, row limit and case count, changing only the intended inference setting. Audit both runs, then:

```bash
python -m ecofraud.research compare --runs runs/ieee-qwen-s42 runs/ieee-llama-s42 --output runs/backbone-comparison.json
```

The comparison rejects mismatched data hashes, prompts, chronology, case IDs, labels or anchor policy, and checks that audits reference current caches. It reports pairwise rank/top-magnitude agreement, attribution dispersion, performance and elicitation. Inspect the recorded configurations to verify that only the intended factors differ. No inference seed or backbone results are claimed until these collections have run.

## Experimental specification

### Dataset views and chronology

| Family | Label | Chronological key | Entity history key | Evidence notes |
| --- | --- | --- | --- | --- |
| IEEE-CIS | `isFraud` | `TransactionDT` | `card1` | Amount/product/distance, preceding card history, available device/email/address fields |
| Sparkov | `is_fraud` | `trans_date_trans_time` | `cc_num` | Amount/category/merchant/geography, preceding card history, selected demographic fields |
| PaySim | `isFraud` | `step` | `nameOrig` | Amount/type and pre-transaction balances; identity/compliance view abstains |
| BAF | `fraud_bool` | `month` | Unavailable | Application/payment/identity signals; network and historical behavior views abstain |

Adapters whitelist evidence fields: targets, source identifiers, PaySim post-transaction balances and `isFlaggedFraud` are excluded from prompts. Entity counts, historical mean amounts and device counts use preceding rows only and no fraud labels. Source row order breaks ties for history; equal timestamps can therefore have ordered history within a timestamp. This is an explicit row-order assumption, especially relevant to BAF months and PaySim steps, rather than a claim of finer timestamp resolution.

Rows are sorted chronologically and partitioned approximately 60% training, 20% calibration, 20% test. Boundaries are chosen near the target fractions while keeping equal timestamps together and reserving at least one complete time block for each partition. Too few distinct times cause a clear error; increase `--rows` or omit it. Training supplies the prior and historical context; no supervised agent model is trained. Natural prevalence is retained in the loaded rows; cases are sampled uniformly without replacement within each partition, without class enrichment or prevalence reweighting. Report loaded and sampled prevalence separately. These choices provide a new documented protocol and do not recreate the manuscript's earlier enriched evaluation sets.

A missing entity or no preceding history yields absent relational/behavioral views. BAF has no persistent entity ID in this adapter: it does not manufacture one by grouping demographic attributes. First observations and unavailable views have confidence zero and no generated rationale. Device counts are historical counts, not a learned graph or k-nearest-neighbor model.

### Fusion, games and attribution

For risks `r_i` and asserted confidences `c_i`, the system fusion is:

```text
S = sum(c_i * r_i) / sum(c_i)
```

The implemented all-abstaining system policy is `S = prior`. The prior is the fraud prevalence of the training partition of the loaded source, not a hardcoded manuscript percentage.

The prior-anchored coalition game is:

```text
v(C) = (c0 * prior + sum_{i in C}(c_i * r_i)) / (c0 + sum_{i in C}(c_i))
v(empty) = prior
sum_i Shapley_i = v(all agents) - prior
```

`c0` is the per-case mean confidence of the original four agents, floored at `1e-6` (configurable with `audit --min-weight`). It is frozen across coalitions and synthetic-player controls. The audit compares `0.25*c0`, `c0`, and `2*c0`; it also compares naive and fixed-denominator additive games. **Naive policy:** every zero-denominator coalition, including the empty coalition, is mapped to the prior, and its undefined count is reported. The anchored full-coalition value differs from the unanchored system score; they are not interchangeable.

Exact Shapley uses all 16 coalitions for the original four agents. Signed values describe movement relative to the prior; top-magnitude comparisons use `argmax(abs(phi))`, with ties resolved by fixed agent order. Spearman correlations use average ranks, with constant-vector cases reported as undefined. LOO uses the paper's unanchored closed form and is null if the remaining total confidence is zero. Attribution measures influence on a frozen score; it does not establish predictive usefulness, causal responsibility, or rationale faithfulness.

### Audit coverage

| Family | Implemented checks | Scope / pending work |
| --- | --- | --- |
| A — Specification | Anchor-weight sensitivity; naive/additive game comparison; per-agent isotonic calibration on recorded calibration cases; test AUROC, average precision, Brier score and 10-bin ECE; training-prior versus sampled-test-prior sensitivity | Calibration requires valid outputs, both label classes and nonconstant risks; unfitted maps are explicitly reported. No claim that calibration necessarily improves metrics. |
| B — Controls | Cross-case permutation of one agent's risk/confidence pairs; exactly zero and vanishing-confidence injected players; label shuffle with frozen-game invariance | Label-shuffle performance approaches chance in expectation, not necessarily in one finite shuffle. Scrambled-evidence utility collection is pending. |
| C — Stability | Permutation sampling with replacement at 2–96 draws, five estimator seeds, exact comparison; repeated subsample attribution shares | Estimator seed results are separate from inference seed stability. Use separate collection seeds and the matched-cache comparison below; independent inference reruns remain unmeasured until collected. |
| D — Elicitation | Distinct risk/confidence counts for valid calls; failed-call rates; abstention/offline counts; standalone performance versus attribution share; confidence versus `-abs(risk-label)` Spearman | Failure rate includes transport and schema errors, not only JSON parsing. Degenerate/one-class samples can make metrics undefined. |
| E — Backbone | Model-selectable collection and separately auditable caches | The `compare` command verifies matched source/split/prompt/case provenance and reports pairwise attribution stability, dispersion, performance and elicitation. Actual model comparisons require fresh collection. |

Before paper submission, collect and archive real model outputs for the intended sampling plan, inspect failure/abstention rates, complete matched-case inference seed/backbone experiments, assess uncertainty and class-prevalence effects, and regenerate manuscript tables from verified outputs. The manuscript also labels BAF provisional and contains bibliography verification placeholders; those are manuscript tasks, not resolved by software smoke tests. No reported manuscript percentages are asserted as outcomes of this implementation.

## Interactive auction demonstration

```bash
ollama pull llama3.2
streamlit run streamlit_app.py
```

Open `http://localhost:8501`. Select IEEE-CIS, Sparkov, PaySim, or BAF in the sidebar; BAF also offers Base and all five variants. Choose a sample size and a single transaction or batch. The UI displays specialist evidence, auction coordination, and a final explanation. A small prefix may contain no fraudulent cases.

This is the legacy demonstration: its prompts, heuristic fallback, auction decision and Decisioner score differ from the research protocol. BAF's unavailable amount is represented by a zero placeholder for legacy compatibility, and native monetary units differ across datasets. Do not use its displayed scores/correctness as the paper's evaluation. `graph_fraud_rate` is retained only as a legacy field name for a **label-free historical amount-deviation proxy**, not a measured fraud rate. Old pickle graph caches are no longer read.

Optional bootstrap launchers remain available:

```bash
./bootstrap_and_run.sh
```

```powershell
.\bootstrap_and_run.ps1
```

Windows also supports `bootstrap_and_run.bat`. Bootstrap checks the default IEEE transaction file and may install Python dependencies, Ollama and `llama3.2`; use manual setup for research runs. Stop Streamlit with `Ctrl+C`. Console demos remain available through `python LLM_NATIVE_KDD_READY_COMPLETE.py` and `python demo_presentation.py`.

## Verification and repository map

```bash
python -m unittest discover -s tests -v
python -m compileall -q ecofraud streamlit_app.py LLM_NATIVE_KDD_READY_COMPLETE.py demo_presentation.py
python -m ecofraud.research check-data
```

See [the validation record](docs/VALIDATION.md) for executed checks and their limits. Tests cover Shapley efficiency, abstention/null-player behavior, vanishing confidence, the naive undefined-coalition policy, LOO algebra, reproducible permutation estimation, invalid numeric outputs, label/future-row leakage prevention, and structural missingness.

```text
ecofraud/data.py          Dataset schemas, historical features and evidence whitelists
ecofraud/attribution.py   Coalition games, exact/MC Shapley and LOO
ecofraud/research.py      Data inventory, collection, provenance and replay CLI
tests/                   Mathematical and adapter regression tests
streamlit_app.py         Interactive legacy auction demo
LLM_NATIVE_KDD_READY_COMPLETE.py  Legacy agent engine and compatibility dataset class
demo_presentation.py     Console presentation
docs/workflow-diagram.svg Publication-oriented vector architecture figure
datasets/                Local CSVs (ignored; .gitkeep tracked)
runs/                    Generated experiment artifacts (ignored)
```

Dependencies in `requirements.txt` specify minimum versions, not a locked environment. Each collection records installed versions. Freeze the tested environment for an archival release with `python -m pip freeze > environment-lock.txt`; retain that file with the associated outputs.

## Troubleshooting

- **Missing CSV:** extract the original download into `datasets/`, preserve filenames, then rerun `check-data`. Use `--data-dir` for another local directory.
- **Missing Python module:** activate `.venv` and run `python -m pip install -r requirements.txt`.
- **Ollama connection/model error:** start the service, pull the requested model and inspect cached `failed` records. Transport failures are never silently replaced by heuristic research outputs.
- **Insufficient chronological partitions:** remove the development row cap or increase it until at least three chronological blocks exist.
- **AUROC/AUPRC null or calibration unfitted:** inspect class counts and valid outputs; increase the sample under a declared protocol. A one-class sample cannot estimate ranking performance.
- **Output directory already exists:** choose a unique run name. Avoid mixing datasets, variants, backbones or sampling plans in one cache.
- **Out of memory:** use `--rows` for development and a sufficiently provisioned machine for complete-source experiments. The loader is not an out-of-core full-data pipeline.

## Citation and use

Cite the manuscript by its title and authors above and identify the code revision and run manifest used. Publication metadata in the manuscript is a draft placeholder; no DOI or acceptance status is claimed. Data remains subject to its original source terms. This repository currently has no software license grant; obtain author permission before redistribution beyond applicable rights. Analyses are research outputs and are not validated production fraud decisions.
