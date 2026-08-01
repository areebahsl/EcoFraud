# EcoFraud Multi-Agent Fraud Detection Demo

EcoFraud is a local fraud detection simulation built around the IEEE-CIS Fraud Detection dataset. It demonstrates how multiple specialist agents can review the same transaction, produce independent evidence, coordinate through an auction-style decision process, and then generate a final decision with an explanation.

The project includes both a console demo and a Streamlit user interface. The Streamlit interface is the recommended way to run the demo because it shows the full sequence visually: transaction selection, analysis timeline, agent evidence, risk breakdown, auction coordination, runtime logs, and final decision.

This project is intended for research, education, and demonstration. It is not a production fraud prevention system and should not be used as the only source for real financial, compliance, or security decisions.

## Workflow Overview

The full demo workflow starts with the local dataset and ends with an explainable fraud decision. The Streamlit UI controls the user interaction, while the core Python engine loads data, enriches the selected transaction, runs the agents, coordinates the auction, and returns the final result.

![EcoFraud workflow diagram](docs/workflow-diagram.svg)

Reading the diagram from top to bottom:

1. The user starts in the Streamlit UI.
2. The app loads the IEEE-CIS data and optional identity file.
3. The selected transaction is enriched with graph features.
4. The four specialist agents run one after another.
5. The auction coordinator combines the agent bids and votes.
6. The decisioner produces the final explanation.
7. The UI renders the timeline, evidence, risk breakdown, auction details, logs, and final decision.

## What The Demo Shows

The demo answers one main question:

> Given a transaction record, how would a group of fraud analysis agents reason about it, and how would their evidence combine into a final decision?

The system follows this sequence:

1. Load a sample from the IEEE-CIS transaction data.
2. Let the user choose one transaction or multiple transactions.
3. Add simple graph-style card risk features to the selected transaction.
4. Run specialist agents one by one.
5. Combine the agent bids and votes through the auction coordinator.
6. Run the final decisioner after the auction.
7. Show the final action: `APPROVE`, `REVIEW`, or `DECLINE`.

The auction and final decision always happen last because they depend on the evidence produced by the specialist agents.

## Project Files

| File or folder | Purpose |
| --- | --- |
| `streamlit_app.py` | Main modern UI demo. This is the recommended entry point. |
| `LLM_NATIVE_KDD_READY_COMPLETE.py` | Core fraud detection engine, dataset loader, agents, auction coordinator, and console demo. |
| `demo_presentation.py` | Supporting presentation/demo script. |
| `requirements.txt` | Python dependencies required by the project. |
| `bootstrap_and_run.sh` | First-run setup and launch script for macOS and Linux. |
| `bootstrap_and_run.ps1` | First-run setup and launch script for Windows PowerShell. |
| `bootstrap_and_run.bat` | Windows launcher that runs the PowerShell setup script. |
| `ieee-fraud-detection/` | Local dataset folder. |
| `artifacts/` | Generated graph feature cache. This is created automatically. |

## System Requirements

The app needs:

- Python 3.9 or newer.
- Ollama for local LLM inference.
- The `llama3.2` Ollama model.
- Python packages from `requirements.txt`.
- The IEEE-CIS data files in `ieee-fraud-detection/`.

The bootstrap scripts are designed to check and configure these pieces for the user.

## Quick Start

### macOS or Linux

From the project folder:

```bash
./bootstrap_and_run.sh
```

If the terminal says the file is not executable, run this once:

```bash
chmod +x bootstrap_and_run.sh
./bootstrap_and_run.sh
```

### Windows

From the project folder, run:

```bat
bootstrap_and_run.bat
```

You can also run the PowerShell script directly:

```powershell
.\bootstrap_and_run.ps1
```

```powershell 2
powershell -ExecutionPolicy Bypass -File .\bootstrap_and_run.ps1
```
After startup, open:

```text
http://localhost:8501
```

## What The Bootstrap Script Does

The first-run script is designed for users who do not want to configure the project manually.

It checks:

- Whether Python is installed.
- Whether the Python version is new enough.
- Whether a virtual environment exists.
- Whether all Python dependencies are installed.
- Whether the required dataset file exists.
- Whether Ollama is installed.
- Whether the Ollama service is running.
- Whether the `llama3.2` model is available.
- Whether Streamlit can launch the UI.

Then it starts the app.

The script may download Python, Python packages, Ollama, and the Ollama model when they are missing. That requires internet access on the first run.

## Manual Setup

Use this option if you prefer to run each setup step yourself.

### 1. Create a virtual environment

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Python dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Start Ollama

Install Ollama from:

```text
https://ollama.com
```

Then start the Ollama service and pull the model:

```bash
ollama serve
ollama pull llama3.2
```

If `ollama serve` is already running, keep it running and use another terminal for the next command.

### 4. Run the Streamlit UI

```bash
streamlit run streamlit_app.py
```

Open:

```text
http://localhost:8501
```

### 5. Run the console demo

The original console demo is still available:

```bash
python LLM_NATIVE_KDD_READY_COMPLETE.py
```

The Streamlit app is recommended for presentation because it gives users a clearer walkthrough of the process.

## Stopping The App

In the terminal where Streamlit is running, press:

```text
Ctrl+C
```

If `http://localhost:8501` is still available after that, another Streamlit process is still running.

On macOS or Linux, you can check for Streamlit processes:

```bash
ps aux | grep streamlit
```

On Windows, check Task Manager or run:

```powershell
Get-Process streamlit,python -ErrorAction SilentlyContinue
```

Ollama may keep running separately because it is a local model service. That is normal. To stop the loaded model:

```bash
ollama stop llama3.2
```

On macOS with Homebrew services:

```bash
brew services stop ollama
```

## Data Used By The Project

The project uses the IEEE-CIS Fraud Detection dataset. The dataset is expected to be stored in:

```text
ieee-fraud-detection/
```

Required for the demo:

```text
ieee-fraud-detection/train_transaction.csv
```

Used when available:

```text
ieee-fraud-detection/train_identity.csv
```

Optional files that may also exist in the folder:

```text
ieee-fraud-detection/test_transaction.csv
ieee-fraud-detection/test_identity.csv
ieee-fraud-detection/sample_submission.csv
```

The app loads `train_transaction.csv` and attempts to merge `train_identity.csv` using `TransactionID`. If the identity file is missing, the app still runs using only transaction data.

## Main Transaction Fields

The transaction file contains many anonymized features. The most useful fields for choosing a demo transaction are:

| Field | Meaning | Why it matters in the demo |
| --- | --- | --- |
| `TransactionID` | Unique transaction identifier. | Used to identify the selected record in the UI and logs. |
| `isFraud` | Ground truth label. `1` means fraud, `0` means legitimate. | Lets the demo compare the final decision against the dataset label. |
| `TransactionDT` | Time delta from a reference point. It is not a real calendar timestamp. | Useful for ordering transactions, but not shown as a real date. |
| `TransactionAmt` | Transaction amount. | Used heavily by Sentinel, Behavior, and Compliance agents. |
| `ProductCD` | Product category code. | Used as a product risk signal. |
| `card1` to `card6` | Anonymized card identifiers and card attributes. | Used for card grouping, display, and network risk analysis. |
| `addr1`, `addr2` | Anonymized address-related fields. | Used as location-style context when available. |
| `dist1`, `dist2` | Distance-related anonymized fields. | Large values can be treated as a risk signal. |
| `P_emaildomain` | Purchaser email domain. | Used by Sentinel and Compliance. Disposable or unusual domains can increase risk. |
| `R_emaildomain` | Recipient email domain. | Useful context when available. |
| `C1` to `C14` | Anonymized counting features. | Can represent transaction count patterns. |
| `D1` to `D15` | Anonymized time-difference features. | Can represent recency or timing patterns. |
| `M1` to `M9` | Match flags. | Can indicate whether certain anonymized attributes match. |
| `V1` to `V339` | Vesta engineered anonymized features. | High-dimensional fraud detection signals. These are not shown one by one in the UI because there are many of them. |

## Identity Fields

When `train_identity.csv` is available, it is merged into the transaction table.

| Field | Meaning |
| --- | --- |
| `TransactionID` | Join key used to connect identity rows to transaction rows. |
| `id_01` to `id_38` | Anonymized identity, account, browser, and device-related signals. |
| `DeviceType` | Device category when available, such as desktop or mobile. |
| `DeviceInfo` | Device detail string when available. |

Identity fields help the graph feature step estimate how many devices are connected to a card.

## Graph Features Added By The App

After loading the data, the project creates simple card-level graph features using `card1`.

| Generated feature | Meaning |
| --- | --- |
| `graph_fraud_rate` | Historical fraud rate for the selected card identifier inside the loaded sample. |
| `graph_risk_score` | Card-level risk score derived from observed fraud rate. |
| `card_txn_count` | Number of loaded transactions with the same card identifier. |
| `card_device_count` | Number of unique devices observed for the card when device data exists. |

These features are cached in:

```text
artifacts/graph_risk_scores.pkl
```

The cache is regenerated automatically if it does not exist.

## Choosing A Transaction Record

The UI gives three single-transaction options:

| Option | Behavior |
| --- | --- |
| `Fraud` | Selects the first known fraud transaction in the loaded sample. |
| `Legitimate` | Selects the first known non-fraud transaction in the loaded sample. |
| `Custom` | Opens the sample browser so the user can inspect loaded rows before selecting one. |

The `Custom` option is best when you want to understand the data before running the agents.

Good demo records often have one or more of these traits:

- High `TransactionAmt`.
- `isFraud = 1`, if you want to demonstrate a known fraud case.
- `isFraud = 0`, if you want to demonstrate a legitimate case.
- Unusual or missing `P_emaildomain`.
- Repeated card usage through `card1`.
- Higher `graph_fraud_rate`.
- Higher `card_device_count`.
- Product codes that produce different behavior in the agents.

The displayed sample index is the row position in the currently loaded sample. It is not the same thing as `TransactionID`.

## Single Transaction Review

Single mode runs one selected transaction through the full simulation.

The screen is organized like this:

1. Demo controls in the sidebar.
2. Selected transaction summary.
3. Data and agent guide.
4. Analysis timeline.
5. Agent evidence cards.
6. Risk breakdown table.
7. Auction section.
8. Final decision.
9. Runtime logs, if enabled.

When the user clicks `Run Analysis`, the app runs the process in sequence. It does not calculate the auction or final decision before the agents finish.

## Batch Transaction Review

Batch mode lets the user select multiple rows from the loaded sample.

The app runs each selected transaction sequentially. For each transaction, the result contains the same sections as single mode:

- Analysis Timeline.
- Agent Evidence.
- Risk Breakdown.
- Auction.
- Final Decision.

Batch mode also includes a summary table with:

- Sample index.
- Transaction ID.
- True label.
- Final action.
- Risk score.
- Fraud score.
- Auction winner.
- Latency.
- Correctness against the dataset label.

## Agent Workflow

The fraud detection simulation uses four specialist agents, one auction coordinator, and one final decisioner.

### Step 1: Sentinel Agent

Agent name in the code:

```text
Sentinel
```

Purpose:

Sentinel performs the first-pass transaction review. It looks at direct transaction signals that a fraud analyst would commonly inspect first.

Signals:

- `TransactionAmt`
- `ProductCD`
- `card1`
- `P_emaildomain`
- `dist1`

Output:

- Recommendation: `approve`, `review`, or `decline`.
- Confidence.
- Risk score.
- Reasoning.
- Key factors.
- Auction bid.
- Latency.

Example dialog:

```text
Sentinel: The transaction amount is elevated and the distance field is unusual. I recommend REVIEW with medium confidence.
```

### Step 2: Network Analyzer

Agent name in the code:

```text
NetworkAnalyzer
```

Shown in the app timeline as:

```text
Network
```

Purpose:

Network Analyzer reviews card-level graph patterns. Instead of only looking at the selected transaction, it asks whether the card is connected to suspicious historical behavior in the loaded sample.

Signals:

- `graph_fraud_rate`
- `graph_risk_score`
- `card_txn_count`
- `card_device_count`

Output:

- Recommendation.
- Confidence.
- Risk score.
- Reasoning.
- Key factors.
- Auction bid.
- Latency.

Example dialog:

```text
Network Analyzer: This card has a higher observed fraud rate in the loaded sample, so I increase the risk and recommend REVIEW.
```

### Step 3: Behavior Analyst

Agent name in the code:

```text
BehaviorAnalyst
```

Shown in the app timeline as:

```text
Behavior
```

Purpose:

Behavior Analyst checks whether the amount and product pattern looks ordinary or suspicious.

Signals:

- `TransactionAmt`
- `ProductCD`

Output:

- Recommendation.
- Confidence.
- Risk score.
- Reasoning.
- Key factors.
- Auction bid.
- Latency.

Example dialog:

```text
Behavior Analyst: The amount is high for this product pattern. I recommend REVIEW because the behavior is not clearly safe or clearly fraudulent.
```

### Step 4: Compliance Officer

Agent name in the code:

```text
ComplianceOfficer
```

Purpose:

Compliance Officer checks policy and regulatory-style risk. This does not mean the demo performs real legal compliance. It simulates how a compliance-focused reviewer might flag high-value, unusual, or policy-sensitive transactions.

Signals:

- `TransactionAmt`
- `P_emaildomain`
- `addr1`
- `ProductCD`

Output:

- Recommendation.
- Confidence.
- Risk score.
- Reasoning.
- Key factors.
- Auction bid.
- Latency.

Example dialog:

```text
Compliance Officer: No major compliance threshold is triggered, so I recommend APPROVE from a policy perspective.
```

### Step 5: Auction Coordinator

Component name in the code:

```text
AuctionCoordinator
```

Purpose:

The auction coordinator combines the agents' evidence. Each agent has a bid based on its risk score and confidence:

```text
bid = risk_score * confidence
```

The auction identifies the strongest signal, counts all recommendations, computes a weighted average risk, and chooses an initial action.

Important behavior:

- The highest bid wins the auction.
- The weighted risk uses all agents, not only the winner.
- The vote distribution is kept for transparency.
- If only one agent wants `DECLINE` and the other agents do not, the system can downgrade that result to `REVIEW` to avoid one aggressive agent deciding alone.

Example dialog:

```text
Auction Coordinator: Network has the highest bid, but the full vote distribution is mixed. I choose REVIEW instead of an automatic DECLINE.
```

### Step 6: Decisioner

Agent name in the code:

```text
Decisioner
```

Purpose:

Decisioner runs last. It reads the auction output and all agent evidence, then creates the final explanation.

Signals:

- Auction winner.
- Winning bid.
- Weighted risk.
- Agent votes.
- Each agent's reasoning.
- Each agent's key factors.

Output:

- Final justification.
- Strongest factor.
- Decision confidence: `high`, `medium`, or `low`.
- Calibrated fraud score.
- Fraud confidence.
- Decisioner latency.

Example dialog:

```text
Decisioner: The final action is REVIEW. The strongest factor is card-level network risk, but the agents do not fully agree, so manual review is the most responsible decision.
```

## Complete Simulation Dialog

This is an example of how the full review should be understood. The exact wording can change because the LLM may generate different explanations.

```text
User: I selected sample index 812 and clicked Run Analysis.

System: Loading the selected transaction and graph features.

Sentinel: I reviewed amount, product, card, email, and distance. My recommendation is REVIEW.

Network Analyzer: I reviewed the card's fraud rate, transaction count, and device count. My recommendation is DECLINE.

Behavior Analyst: I reviewed the amount and product pattern. My recommendation is REVIEW.

Compliance Officer: I reviewed policy-style risk signals. My recommendation is APPROVE.

Auction Coordinator: I calculated each bid from risk and confidence. Network has the strongest bid, but the votes are mixed. The auction action is REVIEW.

Decisioner: I reviewed all evidence after the auction. The final decision is REVIEW because the network signal is important, but the group does not have enough consensus for a confident decline.
```

## Understanding The Scores

### Recommendation

Each agent recommends one of:

| Recommendation | Meaning |
| --- | --- |
| `approve` | The agent sees low enough risk. |
| `review` | The agent sees uncertainty or moderate risk. |
| `decline` | The agent sees high risk. |

### Risk Score

The risk score is a number from `0.0` to `1.0`.

| Range | General interpretation |
| --- | --- |
| `0.00` to `0.30` | Lower risk. |
| `0.31` to `0.60` | Mixed or moderate risk. |
| `0.61` to `1.00` | Higher risk. |

### Confidence

Confidence is a number from `0.0` to `1.0`.

It means how strongly the agent supports its own recommendation. A high risk score with low confidence should be interpreted more carefully than a high risk score with high confidence.

### Bid

The bid is used by the auction coordinator.

```text
bid = risk_score * confidence
```

A high bid means the agent sees risk and is confident about that risk.

### Fraud Score

The final fraud score is calculated by the Decisioner using:

- Auction weighted risk.
- Agent vote majority.
- Auction winner risk.

It is shown as a calibrated summary score for the final result.

## Runtime Logs

Enable `Show runtime logs` in the sidebar to see:

- Startup logs.
- Dataset loading messages.
- Agent execution messages.
- Captured model or fallback output.
- Agent recommendation, risk, confidence, bid, latency, and reasoning.
- Auction winner and vote distribution.
- Final decisioner explanation.

Logs can be downloaded from the app for debugging or presentation records.

## Ollama And Fallback Behavior

The agents are designed to use Ollama locally through:

```text
http://localhost:11434
```

Default model:

```text
llama3.2
```

If Ollama is not available or the model does not return valid JSON, the code uses local fallback heuristics so the demo can still continue. This makes the demo more reliable during presentations, but LLM explanations are better when Ollama is running correctly.

## Troubleshooting

### `ModuleNotFoundError: No module named 'numpy'`

This means the active Python environment does not have the required dependencies.

Fix it by running the bootstrap script again, or manually run:

```bash
python -m pip install -r requirements.txt
```

Also make sure your IDE or terminal is using the project's virtual environment.

### Streamlit is still available after pressing Ctrl+C

Another Streamlit process is probably still running. Stop the remaining Python or Streamlit process from the terminal, Task Manager, or Activity Monitor.

### Ollama is not running

Start Ollama:

```bash
ollama serve
```

Then pull the model:

```bash
ollama pull llama3.2
```

### Port 8501 is already in use

Run the app on a different port.

macOS/Linux:

```bash
PORT=8502 ./bootstrap_and_run.sh
```

Windows PowerShell:

```powershell
$env:PORT=8502
.\bootstrap_and_run.ps1
```

Then open:

```text
http://localhost:8502
```

### Dataset file is missing

Make sure this file exists:

```text
ieee-fraud-detection/train_transaction.csv
```

The identity file is useful but optional:

```text
ieee-fraud-detection/train_identity.csv
```

### Windows script is blocked

Use the batch launcher:

```bat
bootstrap_and_run.bat
```

It runs the PowerShell script with an execution policy override for this launch.

## Recommended Demo Script

Use this flow when presenting the project:

1. Start the app with the bootstrap script.
2. Open `http://localhost:8501`.
3. Keep the sample size at `1000` for a fast first demo.
4. Open the guide section and explain the data fields.
5. Choose `Fraud` and run a single analysis.
6. Walk through the timeline from Sentinel to Decisioner.
7. Open Agent Evidence and compare each agent's reasoning.
8. Explain the Risk Breakdown table.
9. Explain why the Auction happens before the Final Decision.
10. Show the Final Decision and compare it with the dataset label.
11. Switch to `Custom` and browse the loaded sample.
12. Select a different transaction and run again.
13. Switch to `Batch` mode and run multiple selected transactions.

## Expected User Learning Outcome

After using the demo, a user should understand:

- What data fields are available in the IEEE-CIS transaction sample.
- How to choose a transaction record for review.
- What each agent is responsible for.
- Why different agents may disagree.
- How risk, confidence, and bid are connected.
- How the auction combines evidence.
- Why the final decision is rendered last.
- How to read the final action, fraud score, and justification.

## Limitations

- The data is anonymized, so many fields do not have real-world names.
- The graph features are simple card-level summaries, not a full production graph model.
- The local LLM can produce variable wording.
- Fallback heuristics are used when Ollama is unavailable or produces invalid JSON.
- The LightGBM baseline in the console script is optional and may be unavailable if LightGBM is not installed.
- The Streamlit demo is built for explanation and presentation, not production fraud operations.

## Privacy And Local Execution

The main analysis runs locally. The app uses local files and local Ollama inference. During first setup, the bootstrap script may contact package repositories, installer sources, and Ollama model downloads. After dependencies and the model are installed, the fraud review itself does not require sending transaction data to an external LLM API.
