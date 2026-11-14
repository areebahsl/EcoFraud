import contextlib
import io
import time
import traceback
from typing import Any, Dict, List, Tuple

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from ecofraud.data import BAF_FILES

from LLM_NATIVE_KDD_READY_COMPLETE import CompleteLLMNativeEcoFraud, IEEECISDataset


st.set_page_config(
    page_title="EcoFraud Demo",
    layout="wide",
    initial_sidebar_state="expanded",
)


CSS = """
<style>
    :root {
        --panel: #ffffff;
        --ink: #17202a;
        --muted: #5c6670;
        --line: #dce3ea;
        --accent: #0f766e;
        --warn: #b7791f;
        --bad: #b42318;
        --good: #027a48;
        --soft: #f6f8fb;
    }

    .main .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2.5rem;
        max-width: 1440px;
    }

    h1, h2, h3 {
        color: var(--ink);
        letter-spacing: 0;
    }

    .topbar {
        border-bottom: 1px solid var(--line);
        padding: 0.5rem 0 1rem 0;
        margin-bottom: 1rem;
    }

    .eyebrow {
        color: var(--accent);
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        color: var(--muted);
        font-size: 1rem;
        margin-top: -0.4rem;
    }

    .panel {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 1rem;
        min-height: 100%;
    }

    .panel-soft {
        background: var(--soft);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 1rem;
    }

    .label {
        color: var(--muted);
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0;
        margin-bottom: 0.25rem;
    }

    .value {
        color: var(--ink);
        font-size: 1.25rem;
        font-weight: 750;
        line-height: 1.25;
    }

    .pill {
        display: inline-block;
        border-radius: 999px;
        padding: 0.25rem 0.65rem;
        font-size: 0.78rem;
        font-weight: 750;
        border: 1px solid var(--line);
        background: #fff;
    }

    .pill-approve {
        color: var(--good);
        background: #ecfdf3;
        border-color: #abefc6;
    }

    .pill-review {
        color: var(--warn);
        background: #fffaeb;
        border-color: #fedf89;
    }

    .pill-decline {
        color: var(--bad);
        background: #fef3f2;
        border-color: #fecdca;
    }

    .reasoning {
        color: var(--muted);
        line-height: 1.45;
        font-size: 0.92rem;
        min-height: 4.2rem;
    }

    .factor {
        display: inline-block;
        margin: 0.15rem 0.2rem 0.15rem 0;
        border: 1px solid var(--line);
        border-radius: 999px;
        padding: 0.18rem 0.5rem;
        color: var(--muted);
        background: #fff;
        font-size: 0.78rem;
    }

    div[data-testid="stMetricValue"] {
        color: var(--ink);
        font-size: 1.6rem;
    }

    .step-row {
        align-items: stretch;
    }

    .step-panel {
        background: #fff;
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 0.8rem;
        min-height: 9rem;
        height: auto;
        overflow: visible;
    }

    .step-panel .reasoning {
        min-height: 0;
        font-size: 0.76rem;
        line-height: 1.28;
        margin-top: 0.35rem;
        display: -webkit-box;
        -webkit-line-clamp: 3;
        -webkit-box-orient: vertical;
        overflow: hidden;
    }

    .step-panel .value {
        font-size: 0.95rem;
        line-height: 1.15;
    }

    .step-pending {
        color: var(--muted);
        background: var(--soft);
    }

    .step-active {
        border-color: #5eead4;
        box-shadow: 0 0 0 2px rgba(15, 118, 110, 0.08);
    }

    .timeline-card {
        background: #fff;
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 0.8rem;
        min-height: 9rem;
        height: auto;
        overflow: visible;
    }

    .timeline-title {
        color: var(--ink);
        font-size: 0.84rem;
        font-weight: 800;
        line-height: 1.12;
        margin-bottom: 0.42rem;
        overflow-wrap: anywhere;
    }

    .timeline-text {
        color: var(--muted);
        font-size: 0.76rem;
        line-height: 1.25;
        margin-top: 0.45rem;
        display: -webkit-box;
        -webkit-line-clamp: 3;
        -webkit-box-orient: vertical;
        overflow: hidden;
    }

    .timeline-kpi {
        color: var(--ink);
        font-size: 0.78rem;
        font-weight: 750;
        line-height: 1.3;
        margin-top: 0.45rem;
    }

    .timeline-card .pill {
        font-size: 0.68rem;
        padding: 0.16rem 0.42rem;
        white-space: nowrap;
    }

</style>
"""


st.markdown(CSS, unsafe_allow_html=True)


def capture_output(func, *args, **kwargs):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        result = func(*args, **kwargs)
    return result, buffer.getvalue()


def write_log(logs: io.StringIO, message: str = ""):
    timestamp = time.strftime("%H:%M:%S")
    logs.write(f"[{timestamp}] {message}\n")


def write_section_log(logs: io.StringIO, title: str):
    logs.write("\n" + "=" * 80 + "\n")
    write_log(logs, title)
    logs.write("=" * 80 + "\n")


def scroll_to_bottom_once():
    components.html(
        """
        <div style="height:1px;width:1px;"></div>
        <script>
        function scrollToBottom() {
            try {
                const parentWindow = window.parent;
                const parentDocument = parentWindow.document;
                const containers = [
                    parentWindow,
                    parentDocument.scrollingElement,
                    parentDocument.documentElement,
                    parentDocument.body,
                    parentDocument.querySelector('[data-testid="stAppViewContainer"]'),
                    parentDocument.querySelector('[data-testid="stMain"]'),
                    parentDocument.querySelector('section.main'),
                    parentDocument.querySelector('.main')
                ].filter(Boolean);

                containers.forEach((container) => {
                    try {
                        const target = Math.max(
                            parentDocument.body.scrollHeight,
                            parentDocument.documentElement.scrollHeight,
                            container.scrollHeight || 0
                        );
                        if (container === parentWindow) {
                            container.scrollTo({ top: target, behavior: "smooth" });
                        } else {
                            container.scrollTo({ top: target, behavior: "smooth" });
                        }
                    } catch (error) {}
                });
            } catch (error) {}
        }

        [800, 1800, 3000].forEach((delay) => setTimeout(scrollToBottom, delay));
        </script>
        """,
        height=1,
        width=1,
    )


@st.cache_resource(show_spinner=False)
def load_resources(sample_size: int, dataset_name: str = "ieee", variant: str = "Base.csv") -> Tuple[IEEECISDataset, pd.DataFrame, CompleteLLMNativeEcoFraud, str]:
    logs = io.StringIO()
    with contextlib.redirect_stdout(logs):
        dataset = IEEECISDataset(dataset=dataset_name, variant=variant)
        data = dataset.load(sample_size=sample_size)
        system = CompleteLLMNativeEcoFraud(model="llama3.2", enable_baseline=False)
    return dataset, data, system, logs.getvalue()


def action_class(action: str) -> str:
    normalized = str(action or "review").lower()
    if normalized == "approve":
        return "pill-approve"
    if normalized == "decline":
        return "pill-decline"
    return "pill-review"


def format_percent(value: Any) -> str:
    try:
        return f"{float(value) * 100:.1f}%"
    except (TypeError, ValueError):
        return "N/A"


def format_currency(value: Any) -> str:
    try:
        return f"${float(value):,.2f}"
    except (TypeError, ValueError):
        return "$0.00"


def find_default_index(data: pd.DataFrame, mode: str) -> int:
    if mode == "Fraud":
        matches = data.index[data["isFraud"] == 1].tolist() if "isFraud" in data else []
        return int(matches[0]) if matches else 0
    if mode == "Legitimate":
        matches = data.index[data["isFraud"] == 0].tolist() if "isFraud" in data else []
        return int(matches[0]) if matches else 0
    return 0


def render_sidebar_guide():
    with st.expander("Quick Guide", expanded=False):
        st.caption(
            "Pick a transaction type, run the analysis, then read the timeline from left to right. "
            "The detailed sections below explain the agents, risk scores, auction, and final decision."
        )
        st.markdown(
            """
            - `Fraud` selects the first known fraud case in the loaded sample.
            - `Legitimate` selects the first known non-fraud case.
            - `Custom` opens the sample browser so you can inspect rows before choosing.
            - `Runtime logs` exposes the full step-by-step execution trace.
            """
        )


def render_project_guide(data: pd.DataFrame):
    with st.expander("Guide: data, agents, and decision flow", expanded=False):
        overview_tab, data_tab, agents_tab, decision_tab = st.tabs(
            ["Overview", "Data", "Agents", "Decision Flow"]
        )

        with overview_tab:
            st.markdown(
                """
                This demo reviews transactions from the selected dataset. The app loads a sample of
                transactions, enriches each selected transaction with simple card-level graph
                features, runs four specialist fraud agents, combines their outputs with an
                auction coordinator, then asks the decisioner to summarize the final result.

                The UI is organized in the same order: transaction summary, live timeline,
                agent evidence, risk breakdown, auction, and final decision.
                """
            )

        with data_tab:
            cols = st.columns(4)
            cols[0].metric("Loaded rows", f"{len(data):,}")
            cols[1].metric("Columns", f"{len(data.columns):,}")
            if "isFraud" in data:
                fraud_rate = data["isFraud"].mean()
                cols[2].metric("Fraud rate", format_percent(fraud_rate))
                cols[3].metric("Fraud rows", f"{int(data['isFraud'].sum()):,}")
            else:
                cols[2].metric("Fraud rate", "N/A")
                cols[3].metric("Fraud rows", "N/A")

            st.markdown("**Important fields**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Field": "TransactionID",
                            "Meaning": "Unique transaction identifier.",
                            "Used by": "Display and logs",
                        },
                        {
                            "Field": "TransactionAmt",
                            "Meaning": "Native amount units; unavailable for BAF (demo placeholder: zero).",
                            "Used by": "Sentinel, Behavior, Compliance",
                        },
                        {
                            "Field": "ProductCD",
                            "Meaning": "Native product, category or payment type.",
                            "Used by": "Sentinel and Behavior",
                        },
                        {
                            "Field": "P_emaildomain",
                            "Meaning": "Purchaser email domain.",
                            "Used by": "Sentinel and Compliance",
                        },
                        {
                            "Field": "card1/card4/card6",
                            "Meaning": "Card identifiers and card attributes.",
                            "Used by": "Network and transaction display",
                        },
                        {
                            "Field": "DeviceInfo",
                            "Meaning": "Device metadata when available.",
                            "Used by": "Graph feature construction",
                        },
                        {
                            "Field": "isFraud",
                            "Meaning": "Dataset label: 1 means fraud, 0 means legitimate.",
                            "Used by": "Demo correctness check",
                        },
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

            st.markdown("**Graph features added by the app**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Feature": "graph_fraud_rate",
                            "Meaning": "Historical amount-deviation proxy for the selected card identifier in the loaded sample.",
                        },
                        {
                            "Feature": "graph_risk_score",
                            "Meaning": "Label-free amount-deviation proxy using strictly preceding rows.",
                        },
                        {
                            "Feature": "card_txn_count",
                            "Meaning": "Number of strictly preceding rows for the entity.",
                        },
                        {
                            "Feature": "card_device_count",
                            "Meaning": "Number of unique devices observed for the card when device data exists.",
                        },
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

        with agents_tab:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Agent": "Sentinel",
                            "Role": "First-pass transaction feature review.",
                            "Signals": "Amount, product, card, email, distance.",
                        },
                        {
                            "Agent": "Network",
                            "Role": "Card and graph pattern review.",
                            "Signals": "Historical amount deviation, prior entity usage and device counts.",
                        },
                        {
                            "Agent": "Behavior",
                            "Role": "Behavior and purchase pattern review.",
                            "Signals": "Amount, product, transaction timing fields when available.",
                        },
                        {
                            "Agent": "Compliance",
                            "Role": "Policy and regulatory risk review.",
                            "Signals": "High amount, disposable email domains, compliance thresholds.",
                        },
                        {
                            "Agent": "Decisioner",
                            "Role": "Final meta-reasoning over the auction and agent evidence.",
                            "Signals": "All agent votes, winner bid, weighted risk, strongest factor.",
                        },
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
            st.markdown(
                """
                Each agent returns a recommendation, confidence, risk score, reasoning, key factors,
                latency, and bid. When Ollama is unavailable, the code uses local fallback heuristics
                so the demo can still run.
                """
            )

        with decision_tab:
            st.markdown(
                """
                **Risk score** is a 0 to 1 value. Higher means more suspicious.

                **Confidence** is the agent's certainty about its recommendation.

                **Bid** is computed from risk and confidence. The auction uses bids to identify
                the strongest agent signal, while also considering the full vote distribution.

                **Actions**
                - `APPROVE`: likely legitimate.
                - `REVIEW`: uncertain or mixed evidence; send to manual review.
                - `DECLINE`: high-risk transaction.

                **Final decision** appears last because it depends on every previous step:
                all agents must finish, then the auction must combine their evidence, then
                the decisioner can produce the final explanation.
                """
            )


def build_sample_view(data: pd.DataFrame) -> pd.DataFrame:
    preferred_cols = [
        "TransactionID",
        "isFraud",
        "TransactionAmt",
        "ProductCD",
        "P_emaildomain",
        "card1",
        "card4",
        "card6",
        "DeviceInfo",
        "addr1",
        "dist1",
    ]
    visible_cols = [col for col in preferred_cols if col in data.columns]
    sample_view = data[visible_cols].copy()
    sample_view.insert(0, "SampleIndex", data.index.astype(int))
    if "isFraud" in sample_view:
        sample_view["Label"] = sample_view["isFraud"].map({1: "Fraud", 0: "Legitimate"}).fillna("Unknown")
        sample_view = sample_view.drop(columns=["isFraud"])
    return sample_view


def filter_sample_view(sample_view: pd.DataFrame, label_filter: str, search_text: str) -> pd.DataFrame:
    filtered = sample_view
    if label_filter != "All" and "Label" in filtered:
        filtered = filtered[filtered["Label"] == label_filter]
    if search_text.strip():
        query = search_text.strip().lower()
        searchable = filtered.astype(str).apply(
            lambda row: row.str.lower().str.contains(query, na=False).any(),
            axis=1,
        )
        filtered = filtered[searchable]
    return filtered


def render_sample_browser(data: pd.DataFrame, selected_idx: int, mode: str) -> int:
    max_idx = max(len(data) - 1, 0)
    if "sample_browser_selected_index" not in st.session_state:
        st.session_state["sample_browser_selected_index"] = min(int(selected_idx), max_idx)
    st.session_state["sample_browser_selected_index"] = min(
        max(int(st.session_state["sample_browser_selected_index"]), 0),
        max_idx,
    )

    with st.expander("Browse loaded sample", expanded=(mode == "Custom")):
        st.caption("Review the loaded transactions before choosing a custom index. Select one row to use it for the demo.")

        sample_view = build_sample_view(data)
        label_filter = st.segmented_control(
            "Filter rows",
            ["All", "Fraud", "Legitimate"],
            default="All",
            key="sample_browser_filter",
        )
        search_text = st.text_input(
            "Search transaction, email, card, product, or device",
            placeholder="Example: gmail, visa, 2987000",
            key="sample_browser_search",
        )

        filtered = filter_sample_view(sample_view, label_filter, search_text)

        st.caption(f"Showing {len(filtered):,} of {len(sample_view):,} loaded rows.")
        event = st.dataframe(
            filtered,
            width="stretch",
            hide_index=True,
            selection_mode="single-row",
            on_select="rerun",
            key="sample_browser_table",
            column_config={
                "SampleIndex": st.column_config.NumberColumn("Index", help="Use this value as the custom transaction index."),
                "TransactionAmt": st.column_config.NumberColumn("Amount", format="$%.2f"),
                "Label": st.column_config.TextColumn("Label"),
            },
        )

        selected_rows = event.selection.rows if event and event.selection else []
        if selected_rows:
            selected_idx = int(filtered.iloc[selected_rows[0]]["SampleIndex"])
            st.session_state["sample_browser_selected_index"] = selected_idx
            st.success(f"Selected transaction index {selected_idx}.")

        selected_index = int(st.session_state["sample_browser_selected_index"])
        st.metric("Selected transaction index", selected_index)
        selected_preview = sample_view[sample_view["SampleIndex"] == selected_index]
        if not selected_preview.empty:
            st.dataframe(selected_preview, width="stretch", hide_index=True)
        return selected_index


def render_batch_browser(data: pd.DataFrame) -> List[int]:
    with st.expander("Browse loaded sample and choose multiple transactions", expanded=True):
        st.caption("Select one or more rows. Batch mode runs each selected transaction sequentially.")
        sample_view = build_sample_view(data)
        controls = st.columns([0.25, 0.45, 0.3])
        with controls[0]:
            label_filter = st.segmented_control(
                "Filter rows",
                ["All", "Fraud", "Legitimate"],
                default="All",
                key="batch_browser_filter",
            )
        with controls[1]:
            search_text = st.text_input(
                "Search",
                placeholder="Transaction, email, card, product, device",
                key="batch_browser_search",
            )
        with controls[2]:
            max_batch = st.number_input("Max selected to run", min_value=1, max_value=25, value=5, step=1)

        filtered = filter_sample_view(sample_view, label_filter, search_text)
        event = st.dataframe(
            filtered,
            width="stretch",
            hide_index=True,
            selection_mode="multi-row",
            on_select="rerun",
            key="batch_browser_table",
            column_config={
                "SampleIndex": st.column_config.NumberColumn("Index"),
                "TransactionAmt": st.column_config.NumberColumn("Amount", format="$%.2f"),
                "Label": st.column_config.TextColumn("Label"),
            },
        )

        selected_rows = event.selection.rows if event and event.selection else []
        selected_indices = [int(filtered.iloc[row]["SampleIndex"]) for row in selected_rows]
        selected_indices = selected_indices[: int(max_batch)]
        if selected_indices:
            st.success(f"Selected {len(selected_indices)} transaction(s): {', '.join(map(str, selected_indices))}")
        else:
            st.info("Select rows from the table to build the batch.")
        return selected_indices


def render_transaction_summary(txn: Dict[str, Any], sample_index: int):
    amount = format_currency(txn.get("TransactionAmt", 0))
    label = "Fraud" if txn.get("isFraud") == 1 else "Legitimate"
    columns = st.columns(6)
    items = [
        ("Sample Index", sample_index),
        ("Transaction", txn.get("TransactionID", "unknown")),
        ("Amount", amount),
        ("Product", txn.get("ProductCD", "unknown")),
        ("Email", txn.get("P_emaildomain", "unknown")),
        ("True Label", label),
    ]
    for col, (name, value) in zip(columns, items):
        with col:
            st.markdown(
                f"""
                <div class="panel-soft">
                    <div class="label">{name}</div>
                    <div class="value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_agent_card(name: str, evidence: Dict[str, Any]):
    recommendation = str(evidence.get("recommendation", "review")).upper()
    factors = evidence.get("key_factors", []) or []
    factor_html = "".join(f'<span class="factor">{factor}</span>' for factor in factors[:4])
    st.markdown(
        f"""
        <div class="panel">
            <div class="label">{name}</div>
            <div style="margin-bottom: 0.75rem;">
                <span class="pill {action_class(recommendation)}">{recommendation}</span>
            </div>
            <div class="reasoning">{evidence.get("reasoning", "No reasoning available")}</div>
            <div style="margin-top: 0.8rem;">{factor_html}</div>
            <hr style="border: none; border-top: 1px solid #dce3ea; margin: 0.9rem 0;">
            <div class="label">Risk / Confidence / Bid</div>
            <div class="value">
                {format_percent(evidence.get("risk_score"))} / {format_percent(evidence.get("confidence"))} / {float(evidence.get("bid_amount", 0)):.3f}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pending_step(name: str, detail: str = "Waiting for prior step"):
    st.markdown(
        f"""
        <div class="step-panel step-pending">
            <div class="label">{name}</div>
            <div class="reasoning">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_active_step(name: str, detail: str):
    st.markdown(
        f"""
        <div class="step-panel step-active">
            <div class="label">{name}</div>
            <div class="value">Running</div>
            <div class="reasoning">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_auction_card(decision: Dict[str, Any]):
    votes = decision.get("agent_votes", {})
    vote_text = ", ".join(f"{key.upper()}: {value}" for key, value in votes.items()) or "No votes"
    st.markdown(
        f"""
        <div class="panel">
            <div class="label">Auction Coordination</div>
            <div class="value">{decision.get("auction_winner", "N/A")}</div>
            <div class="reasoning">
                Winning bid {float(decision.get("auction_bid", 0)):.3f}.
                Weighted risk {format_percent(decision.get("risk_score"))}.
                Votes: {vote_text}.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_final_decision(decision: Dict[str, Any]):
    action = str(decision.get("action", "REVIEW")).upper()
    st.markdown(
        f"""
        <div class="panel">
            <div style="display: flex; align-items: center; justify-content: space-between; gap: 1rem;">
                <div>
                    <div class="label">Action</div>
                    <div style="margin-top: 0.3rem;">
                        <span class="pill {action_class(action)}">{action}</span>
                    </div>
                </div>
                <div>
                    <div class="label">Risk Score</div>
                    <div class="value">{format_percent(decision.get("risk_score"))}</div>
                </div>
                <div>
                    <div class="label">Latency</div>
                    <div class="value">{float(decision.get("total_latency_ms", 0)):.0f} ms</div>
                </div>
            </div>
            <hr style="border: none; border-top: 1px solid #dce3ea; margin: 1rem 0;">
            <div class="label">Justification</div>
            <div class="reasoning">{decision.get("final_justification", decision.get("reasoning", "No justification available"))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_timeline_agent_card(name: str, evidence: Dict[str, Any]):
    recommendation = str(evidence.get("recommendation", "review")).upper()
    st.markdown(
        f"""
        <div class="timeline-card">
            <div class="timeline-title">{name}</div>
            <span class="pill {action_class(recommendation)}">{recommendation}</span>
            <div class="timeline-kpi">
                Risk {format_percent(evidence.get("risk_score"))}<br>
                Conf {format_percent(evidence.get("confidence"))}<br>
                Bid {float(evidence.get("bid_amount", 0)):.3f}
            </div>
            <div class="timeline-text">{evidence.get("reasoning", "No reasoning available")}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_timeline_auction_card(decision: Dict[str, Any]):
    votes = decision.get("agent_votes", {})
    vote_text = ", ".join(f"{key.upper()} {value}" for key, value in votes.items()) or "No votes"
    st.markdown(
        f"""
        <div class="timeline-card">
            <div class="timeline-title">Auction</div>
            <span class="pill pill-review">WINNER</span>
            <div class="timeline-kpi">
                {decision.get("auction_winner", "N/A")}<br>
                Bid {float(decision.get("auction_bid", 0)):.3f}<br>
                Risk {format_percent(decision.get("risk_score"))}
            </div>
            <div class="timeline-text">{vote_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_timeline_final_card(decision: Dict[str, Any]):
    action = str(decision.get("action", "REVIEW")).upper()
    st.markdown(
        f"""
        <div class="timeline-card">
            <div class="timeline-title">Final Decision</div>
            <span class="pill {action_class(action)}">{action}</span>
            <div class="timeline-kpi">
                Risk {format_percent(decision.get("risk_score"))}<br>
                Fraud {format_percent(decision.get("fraud_score", decision.get("risk_score")))}<br>
                {float(decision.get("total_latency_ms", 0)):.0f} ms
            </div>
            <div class="timeline-text">{decision.get("strongest_factor", "No strongest factor")}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def run_sequential_analysis(
    system: CompleteLLMNativeEcoFraud,
    txn: Dict[str, Any],
    progress_slot,
    step_slots: Dict[str, Any],
) -> Tuple[Dict[str, Any], str]:
    logs = io.StringIO()
    start = time.time()
    agent_results = {}
    write_section_log(logs, "EcoFraud Streamlit analysis started")
    write_log(logs, f"TransactionID: {txn.get('TransactionID', 'unknown')}")
    write_log(logs, f"Amount: {format_currency(txn.get('TransactionAmt', 0))}")
    write_log(logs, f"Product: {txn.get('ProductCD', 'unknown')}")
    write_log(logs, f"Email domain: {txn.get('P_emaildomain', 'unknown')}")
    write_log(logs, f"True label: {'FRAUD' if txn.get('isFraud') == 1 else 'LEGITIMATE'}")

    agent_steps = [
        ("Sentinel", "Checking transaction features", system.sentinel.analyze),
        ("Network", "Reviewing card and graph risk", system.network.analyze),
        ("Behavior", "Inspecting amount and behavioral pattern", system.behavior.analyze),
        ("ComplianceOfficer", "Checking policy and regulatory flags", system.compliance.analyze),
    ]

    for slot in step_slots.values():
        with slot:
            render_pending_step("Queued")

    for index, (name, detail, analyzer) in enumerate(agent_steps, start=1):
        write_section_log(logs, f"Step {index}/6: {name}")
        write_log(logs, detail)
        progress_slot.progress((index - 1) / 6, text=f"Step {index}/6: {name}")
        with step_slots[name]:
            render_active_step(name, detail)
        try:
            evidence, output = capture_output(analyzer, txn)
        except Exception:
            logs.write(traceback.format_exc())
            raise
        if output.strip():
            write_log(logs, "Captured runtime output:")
            logs.write(output.rstrip() + "\n")
        agent_results[name] = evidence
        write_log(logs, f"Recommendation: {evidence.recommendation.upper()}")
        write_log(logs, f"Risk score: {evidence.risk_score:.4f}")
        write_log(logs, f"Confidence: {evidence.confidence:.4f}")
        write_log(logs, f"Bid amount: {evidence.bid_amount:.4f}")
        write_log(logs, f"Latency: {evidence.latency_ms:.2f} ms")
        write_log(logs, f"Key factors: {', '.join(evidence.key_factors) if evidence.key_factors else 'none'}")
        write_log(logs, f"Reasoning: {evidence.reasoning}")
        with step_slots[name]:
            render_timeline_agent_card(name, evidence.to_dict())

    write_section_log(logs, "Step 5/6: Auction coordination")
    progress_slot.progress(4 / 6, text="Step 5/6: Auction coordination")
    with step_slots["Auction"]:
        render_active_step("Auction", "Combining agent bids and votes")
    try:
        decision, output = capture_output(system.coordinator.decide, agent_results, txn)
    except Exception:
        logs.write(traceback.format_exc())
        raise
    if output.strip():
        write_log(logs, "Captured runtime output:")
        logs.write(output.rstrip() + "\n")
    write_log(logs, f"Auction winner: {decision.get('auction_winner', 'N/A')}")
    write_log(logs, f"Winning bid: {float(decision.get('auction_bid', 0)):.4f}")
    write_log(logs, f"Weighted risk: {float(decision.get('risk_score', 0)):.4f}")
    write_log(logs, f"Agent votes: {decision.get('agent_votes', {})}")
    write_log(logs, f"Auction action: {decision.get('action', 'N/A')}")
    write_log(logs, f"Auction reasoning: {decision.get('reasoning', 'N/A')}")
    with step_slots["Auction"]:
        render_timeline_auction_card(decision)

    write_section_log(logs, "Step 6/6: Final decisioner")
    progress_slot.progress(5 / 6, text="Step 6/6: Final decisioner")
    with step_slots["Decisioner"]:
        render_active_step("Decisioner", "Synthesizing final justification")
    try:
        final_analysis, output = capture_output(system.decisioner.analyze, decision)
    except Exception:
        logs.write(traceback.format_exc())
        raise
    if output.strip():
        write_log(logs, "Captured runtime output:")
        logs.write(output.rstrip() + "\n")
    decision.update(final_analysis)
    write_log(logs, f"Final action: {decision.get('action', 'N/A')}")
    write_log(logs, f"Final fraud score: {float(decision.get('fraud_score', decision.get('risk_score', 0))):.4f}")
    write_log(logs, f"Decision confidence: {decision.get('decision_confidence', 'N/A')}")
    write_log(logs, f"Strongest factor: {decision.get('strongest_factor', 'N/A')}")
    write_log(logs, f"Final justification: {decision.get('final_justification', 'N/A')}")

    total_latency = (time.time() - start) * 1000
    decision["total_latency_ms"] = total_latency
    decision["transaction_id"] = txn.get("TransactionID", "unknown")

    if "isFraud" in txn:
        decision["true_label"] = int(txn["isFraud"])
        pred_fraud = 1 if decision["action"] == "DECLINE" else 0
        decision["correct"] = pred_fraud == decision["true_label"]
        write_log(logs, f"Predicted fraud label: {pred_fraud}")
        write_log(logs, f"Correct against dataset label: {decision['correct']}")

    system.stats["llm_decisions"] += 1
    system.stats["llm_latency"].append(total_latency)
    if decision.get("correct"):
        system.stats["llm_correct"] += 1

    with step_slots["Decisioner"]:
        render_timeline_final_card(decision)
    progress_slot.progress(1.0, text="Analysis complete")
    write_section_log(logs, "Analysis complete")
    write_log(logs, f"Total latency: {total_latency:.2f} ms")

    return decision, logs.getvalue()


def run_analysis_core(system: CompleteLLMNativeEcoFraud, txn: Dict[str, Any], sample_index: int) -> Tuple[Dict[str, Any], str]:
    logs = io.StringIO()
    start = time.time()
    agent_results = {}
    write_section_log(logs, f"Batch transaction sample index {sample_index}")
    write_log(logs, f"TransactionID: {txn.get('TransactionID', 'unknown')}")
    write_log(logs, f"Amount: {format_currency(txn.get('TransactionAmt', 0))}")

    agent_steps = [
        ("Sentinel", system.sentinel.analyze),
        ("Network", system.network.analyze),
        ("Behavior", system.behavior.analyze),
        ("ComplianceOfficer", system.compliance.analyze),
    ]
    for position, (name, analyzer) in enumerate(agent_steps, start=1):
        write_section_log(logs, f"Step {position}/6: {name}")
        evidence, output = capture_output(analyzer, txn)
        if output.strip():
            logs.write(output.rstrip() + "\n")
        agent_results[name] = evidence
        write_log(logs, f"Recommendation: {evidence.recommendation.upper()}")
        write_log(logs, f"Risk score: {evidence.risk_score:.4f}")
        write_log(logs, f"Confidence: {evidence.confidence:.4f}")
        write_log(logs, f"Bid amount: {evidence.bid_amount:.4f}")
        write_log(logs, f"Reasoning: {evidence.reasoning}")

    write_section_log(logs, "Step 5/6: Auction coordination")
    decision, output = capture_output(system.coordinator.decide, agent_results, txn)
    if output.strip():
        logs.write(output.rstrip() + "\n")
    write_log(logs, f"Auction winner: {decision.get('auction_winner', 'N/A')}")
    write_log(logs, f"Auction action: {decision.get('action', 'N/A')}")
    write_log(logs, f"Weighted risk: {float(decision.get('risk_score', 0)):.4f}")

    write_section_log(logs, "Step 6/6: Final decisioner")
    final_analysis, output = capture_output(system.decisioner.analyze, decision)
    if output.strip():
        logs.write(output.rstrip() + "\n")
    decision.update(final_analysis)

    total_latency = (time.time() - start) * 1000
    decision["total_latency_ms"] = total_latency
    decision["transaction_id"] = txn.get("TransactionID", "unknown")
    decision["sample_index"] = sample_index
    if "isFraud" in txn:
        decision["true_label"] = int(txn["isFraud"])
        pred_fraud = 1 if decision["action"] == "DECLINE" else 0
        decision["correct"] = pred_fraud == decision["true_label"]
    write_log(logs, f"Final action: {decision.get('action', 'N/A')}")
    write_log(logs, f"Final fraud score: {float(decision.get('fraud_score', decision.get('risk_score', 0))):.4f}")
    write_log(logs, f"Total latency: {total_latency:.2f} ms")
    return decision, logs.getvalue()


def run_batch_analysis(system: CompleteLLMNativeEcoFraud, dataset: IEEECISDataset, indices: List[int]) -> Tuple[List[Dict[str, Any]], str]:
    batch_logs = io.StringIO()
    decisions = []
    progress = st.progress(0, text="Starting batch analysis")
    status = st.empty()
    for position, sample_index in enumerate(indices, start=1):
        status.info(f"Running transaction {position}/{len(indices)}: sample index {sample_index}")
        txn = dataset.get_transaction(int(sample_index))
        decision, logs = run_analysis_core(system, txn, int(sample_index))
        decisions.append(decision)
        batch_logs.write(logs + "\n")
        progress.progress(position / len(indices), text=f"Completed {position}/{len(indices)} transaction(s)")
    status.success(f"Batch complete: {len(decisions)} transaction(s) analyzed.")
    return decisions, batch_logs.getvalue()


def build_batch_summary(decisions: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for decision in decisions:
        rows.append(
            {
                "SampleIndex": decision.get("sample_index", "N/A"),
                "TransactionID": decision.get("transaction_id", "unknown"),
                "TrueLabel": "Fraud" if decision.get("true_label") == 1 else "Legitimate",
                "Action": decision.get("action", "N/A"),
                "Risk": decision.get("risk_score", 0),
                "FraudScore": decision.get("fraud_score", decision.get("risk_score", 0)),
                "AuctionWinner": decision.get("auction_winner", "N/A"),
                "LatencyMs": decision.get("total_latency_ms", 0),
                "Correct": decision.get("correct", None),
            }
        )
    return pd.DataFrame(rows)


def render_risk_breakdown(decision: Dict[str, Any]):
    agent_evidence = decision.get("agent_evidence", {})
    risk_rows = [
        {
            "Agent": name,
            "Risk": evidence.get("risk_score", 0),
            "Confidence": evidence.get("confidence", 0),
            "Bid": evidence.get("bid_amount", 0),
        }
        for name, evidence in agent_evidence.items()
    ]
    if risk_rows:
        risk_df = pd.DataFrame(risk_rows)
        st.dataframe(
            risk_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Risk": st.column_config.ProgressColumn("Risk", min_value=0, max_value=1, format="%.2f"),
                "Confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="%.2f"),
                "Bid": st.column_config.NumberColumn("Bid", format="%.3f"),
            },
        )


def render_result_timeline(decision: Dict[str, Any]):
    agent_evidence = decision.get("agent_evidence", {})
    timeline_cols = st.columns(6)
    step_order = ["Sentinel", "Network", "Behavior", "ComplianceOfficer"]
    for col, name in zip(timeline_cols[:4], step_order):
        with col:
            if name in agent_evidence:
                render_timeline_agent_card(name, agent_evidence[name])
            else:
                render_pending_step(name, "No saved result")
    with timeline_cols[4]:
        render_timeline_auction_card(decision)
    with timeline_cols[5]:
        render_timeline_final_card(decision)


def render_full_transaction_result(
    decision: Dict[str, Any],
    show_expanded_timeline: bool = True,
):
    if show_expanded_timeline:
        st.subheader("Analysis Timeline")
        st.caption("The timeline runs left to right: four specialist agents, auction coordination, then the final decisioner.")
        render_result_timeline(decision)

    st.subheader("Agent Evidence")
    st.caption("Each card shows one agent's recommendation, reasoning, key factors, risk, confidence, and auction bid.")
    agent_evidence = decision.get("agent_evidence", {})
    cards = st.columns(4)
    for col, (name, evidence) in zip(cards, agent_evidence.items()):
        with col:
            render_agent_card(name, evidence)

    st.subheader("Risk Breakdown")
    st.caption("Compare the numeric risk, confidence, and bid values that feed the auction.")
    render_risk_breakdown(decision)

    st.subheader("Auction")
    st.caption("The auction combines agent bids and votes, then chooses the strongest signal before the final decisioner runs.")
    left, right = st.columns([0.9, 1.1])
    with left:
        render_auction_card(decision)
    with right:
        votes = decision.get("agent_votes", {})
        if votes:
            vote_df = pd.DataFrame(
                [{"Recommendation": key.upper(), "Votes": value} for key, value in votes.items()]
            )
            st.bar_chart(vote_df, x="Recommendation", y="Votes", height=220)

    st.subheader("Final Decision")
    st.caption("The final decision summarizes the auction result and provides the user-facing fraud decision.")
    render_final_decision(decision)


def render_batch_results(decisions: List[Dict[str, Any]], logs: str, show_logs: bool):
    st.subheader("Batch Results")
    summary = build_batch_summary(decisions)
    metrics = st.columns(4)
    metrics[0].metric("Transactions", len(decisions))
    if not summary.empty:
        metrics[1].metric("Review", int((summary["Action"] == "REVIEW").sum()))
        metrics[2].metric("Approve", int((summary["Action"] == "APPROVE").sum()))
        metrics[3].metric("Decline", int((summary["Action"] == "DECLINE").sum()))
        st.dataframe(
            summary,
            width="stretch",
            hide_index=True,
            column_config={
                "Risk": st.column_config.ProgressColumn("Risk", min_value=0, max_value=1, format="%.2f"),
                "FraudScore": st.column_config.ProgressColumn("Fraud Score", min_value=0, max_value=1, format="%.2f"),
                "LatencyMs": st.column_config.NumberColumn("Latency ms", format="%.0f"),
            },
        )

    st.subheader("Transaction Details")
    for decision in decisions:
        title = (
            f"Index {decision.get('sample_index')} / Transaction {decision.get('transaction_id')} "
            f"/ {decision.get('action')} / risk {format_percent(decision.get('risk_score'))}"
        )
        with st.expander(title, expanded=False):
            render_full_transaction_result(decision)

    if show_logs:
        with st.expander("Batch runtime logs", expanded=False):
            st.code(logs, language="text")
            st.download_button(
                "Download batch logs",
                data=logs,
                file_name="ecofraud_batch_runtime.log",
                mime="text/plain",
                width="content",
            )


st.markdown(
    """
    <div class="topbar">
        <div class="eyebrow">EcoFraud Multi-Agent Fraud Detection</div>
        <h1 style="margin: 0;">Live Transaction Review</h1>
        <div class="subtitle">Run a modern UI demo over a selected dataset sample with agent evidence, auction coordination, and a final decision.</div>
    </div>
    """,
    unsafe_allow_html=True,
)


with st.sidebar:
    st.header("Demo Controls")
    dataset_name = st.selectbox("Dataset", ["ieee", "sparkov", "paysim", "baf"])
    variant = st.selectbox("BAF file", BAF_FILES) if dataset_name == "baf" else "Base.csv"
    st.caption("Auction demonstration. Use the research CLI for paper attribution experiments. Missing amounts are displayed as zero; native units differ across datasets.")
    sample_size = st.slider("Loaded sample size", 100, 5000, 1000, step=100)
    analysis_mode = st.segmented_control(
        "Analysis mode",
        ["Single", "Batch"],
        default="Single",
    )
    mode = st.segmented_control(
        "Transaction type",
        ["Fraud", "Legitimate", "Custom"],
        default="Fraud",
    )
    show_logs = st.toggle("Show runtime logs", value=False)
    st.divider()
    render_sidebar_guide()


with st.spinner("Loading dataset and agents..."):
    try:
        dataset, data, system, load_logs = load_resources(sample_size, dataset_name, variant)
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        st.stop()


default_idx = find_default_index(data, mode)
with st.sidebar:
    selected_idx = default_idx
    if analysis_mode == "Single" and mode != "Custom":
        st.info(f"Using transaction index {selected_idx}.")

    run_label = "Run Batch Analysis" if analysis_mode == "Batch" else "Run Analysis"
    run_clicked = st.button(run_label, type="primary", width="stretch")

selected_batch_indices = []
if analysis_mode == "Batch":
    selected_batch_indices = render_batch_browser(data)
elif mode == "Custom":
    selected_idx = render_sample_browser(data, selected_idx, mode)

transaction = dataset.get_transaction(int(selected_idx))
if analysis_mode == "Single":
    st.info(f"Next analysis will run on sample index {int(selected_idx)} / TransactionID {transaction.get('TransactionID', 'unknown')}.")
    render_transaction_summary(transaction, int(selected_idx))
else:
    if selected_batch_indices:
        st.info(f"Next batch will run {len(selected_batch_indices)} transaction(s): {', '.join(map(str, selected_batch_indices))}.")
    else:
        st.warning("Select one or more rows in the batch browser before running analysis.")
render_project_guide(data)


selection_changed = (
    st.session_state.get("selected_idx") != int(selected_idx)
    or st.session_state.get("sample_size") != int(sample_size)
    or st.session_state.get("analysis_mode") != analysis_mode
)

if selection_changed:
    st.session_state.pop("decision", None)
    st.session_state.pop("run_logs", None)
    st.session_state.pop("decision_sample_idx", None)
    st.session_state.pop("decision_sample_size", None)
    st.session_state.pop("batch_decisions", None)
    st.session_state.pop("batch_logs", None)
    st.session_state.pop("batch_indices", None)


if analysis_mode == "Single":
    st.divider()
    st.subheader("Analysis Timeline")
    st.caption("The timeline runs left to right: four specialist agents, auction coordination, then the final decisioner.")
    progress_slot = st.empty()
    timeline_cols = st.columns(6)
    step_order = ["Sentinel", "Network", "Behavior", "ComplianceOfficer", "Auction", "Decisioner"]
    step_slots = {}
    for column, name in zip(timeline_cols, step_order):
        step_slots[name] = column.empty()
        with step_slots[name]:
            render_pending_step(name)


if run_clicked:
    if analysis_mode == "Batch":
        st.session_state.pop("batch_decisions", None)
        st.session_state.pop("batch_logs", None)
        if selected_batch_indices:
            batch_decisions, batch_logs = run_batch_analysis(system, dataset, selected_batch_indices)
            st.session_state["batch_decisions"] = batch_decisions
            st.session_state["batch_logs"] = batch_logs
            st.session_state["batch_indices"] = selected_batch_indices
            st.session_state["analysis_mode"] = analysis_mode
            st.session_state["sample_size"] = int(sample_size)
        else:
            st.error("Select at least one transaction before running batch analysis.")
    else:
        st.session_state.pop("decision", None)
        st.session_state.pop("run_logs", None)
        st.session_state.pop("decision_sample_idx", None)
        st.session_state.pop("decision_sample_size", None)
        decision, run_logs = run_sequential_analysis(system, transaction, progress_slot, step_slots)
        decision["sample_index"] = int(selected_idx)
        st.session_state["decision"] = decision
        st.session_state["run_logs"] = run_logs
        st.session_state["selected_idx"] = int(selected_idx)
        st.session_state["sample_size"] = int(sample_size)
        st.session_state["analysis_mode"] = analysis_mode
        st.session_state["decision_sample_idx"] = int(selected_idx)
        st.session_state["decision_sample_size"] = int(sample_size)


if analysis_mode == "Batch":
    batch_decisions = st.session_state.get("batch_decisions", [])
    batch_indices_match = st.session_state.get("batch_indices") == selected_batch_indices
    if batch_decisions and batch_indices_match:
        render_batch_results(batch_decisions, st.session_state.get("batch_logs", ""), show_logs)
        if run_clicked:
            scroll_to_bottom_once()
    st.stop()


stored_decision_matches_selection = (
    st.session_state.get("decision_sample_idx") == int(selected_idx)
    and st.session_state.get("decision_sample_size") == int(sample_size)
)
decision = st.session_state.get("decision") if stored_decision_matches_selection else None

if decision:
    if not run_clicked:
        progress_slot.progress(1.0, text="Analysis complete")
        agent_evidence_preview = decision.get("agent_evidence", {})
        for name in ["Sentinel", "Network", "Behavior", "ComplianceOfficer"]:
            with step_slots[name]:
                if name in agent_evidence_preview:
                    render_timeline_agent_card(name, agent_evidence_preview[name])
                else:
                    render_pending_step(name, "No saved result")
        with step_slots["Auction"]:
            render_timeline_auction_card(decision)
        with step_slots["Decisioner"]:
            render_timeline_final_card(decision)

    render_full_transaction_result(decision, show_expanded_timeline=False)

    if show_logs:
        with st.expander("Runtime logs", expanded=False):
            combined_logs = (load_logs or "") + "\n" + st.session_state.get("run_logs", "")
            tab_run, tab_load, tab_all = st.tabs(["Analysis", "Startup", "All"])
            with tab_run:
                st.code(st.session_state.get("run_logs", "Run analysis to generate logs."), language="text")
            with tab_load:
                st.code(load_logs or "No startup logs captured.", language="text")
            with tab_all:
                st.code(combined_logs, language="text")
            st.download_button(
                "Download logs",
                data=combined_logs,
                file_name="ecofraud_runtime.log",
                mime="text/plain",
                width="content",
            )

    if run_clicked:
        scroll_to_bottom_once()
