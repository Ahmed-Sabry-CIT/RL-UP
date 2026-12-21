"""Optional Interactive Streamlit Dashboard (Bonus Live Presentation App).

Launch with:
    pip install streamlit
    streamlit run app/streamlit_demo.py

(Note: A zero-dependency pre-rendered interactive HTML dashboard is also available
at ``results/final_benchmark/interactive_demo.html``.)
"""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

try:
    import streamlit as st
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Install streamlit (`pip install streamlit`) or open results/final_benchmark/interactive_demo.html") from exc

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "results" / "final_benchmark"

st.set_page_config(page_title="Explainability-Guided MARL (Joint FS+DA)", layout="wide")
st.title("Explainability-Guided Multi-Agent RL — Joint FS & Adaptive DA")
st.caption("Helwan National University · Idea #4 · CTDE MAPPO vs CTDE MA-A2C vs MA-BDQN · 4 XAI Methods")

agg = pd.read_csv(BENCH / "benchmark_summary_aggregated.csv")
raw = pd.read_csv(BENCH / "benchmark_summary_raw.csv")

dataset = st.sidebar.selectbox("Select Real Benchmark Domain", ["fraud", "healthcare", "network"], format_func=str.capitalize)
model = st.sidebar.selectbox("Downstream Classifier", ["lightgbm", "xgboost"], format_func=str.upper)

tab1, tab2, tab3 = st.tabs(["RL Algorithm Comparison", "Convergence & Ablation", "XAI of Actual Agent Decisions"])

with tab1:
    sub = agg[(agg["dataset"] == dataset) & (agg["model"] == model) & (agg["mode"].isin(["static", "joint"]))]
    st.subheader(f"{dataset.capitalize()} ({model.upper()}) — Held-Out Test Comparison")
    st.dataframe(sub, use_container_width=True)
    st.image(str(BENCH / "plots" / "rl_algorithm_comparison.png"), use_container_width=True)

with tab2:
    col1, col2 = st.columns(2)
    with col1:
        st.image(str(BENCH / "plots" / "rl_reward_convergence.png"), caption="Average Cumulative Reward")
        st.image(str(BENCH / "plots" / "ablation_study.png"), caption="Ablation Study")
    with col2:
        st.image(str(BENCH / "plots" / "rl_loss_convergence.png"), caption="Value / TD Loss Convergence")
        st.image(str(BENCH / "plots" / "execution_time_and_speedup.png"), caption="Runtime & Speedup")

with tab3:
    xdir = BENCH / "xai" / f"{dataset}__mappo"
    rep = json.loads((xdir / "agent_decisions_xai_report.json").read_text(encoding="utf-8"))
    st.subheader(f"4-Method XAI Audit of Actual Agent Decisions ({dataset.capitalize()})")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Method 2 — LIME Local Policy Explanations")
        st.info(rep["method_2_lime"]["da_agent"]["summary_text"])
        st.success(rep["method_2_lime"]["fs_agent_kept"]["summary_text"])
        st.warning(rep["method_2_lime"]["fs_agent_pruned"]["summary_text"])
    with c2:
        st.markdown("#### Method 4A — Counterfactual Explanations")
        st.info(rep["method_4_counterfactuals"]["da_agent"]["summary_text"])
        st.success(rep["method_4_counterfactuals"]["fs_agent_kept"]["summary_text"])
        st.warning(rep["method_4_counterfactuals"]["fs_agent_pruned"]["summary_text"])
    st.image(str(xdir / "agent_decisions_xai_panel.png"), caption="LIME + Integrated Gradients on Actual Agent Decisions")
    st.image(str(xdir / "decision_boundary_audit.png"), caption="TreeSHAP Pre- vs. Post-MARL Decision Boundary Audit")
    st.markdown(
        f"#### Method 4B — Surrogate Decision-Tree Rules "
        f"(Fidelity: Agent 1 = **{rep['method_4_surrogate_rules']['fs_agent']['fidelity']*100:.1f}%**, "
        f"Agent 2 = **{rep['method_4_surrogate_rules']['da_agent']['fidelity']*100:.1f}%**)"
    )
    r1, r2 = st.columns(2)
    r1.code(rep["method_4_surrogate_rules"]["fs_agent"]["rules_text"])
    r2.code(rep["method_4_surrogate_rules"]["da_agent"]["rules_text"])
