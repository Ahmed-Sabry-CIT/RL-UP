"""Build a self-contained Interactive HTML Dashboard from real benchmark & XAI outputs.

Generates ``results/final_benchmark/interactive_demo.html`` (zero external server
required; embeds all charts as base64 data URIs and all real quantitative tables
+ XAI explanations directly) for live presentation and Bonus credit.
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _img_b64(path: Path) -> str:
    if not path.is_file():
        return ""
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def build_dashboard(bench_dir: Path) -> Path:
    agg = pd.read_csv(bench_dir / "benchmark_summary_aggregated.csv")
    raw = pd.read_csv(bench_dir / "benchmark_summary_raw.csv")
    plots = bench_dir / "plots"

    # Build primary LightGBM comparison table HTML
    lgb_rows = agg[(agg["model"] == "lightgbm") & (agg["mode"].isin(["static", "joint"]))].copy()
    tbl_rows_html = []
    for _, r in lgb_rows.iterrows():
        alg_label = {"static": "Static Baseline", "mappo": "CTDE MAPPO", "maa2c": "CTDE MA-A2C", "madqn": "MA-BDQN (DQN)"}.get(r["algorithm"], r["algorithm"])
        f1_std = 0.0 if pd.isna(r["test_macro_f1_std"]) else r["test_macro_f1_std"]
        gm_std = 0.0 if pd.isna(r["test_gmean_std"]) else r["test_gmean_std"]
        ap_std = 0.0 if pd.isna(r["test_pr_auc_std"]) else r["test_pr_auc_std"]
        red_std = 0.0 if pd.isna(r["feature_reduction_std"]) else r["feature_reduction_std"]
        tbl_rows_html.append(
            f"<tr data-ds='{r['dataset']}'>"
            f"<td><b>{r['dataset'].capitalize()}</b></td>"
            f"<td><span class='badge badge-{r['algorithm']}'>{alg_label}</span></td>"
            f"<td>{r['test_macro_f1_mean']:.4f} ± {f1_std:.4f}</td>"
            f"<td>{r['test_macro_f1_tuned_mean']:.4f}</td>"
            f"<td>{r['test_gmean_mean']:.4f} ± {gm_std:.4f}</td>"
            f"<td>{r['test_gmean_tuned_mean']:.4f}</td>"
            f"<td>{r['test_pr_auc_mean']:.4f} ± {ap_std:.4f}</td>"
            f"<td>{r['feature_reduction_mean']*100:.1f}% ± {red_std*100:.1f}%</td>"
            f"<td>{r['eval_avg_return_mean']:+.3f}</td>"
            f"<td>{r['eval_success_rate_mean']*100:.0f}%</td>"
            f"<td>{r['train_seconds_mean']:.1f}s</td>"
            f"<td>{r['inference_speedup_mean']:.2f}x</td>"
            f"</tr>"
        )

    # Load XAI JSON reports for each real dataset (MAPPO joint)
    xai_cards = []
    for ds in ("fraud", "healthcare", "network"):
        xdir = bench_dir / "xai" / f"{ds}__mappo"
        rep_path = xdir / "agent_decisions_xai_report.json"
        if not rep_path.is_file():
            continue
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        panel_b64 = _img_b64(xdir / "agent_decisions_xai_panel.png")
        audit_b64 = _img_b64(xdir / "decision_boundary_audit.png")
        dep_b64 = _img_b64(xdir / "shap_dependence_top.png")
        xai_cards.append(f"""
        <div class="xai-panel" id="xai-{ds}" style="display:{'block' if ds == 'fraud' else 'none'}">
          <h3>{ds.capitalize()} Dataset — 4-Method XAI Explanation of Actual Agent Decisions (CTDE MAPPO)</h3>
          <div class="grid-2">
            <div class="card">
              <h4>Method 2 — LIME Local Explanations</h4>
              <p><b>Agent 2 (π<sub>DA</sub>):</b> {html.escape(rep['method_2_lime']['da_agent']['summary_text'])}</p>
              <p><b>Agent 1 (π<sub>FS</sub> — Kept):</b> {html.escape(rep['method_2_lime']['fs_agent_kept']['summary_text'])}</p>
              <p><b>Agent 1 (π<sub>FS</sub> — Pruned):</b> {html.escape(rep['method_2_lime']['fs_agent_pruned']['summary_text'])}</p>
            </div>
            <div class="card">
              <h4>Method 4A — Counterfactual Explanations</h4>
              <p><b>Agent 2 (π<sub>DA</sub>):</b> {html.escape(rep['method_4_counterfactuals']['da_agent']['summary_text'])}</p>
              <p><b>Agent 1 (π<sub>FS</sub> — Kept):</b> {html.escape(rep['method_4_counterfactuals']['fs_agent_kept']['summary_text'])}</p>
              <p><b>Agent 1 (π<sub>FS</sub> — Pruned):</b> {html.escape(rep['method_4_counterfactuals']['fs_agent_pruned']['summary_text'])}</p>
            </div>
          </div>
          <div class="card" style="margin-top:14px">
            <h4>Method 4B — Rule-Based Surrogate Policy Distillation</h4>
            <p><b>Surrogate Fidelity:</b> Agent 1 (π<sub>FS</sub>) = <b>{rep['method_4_surrogate_rules']['fs_agent']['fidelity']*100:.1f}%</b> |
               Agent 2 (π<sub>DA</sub>) = <b>{rep['method_4_surrogate_rules']['da_agent']['fidelity']*100:.1f}%</b></p>
            <div class="grid-2">
              <pre>{html.escape(rep['method_4_surrogate_rules']['fs_agent']['rules_text'])}</pre>
              <pre>{html.escape(rep['method_4_surrogate_rules']['da_agent']['rules_text'])}</pre>
            </div>
          </div>
          <div class="card" style="margin-top:14px">
            <h4>Methods 2 &amp; 3 Visual Audit — LIME + Integrated Gradients Saliency on Actual Agent Decisions</h4>
            <img src="{panel_b64}" alt="Agent XAI Panel {ds}"/>
          </div>
          <div class="card" style="margin-top:14px">
            <h4>Method 1 Visual Audit — TreeSHAP Pre- vs. Post-MARL Decision Boundary Audit &amp; Top Dependence</h4>
            <img src="{audit_b64}" alt="TreeSHAP Decision Boundary Audit {ds}"/>
            <img src="{dep_b64}" alt="TreeSHAP Dependence {ds}" style="max-width:720px;margin-top:12px"/>
          </div>
        </div>
        """)

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Explainability-Guided MARL (Joint FS + DA) — Interactive Evaluation &amp; XAI Dashboard</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f4f6fa; color: #1a202c; }}
  header {{ background: linear-gradient(120deg, #0d47a1, #1b5e20); color: #fff; padding: 26px 36px; }}
  header h1 {{ margin: 0 0 6px; font-size: 24px; }}
  header p {{ margin: 0; opacity: 0.92; font-size: 14px; }}
  .container {{ max-width: 1320px; margin: 22px auto; padding: 0 20px 50px; }}
  .tabs {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 18px; }}
  .tab-btn {{ border: none; padding: 10px 18px; border-radius: 8px; cursor: pointer; font-weight: 600; background: #e2e8f0; color: #1e293b; }}
  .tab-btn.active {{ background: #1565c0; color: #fff; }}
  .section {{ display: none; }}
  .section.active {{ display: block; }}
  .card {{ background: #fff; border-radius: 10px; padding: 18px 20px; box-shadow: 0 2px 10px rgba(15,23,42,0.06); margin-bottom: 16px; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .kpi {{ background: #fff; border-left: 5px solid #1565c0; border-radius: 8px; padding: 14px 16px; box-shadow: 0 2px 8px rgba(0,0,0,0.05); }}
  .kpi .val {{ font-size: 22px; font-weight: 700; color: #0d47a1; }}
  .kpi .lbl {{ font-size: 12px; color: #475569; margin-top: 2px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid #e2e8f0; text-align: left; }}
  th {{ background: #f8fafc; font-weight: 700; color: #334155; }}
  tr:hover {{ background: #f8fafc; }}
  .badge {{ display: inline-block; padding: 3px 8px; border-radius: 99px; font-size: 11px; font-weight: 700; color: #fff; }}
  .badge-static {{ background: #616161; }}
  .badge-mappo {{ background: #1565c0; }}
  .badge-maa2c {{ background: #2e7d32; }}
  .badge-madqn {{ background: #d84315; }}
  img {{ width: 100%; height: auto; border-radius: 6px; border: 1px solid #e2e8f0; }}
  pre {{ background: #0f172a; color: #e2e8f0; padding: 12px; border-radius: 6px; font-size: 11.5px; overflow-x: auto; max-height: 280px; }}
  .ds-btn {{ border: 1px solid #cbd5e1; background: #fff; padding: 7px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; margin-right: 6px; }}
  .ds-btn.active {{ background: #1b5e20; color: #fff; border-color: #1b5e20; }}
</style>
</head>
<body>
<header>
  <h1>Explainability-Guided Multi-Agent RL — Joint Feature Selection &amp; Adaptive Data Augmentation</h1>
  <p>Helwan National University · Idea #4 · 2 Cooperative Agents (π<sub>FS</sub>, π<sub>DA</sub>) · 3 RL Algorithms (CTDE MAPPO, CTDE MA-A2C, MA-BDQN) · 4 XAI Methods (TreeSHAP, LIME, Integrated Gradients, Counterfactuals + Rules)</p>
</header>
<div class="container">
  <div class="kpis">
    <div class="kpi"><div class="val">3 Real Benchmarks</div><div class="lbl">Fraud (285k) · Healthcare (102k) · Network (149k)</div></div>
    <div class="kpi"><div class="val">3 RL Algorithms</div><div class="lbl">CTDE MAPPO · CTDE MA-A2C · MA-BDQN</div></div>
    <div class="kpi"><div class="val">4 XAI Methods</div><div class="lbl">TreeSHAP · LIME · Integrated Gradients · Counterfactuals/Rules</div></div>
    <div class="kpi"><div class="val">2 Classifiers × 3 Seeds</div><div class="lbl">LightGBM (Multi-Seed) + XGBoost Cross-Check</div></div>
  </div>

  <div class="tabs">
    <button class="tab-btn active" onclick="showTab('overview', this)">1. RL Algorithm Comparison</button>
    <button class="tab-btn" onclick="showTab('convergence', this)">2. Convergence &amp; Efficiency</button>
    <button class="tab-btn" onclick="showTab('ablation', this)">3. Ablation &amp; XGBoost</button>
    <button class="tab-btn" onclick="showTab('xai', this)">4. XAI of Actual Agent Decisions</button>
  </div>

  <div id="overview" class="section active">
    <div class="card">
      <h3>Held-Out Test Benchmark: Static vs CTDE MAPPO vs CTDE MA-A2C vs MA-BDQN (LightGBM, Mean ± Std Across 3 Seeds)</h3>
      <div style="overflow-x:auto">
        <table>
          <thead><tr>
            <th>Dataset</th><th>Algorithm</th><th>Macro-F1 (0.5)</th><th>Macro-F1 (Tuned)</th>
            <th>G-Mean (0.5)</th><th>G-Mean (Tuned)</th><th>PR-AUC</th><th>Feature Reduction</th>
            <th>Avg Return</th><th>Success Rate</th><th>Train Time</th><th>Infer Speedup</th>
          </tr></thead>
          <tbody>{''.join(tbl_rows_html)}</tbody>
        </table>
      </div>
    </div>
    <div class="card">
      <h3>Side-by-Side Test Performance Across All Three Real Domains</h3>
      <img src="{_img_b64(plots / 'rl_algorithm_comparison.png')}" alt="RL Algorithm Comparison"/>
    </div>
  </div>

  <div id="convergence" class="section">
    <div class="card">
      <h3>Average Cumulative Reward Learning Curves (Mean ± Std Across Seeds)</h3>
      <img src="{_img_b64(plots / 'rl_reward_convergence.png')}" alt="Reward Convergence"/>
    </div>
    <div class="card">
      <h3>Value / TD Loss Convergence Analysis</h3>
      <img src="{_img_b64(plots / 'rl_loss_convergence.png')}" alt="Loss Convergence"/>
    </div>
    <div class="card">
      <h3>Execution Time &amp; Downstream Inference Speedup</h3>
      <img src="{_img_b64(plots / 'execution_time_and_speedup.png')}" alt="Execution Time and Speedup"/>
    </div>
  </div>

  <div id="ablation" class="section">
    <div class="card">
      <h3>Component Ablation Study (Static vs FS-Only vs DA-Only vs Joint MARL)</h3>
      <img src="{_img_b64(plots / 'ablation_study.png')}" alt="Ablation Study"/>
    </div>
    <div class="card">
      <h3>Downstream Classifier Cross-Check: LightGBM vs XGBoost Under Joint MARL</h3>
      <img src="{_img_b64(plots / 'xgboost_vs_lightgbm.png')}" alt="LightGBM vs XGBoost"/>
    </div>
  </div>

  <div id="xai" class="section">
    <div style="margin-bottom:14px">
      <span><b>Select Dataset:</b></span>
      <button class="ds-btn active" onclick="showXai('fraud', this)">Fraud Detection</button>
      <button class="ds-btn" onclick="showXai('healthcare', this)">Healthcare Readmission</button>
      <button class="ds-btn" onclick="showXai('network', this)">Network Intrusion</button>
    </div>
    {''.join(xai_cards)}
  </div>
</div>
<script>
function showTab(id, btn) {{
  document.querySelectorAll('.section').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}}
function showXai(ds, btn) {{
  document.querySelectorAll('.xai-panel').forEach(el => el.style.display = 'none');
  document.querySelectorAll('.ds-btn').forEach(el => el.classList.remove('active'));
  document.getElementById('xai-' + ds).style.display = 'block';
  btn.classList.add('active');
}}
</script>
</body>
</html>
"""
    out_path = bench_dir / "interactive_demo.html"
    out_path.write_text(html_doc, encoding="utf-8")
    print(f"Interactive dashboard written to: {out_path}")
    return out_path


if __name__ == "__main__":
    build_dashboard(ROOT / "results" / "final_benchmark")
