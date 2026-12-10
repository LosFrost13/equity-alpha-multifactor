"""Interactive portfolio dashboard.

    streamlit run dashboard/app.py

Reads the CSV/JSON outputs written by scripts/run_all.py.
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

REP = Path(__file__).resolve().parents[1] / "reports"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

st.set_page_config(page_title="Multifactor Equity Fund", layout="wide")
if not (REP / "results.json").exists():
    st.error("Run `python scripts/run_all.py` first.")
    st.stop()

res = json.loads((REP / "results.json").read_text())
nav = pd.read_csv(REP / "nav_daily.csv", index_col=0, parse_dates=True)
risk = pd.read_csv(REP / "risk_report_daily.csv", index_col=0, parse_dates=True)
att = pd.read_csv(REP / "attribution_daily.csv", index_col=0, parse_dates=True)
sig = pd.read_csv(REP / "signal_report.csv", index_col=0)
model_ic = pd.read_csv(REP / "model_ic.csv")
audit = pd.read_csv(REP / "constraint_audit.csv")
roll_ic = pd.read_csv(REP / "monitoring_rolling_ic.csv", index_col=0, parse_dates=True)

st.title("Multifactor market-neutral equity fund")
st.caption(f"Data source: {res['source']} · primary model: {res['primary_model']} · "
           f"{res['n_rebalances']} monthly rebalances")

period = st.radio("Period", ["full_oos", "development_oos", "locked_holdout"], horizontal=True)
p = res["performance"]["optimised"][period]
c = st.columns(5)
c[0].metric("Net Sharpe", f"{p['sharpe']:.2f}")
c[1].metric("CAGR", f"{p['cagr']:.1%}")
c[2].metric("Volatility", f"{p['ann_vol']:.1%}")
c[3].metric("Max drawdown", f"{p['max_drawdown']:.1%}")
c[4].metric("Ledger reconciled", "yes" if res["reconciliation"]["optimised"]["passed"] else "NO")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Performance", "Risk", "Attribution", "Research", "Audit"])
with tab1:
    norm = nav / nav.iloc[0] * 100
    st.plotly_chart(px.line(norm, labels={"value": "NAV (start=100)", "index": ""},
                            color_discrete_sequence=SERIES), width="stretch")
    rows = [{"strategy": k, **v[period]} for k, v in res["performance"].items()]
    st.dataframe(pd.DataFrame(rows).set_index("strategy").style.format("{:.3f}"))
with tab2:
    col = st.selectbox("Risk metric", list(risk.columns))
    st.plotly_chart(px.line(risk[col], color_discrete_sequence=SERIES), width="stretch")
    st.dataframe(risk.describe().T.style.format("{:.4f}"))
with tab3:
    comp = att.drop(columns=["total", "nav_change", "unexplained"])
    cum = comp.cumsum() / 1e6
    pick = st.multiselect("Components", list(cum.columns), default=["specific", "style_momentum",
                                                                      "style_value", "trading_costs"])
    st.plotly_chart(px.line(cum[pick], labels={"value": "Cumulative P&L ($m)", "index": ""},
                            color_discrete_sequence=SERIES), width="stretch")
    st.caption(f"Max daily unexplained P&L: ${res['attribution_max_unexplained_usd']:.2e}")
with tab4:
    st.subheader("Signal validation (development period)")
    st.dataframe(sig.style.format("{:.3f}", subset=sig.select_dtypes("number").columns))
    st.subheader("Model out-of-sample IC")
    st.dataframe(model_ic)
    fig = go.Figure(go.Scatter(x=roll_ic.index, y=roll_ic.iloc[:, 0], line=dict(color=SERIES[0])))
    fig.update_layout(title="Rolling 12-month IC of primary model (drift monitor)")
    st.plotly_chart(fig, width="stretch")
with tab5:
    st.write(f"Constraint audit pass rate: {res['constraint_audit_pass_rate']:.1%}")
    st.dataframe(audit)
    st.json(res["reconciliation"])
