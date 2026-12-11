"""Streamlit UI for the Personal Finance Assistant Agent.

Run:  streamlit run app.py
"""
import io
import json
import os

import pandas as pd
import streamlit as st

import agent
from tools import calculate_budget, spending_trends, saving_tips

st.set_page_config(page_title="Personal Finance Assistant", page_icon="💰", layout="wide")
st.title("💰 Personal Finance Assistant")
st.caption("Upload a bank statement or expense list. Gemini extracts and categorizes the "
           "transactions; budgets, trends and saving tips are calculated by code.")


# ---------------------------------------------------------------- helpers
def read_upload(uploaded) -> str:
    name = uploaded.name.lower()
    data = uploaded.getvalue()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        text = "\n".join((p.extract_text() or "") for p in reader.pages)
        if not text.strip():
            raise ValueError("This PDF has no extractable text (scanned image). OCR is not included.")
        return text
    return data.decode("utf-8", errors="replace")


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    api_key = st.text_input(
        "Gemini API key",
        type="password",
        value=os.environ.get("GEMINI_API_KEY", ""),
        help="Used only in this session. Not saved anywhere.",
    )
    model = st.text_input("Model", value=agent.MODEL)

    st.subheader("Budget limits (optional)")
    st.caption("Limit is compared with total spending over the whole statement period.")
    budget_df = st.data_editor(
        pd.DataFrame({"Category": pd.Series(dtype="str"), "Limit": pd.Series(dtype="float")}),
        num_rows="dynamic",
        width="stretch",
        column_config={
            "Category": st.column_config.SelectboxColumn(options=agent.CATEGORIES),
            "Limit": st.column_config.NumberColumn(min_value=0),
        },
        key="budget_editor",
    )
    budgets = {
        r["Category"]: float(r["Limit"])
        for _, r in budget_df.dropna().iterrows()
        if r["Category"]
    }

if api_key:
    os.environ["GEMINI_API_KEY"] = api_key
agent.MODEL = model

# ---------------------------------------------------------------- step 1: upload + extract
uploaded = st.file_uploader("Upload statement (CSV, TXT or text-based PDF)", type=["csv", "txt", "pdf"])

if uploaded and st.button("1. Extract & categorize transactions", type="primary"):
    if not api_key:
        st.error("Enter your Gemini API key in the sidebar first.")
    else:
        try:
            with st.spinner("Gemini is reading your statement ..."):
                text = read_upload(uploaded)
                st.session_state.transactions = agent.extract_transactions(text)
                st.session_state.report = None
            if not st.session_state.transactions:
                st.warning("No transactions found in this file.")
        except Exception as e:
            st.error(f"Extraction failed: {e}")

transactions = st.session_state.get("transactions")
if not transactions:
    st.info("Upload a file and click **Extract & categorize transactions** to begin.")
    st.stop()

# ---------------------------------------------------------------- step 2: review / fix categories
st.subheader("Transactions")
st.caption("Check the categories and fix any mistakes. Everything below updates from this table.")
edited = st.data_editor(
    pd.DataFrame(transactions),
    width="stretch",
    num_rows="dynamic",
    column_config={
        "category": st.column_config.SelectboxColumn(options=agent.CATEGORIES, required=True),
        "type": st.column_config.SelectboxColumn(options=["debit", "credit"], required=True),
        "amount": st.column_config.NumberColumn(min_value=0),
    },
    key="tx_editor",
)
clean = agent.validate(edited.dropna().to_dict("records"))
if not clean:
    st.warning("No valid transactions in the table.")
    st.stop()

# ---------------------------------------------------------------- numbers + charts (pure code)
budget_res = calculate_budget(clean, budgets)
trend_res = spending_trends(clean)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Income", f"{budget_res['total_income']:,.0f}")
c2.metric("Spent", f"{budget_res['total_spent']:,.0f}")
c3.metric("Net savings", f"{budget_res['net_savings']:,.0f}")
rate = budget_res["savings_rate_pct"]
c4.metric("Savings rate", f"{rate:.1f}%" if rate is not None else "n/a")

left, right = st.columns(2)
with left:
    st.subheader("Spending by category")
    cat_df = pd.DataFrame(budget_res["by_category"])
    st.bar_chart(cat_df.set_index("category")["spent"])
    if budgets:
        over = cat_df[cat_df.get("status") == "OVER_BUDGET"]
        if len(over):
            st.error("Over budget: " + ", ".join(
                f"{r.category} (by {-r.remaining:,.0f})" for r in over.itertuples()))
        else:
            st.success("All budgeted categories are within their limits.")
with right:
    st.subheader("Monthly spending")
    st.bar_chart(pd.DataFrame(trend_res["monthly_totals"]).set_index("month")["total_spent"])

with st.expander("Saving findings (raw data from the tool)"):
    st.json(saving_tips(clean, budgets))

# ---------------------------------------------------------------- step 3: AI report
st.divider()
if st.button("2. Generate AI report"):
    if not api_key:
        st.error("Enter your Gemini API key in the sidebar first.")
    else:
        try:
            with st.spinner("Gemini is analysing your finances ..."):
                st.session_state.report = agent.run_agent(clean, budgets)
        except Exception as e:
            st.error(f"Report failed: {e}")

if st.session_state.get("report"):
    st.subheader("Report")
    st.markdown(st.session_state.report)
    d1, d2 = st.columns(2)
    d1.download_button("Download report (.md)", st.session_state.report, "report.md", "text/markdown")
    d2.download_button("Download transactions (.json)", json.dumps(clean, indent=2),
                       "transactions.json", "application/json")
else:
    st.download_button("Download transactions (.json)", json.dumps(clean, indent=2),
                       "transactions.json", "application/json")