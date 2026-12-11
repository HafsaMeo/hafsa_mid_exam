"""Calculation tools for the Personal Finance Assistant Agent.

Every function takes the extracted transactions (list of dicts) and returns
plain JSON-serialisable data. All numbers are computed here in code, never
by the LLM.

Transaction schema:
    {"date": "YYYY-MM-DD", "description": str, "amount": float (> 0),
     "type": "debit" | "credit", "category": str}
"""
from collections import defaultdict


def _debits(transactions):
    return [t for t in transactions if t.get("type") == "debit"]


def _credits(transactions):
    return [t for t in transactions if t.get("type") == "credit"]


def _month(t):
    return t["date"][:7]  # YYYY-MM


def _round(x):
    return round(float(x), 2)


# --------------------------------------------------------------------------
# Tool 1: budget
# --------------------------------------------------------------------------
def calculate_budget(transactions, budgets=None):
    """Totals per category. If `budgets` ({category: limit}) is given,
    compares spending against each limit. Limits are compared against the
    total spent over the whole statement period."""
    budgets = budgets or {}
    spent = defaultdict(float)
    for t in _debits(transactions):
        spent[t["category"]] += t["amount"]

    total_spent = sum(spent.values())
    total_income = sum(t["amount"] for t in _credits(transactions))

    rows = []
    for cat in sorted(set(spent) | set(budgets), key=lambda c: -spent.get(c, 0)):
        row = {
            "category": cat,
            "spent": _round(spent.get(cat, 0)),
            "pct_of_total_spending": _round(spent.get(cat, 0) / total_spent * 100)
            if total_spent
            else 0.0,
        }
        if cat in budgets:
            limit = float(budgets[cat])
            row["budget"] = _round(limit)
            row["remaining"] = _round(limit - spent.get(cat, 0))
            row["status"] = "OVER_BUDGET" if spent.get(cat, 0) > limit else "within_budget"
        rows.append(row)

    return {
        "total_income": _round(total_income),
        "total_spent": _round(total_spent),
        "net_savings": _round(total_income - total_spent),
        "savings_rate_pct": _round((total_income - total_spent) / total_income * 100)
        if total_income
        else None,
        "budgets_provided": bool(budgets),
        "by_category": rows,
    }


# --------------------------------------------------------------------------
# Tool 2: trends
# --------------------------------------------------------------------------
def spending_trends(transactions):
    """Month-by-month spending, per-category monthly spending and
    month-over-month changes."""
    monthly = defaultdict(float)
    cat_month = defaultdict(lambda: defaultdict(float))
    for t in _debits(transactions):
        m = _month(t)
        monthly[m] += t["amount"]
        cat_month[t["category"]][m] += t["amount"]

    months = sorted(monthly)
    monthly_rows = []
    prev = None
    for m in months:
        row = {"month": m, "total_spent": _round(monthly[m])}
        if prev is not None and monthly[prev]:
            row["change_vs_prev_month_pct"] = _round(
                (monthly[m] - monthly[prev]) / monthly[prev] * 100
            )
        monthly_rows.append(row)
        prev = m

    category_changes = []
    if len(months) >= 2:
        last, before = months[-1], months[-2]
        for cat, per_month in cat_month.items():
            a, b = per_month.get(before, 0), per_month.get(last, 0)
            category_changes.append(
                {
                    "category": cat,
                    "previous_month": before,
                    "previous_amount": _round(a),
                    "latest_month": last,
                    "latest_amount": _round(b),
                    "change_amount": _round(b - a),
                    "change_pct": _round((b - a) / a * 100) if a else None,
                }
            )
        category_changes.sort(key=lambda r: -r["change_amount"])

    return {
        "months_covered": months,
        "monthly_totals": monthly_rows,
        "category_by_month": {
            c: {m: _round(v) for m, v in sorted(pm.items())}
            for c, pm in cat_month.items()
        },
        "latest_month_category_changes": category_changes,
    }


# --------------------------------------------------------------------------
# Tool 3: saving tips (evidence for the LLM to turn into advice)
# --------------------------------------------------------------------------
def saving_tips(transactions, budgets=None):
    """Finds concrete, data-backed saving opportunities. Returns findings;
    the LLM writes the final tips from them."""
    budgets = budgets or {}
    findings = []
    debits = _debits(transactions)

    # 1) Over-budget categories
    if budgets:
        spent = defaultdict(float)
        for t in debits:
            spent[t["category"]] += t["amount"]
        for cat, limit in budgets.items():
            if spent.get(cat, 0) > float(limit):
                findings.append(
                    {
                        "type": "over_budget",
                        "category": cat,
                        "spent": _round(spent[cat]),
                        "budget": _round(limit),
                        "excess": _round(spent[cat] - float(limit)),
                    }
                )

    # 2) Categories that grew >20% month over month
    trends = spending_trends(transactions)
    for r in trends["latest_month_category_changes"]:
        if r["change_pct"] is not None and r["change_pct"] > 20 and r["change_amount"] > 0:
            findings.append({"type": "category_increase", **r})

    # 3) Recurring charges (same description in 2+ different months)
    by_desc = defaultdict(list)
    for t in debits:
        by_desc[t["description"].strip().lower()].append(t)
    for desc, items in by_desc.items():
        months = {_month(t) for t in items}
        if len(months) >= 2:
            findings.append(
                {
                    "type": "recurring_charge",
                    "description": items[0]["description"],
                    "category": items[0]["category"],
                    "months_seen": sorted(months),
                    "average_amount": _round(sum(t["amount"] for t in items) / len(items)),
                    "total_paid": _round(sum(t["amount"] for t in items)),
                }
            )

    # 4) Frequent small purchases (5+ purchases in a category, each below
    #    that category's average spend per purchase * 0.5 is too clever;
    #    keep it simple: 5+ transactions in a category)
    by_cat = defaultdict(list)
    for t in debits:
        by_cat[t["category"]].append(t["amount"])
    for cat, amounts in by_cat.items():
        if len(amounts) >= 5:
            findings.append(
                {
                    "type": "frequent_purchases",
                    "category": cat,
                    "count": len(amounts),
                    "total": _round(sum(amounts)),
                    "average_per_purchase": _round(sum(amounts) / len(amounts)),
                }
            )

    # 5) Top 3 spending categories
    totals = {c: sum(a) for c, a in by_cat.items()}
    top = sorted(totals.items(), key=lambda kv: -kv[1])[:3]
    findings.append(
        {
            "type": "top_categories",
            "categories": [{"category": c, "spent": _round(v)} for c, v in top],
        }
    )

    return {"findings": findings}


# --------------------------------------------------------------------------
# Registry + Claude tool definitions
# --------------------------------------------------------------------------
TOOL_FUNCTIONS = {
    "calculate_budget": calculate_budget,
    "spending_trends": spending_trends,
    "saving_tips": saving_tips,
}

TOOL_SCHEMAS = [
    {
        "name": "calculate_budget",
        "description": (
            "Calculate total income, total spending, net savings, savings rate and "
            "spending per category from the extracted transactions. If the user "
            "supplied budget limits they are applied automatically."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "spending_trends",
        "description": (
            "Calculate monthly spending totals, per-category monthly spending and "
            "month-over-month changes."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "saving_tips",
        "description": (
            "Return data-backed saving findings: over-budget categories, rising "
            "categories, recurring charges, frequent purchases and top categories."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
]