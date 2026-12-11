"""Personal Finance Assistant Agent (Gemini version).

Flow:
  1. Read the uploaded bank statement / expenses file (CSV, TXT, PDF).
  2. Gemini extracts transactions into JSON (structured output) and categorizes each one.
  3. Gemini runs an agent loop and calls tools (budget, trends, saving tips).
     Tools do all the math in Python (see tools.py).
  4. Gemini writes the final report.

Setup:  put GEMINI_API_KEY=... in the .env file next to this script.
Usage:
    python agent.py sample_statement.csv
    python agent.py statement.pdf --budgets budgets.json --out out

The previous Claude version is kept as agent_claude.py.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from tools import TOOL_FUNCTIONS

# Load GEMINI_API_KEY (and optional GEMINI_MODEL) from a .env file next to this script
load_dotenv(Path(__file__).resolve().parent / ".env")

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")

CATEGORIES = [
    "Groceries",
    "Dining",
    "Transport",
    "Fuel",
    "Utilities",
    "Rent",
    "Shopping",
    "Entertainment",
    "Subscriptions",
    "Health",
    "Education",
    "Travel",
    "Transfers",
    "Income",
    "Other",
]

CHUNK_LINES = 80  # lines of statement text per extraction call

_client = None
_client_key = None


def get_client():
    """Created on first use (and re-created if the key changes), so importing
    this module never needs an API key."""
    global _client, _client_key
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("No Gemini API key found. Set GEMINI_API_KEY in .env or the sidebar.")
    if _client is None or key != _client_key:
        _client = genai.Client(api_key=key)
        _client_key = key
    return _client


def _generate(**kwargs):
    """generate_content with a small retry for rate limits / temporary errors."""
    last = None
    for attempt in range(4):
        try:
            return get_client().models.generate_content(**kwargs)
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            last = e
            if any(code in msg for code in ("429", "500", "503", "UNAVAILABLE", "RESOURCE_EXHAUSTED")):
                time.sleep(2 * (attempt + 1))
                continue
            raise
    raise last


# --------------------------------------------------------------------------
# 1. Read the file
# --------------------------------------------------------------------------
def read_statement(path: str) -> str:
    p = Path(path)
    if not p.exists():
        sys.exit(f"File not found: {path}")
    if p.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(p))
        text = "\n".join((page.extract_text() or "") for page in reader.pages)
        if not text.strip():
            sys.exit("This PDF has no extractable text (scanned image). OCR is not included.")
        return text
    return p.read_text(encoding="utf-8", errors="replace")


def chunk_text(text: str):
    lines = [l for l in text.splitlines() if l.strip()]
    if len(lines) <= CHUNK_LINES:
        return ["\n".join(lines)]
    header = lines[0]
    chunks = []
    for i in range(0, len(lines), CHUNK_LINES):
        part = lines[i : i + CHUNK_LINES]
        if i > 0:
            part = [header] + part  # keep the header row for CSV-style files
        chunks.append("\n".join(part))
    return chunks


# --------------------------------------------------------------------------
# 2. Extract + categorize (structured JSON output)
# --------------------------------------------------------------------------
TRANSACTIONS_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "date": {"type": "string", "description": "YYYY-MM-DD"},
            "description": {"type": "string"},
            "amount": {"type": "number", "description": "Always a positive number"},
            "type": {"type": "string", "enum": ["debit", "credit"]},
            "category": {"type": "string", "enum": CATEGORIES},
        },
        "required": ["date", "description", "amount", "type", "category"],
    },
}

EXTRACT_SYSTEM = (
    "You extract transactions from bank statements or expense lists. "
    "Extract only what is actually present in the text; never invent transactions. "
    "Dates must be YYYY-MM-DD. Amounts are positive numbers; 'type' says whether "
    "money left the account (debit) or came in (credit). Ignore opening/closing "
    "balances and running balance columns. Pick the single best category for each "
    "transaction from the allowed list; salary and other money received is 'Income'. "
    "Return a JSON array of transactions and nothing else."
)


def _extract_config():
    try:
        return types.GenerateContentConfig(
            system_instruction=EXTRACT_SYSTEM,
            response_mime_type="application/json",
            response_json_schema=TRANSACTIONS_SCHEMA,
            temperature=0,
        )
    except Exception:  # older SDK versions use response_schema instead
        return types.GenerateContentConfig(
            system_instruction=EXTRACT_SYSTEM,
            response_mime_type="application/json",
            response_schema=TRANSACTIONS_SCHEMA,
            temperature=0,
        )


def _parse_json_list(text: str):
    text = (text or "").strip()
    if text.startswith("```"):  # strip markdown fences if the model added them
        text = text.strip("`")
        text = text.split("\n", 1)[1] if "\n" in text else text
        text = text.rsplit("```", 1)[0]
    data = json.loads(text)
    if isinstance(data, dict):  # tolerate {"transactions": [...]}
        data = data.get("transactions", [])
    return data


def extract_transactions(text: str):
    all_tx = []
    config = _extract_config()
    for n, chunk in enumerate(chunk_text(text), start=1):
        print(f"  extracting chunk {n} ...", file=sys.stderr)
        resp = _generate(model=MODEL, contents=chunk, config=config)
        all_tx.extend(_parse_json_list(resp.text))
    return validate(all_tx)


def validate(transactions):
    clean = []
    for t in transactions:
        try:
            datetime.strptime(t["date"], "%Y-%m-%d")
            t["amount"] = abs(float(t["amount"]))
            if t["type"] not in ("debit", "credit"):
                continue
            if t["category"] not in CATEGORIES:
                t["category"] = "Other"
            clean.append(t)
        except (KeyError, ValueError, TypeError):
            print(f"  skipped invalid row: {t}", file=sys.stderr)
    return clean


# --------------------------------------------------------------------------
# 3. Agent loop with tools (manual function calling)
# --------------------------------------------------------------------------
TOOL_DECLARATIONS = [
    types.FunctionDeclaration(
        name="calculate_budget",
        description=(
            "Calculate total income, total spending, net savings, savings rate and "
            "spending per category from the extracted transactions. If the user "
            "supplied budget limits they are applied automatically."
        ),
    ),
    types.FunctionDeclaration(
        name="spending_trends",
        description=(
            "Calculate monthly spending totals, per-category monthly spending and "
            "month-over-month changes."
        ),
    ),
    types.FunctionDeclaration(
        name="saving_tips",
        description=(
            "Return data-backed saving findings: over-budget categories, rising "
            "categories, recurring charges, frequent purchases and top categories."
        ),
    ),
]

ANALYST_SYSTEM = (
    "You are a personal finance assistant. The user's transactions are already "
    "extracted and stored; you cannot see them directly, so use the tools. "
    "Call calculate_budget, spending_trends and saving_tips, then write a clear "
    "report with: (1) summary of income, spending and savings, (2) budget status "
    "(only if budget limits were provided; otherwise do not invent limits), "
    "(3) trends, (4) specific saving tips. Use only numbers returned by the tools. "
    "Do not make up figures. Mention the currency exactly as the user's data "
    "shows it; if unknown, do not assume one."
)

MAX_TOOL_ROUNDS = 8


def run_agent(transactions, budgets):
    config = types.GenerateContentConfig(
        system_instruction=ANALYST_SYSTEM,
        tools=[types.Tool(function_declarations=TOOL_DECLARATIONS)],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(
                    text=(
                        f"{len(transactions)} transactions have been extracted. "
                        f"Budget limits provided: {'yes' if budgets else 'no'}. "
                        "Analyse my finances and give me the report."
                    )
                )
            ],
        )
    ]

    for _ in range(MAX_TOOL_ROUNDS):
        resp = _generate(model=MODEL, contents=contents, config=config)
        calls = resp.function_calls or []
        if not calls:
            return resp.text or ""

        contents.append(resp.candidates[0].content)  # the model's tool request

        result_parts = []
        for call in calls:
            fn = TOOL_FUNCTIONS.get(call.name)
            try:
                if fn is None:
                    raise ValueError(f"Unknown tool: {call.name}")
                kwargs = {"budgets": budgets} if call.name != "spending_trends" else {}
                out = {"result": fn(transactions, **kwargs)}
            except Exception as e:  # report tool errors back to the model
                out = {"error": str(e)}
            result_parts.append(types.Part.from_function_response(name=call.name, response=out))
        contents.append(types.Content(role="user", parts=result_parts))

    return "The analysis did not finish (too many tool rounds). Please try again."


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Personal Finance Assistant Agent (Gemini)")
    ap.add_argument("file", help="Bank statement or expenses file (.csv, .txt, .pdf)")
    ap.add_argument("--budgets", help='JSON file like {"Groceries": 400, "Dining": 150}')
    ap.add_argument("--out", default="output", help="Output folder (default: output)")
    args = ap.parse_args()

    budgets = {}
    if args.budgets:
        budgets = json.loads(Path(args.budgets).read_text(encoding="utf-8"))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("Reading file ...", file=sys.stderr)
    text = read_statement(args.file)

    print("Extracting & categorizing transactions ...", file=sys.stderr)
    transactions = extract_transactions(text)
    (out / "transactions.json").write_text(
        json.dumps(transactions, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  {len(transactions)} transactions saved to {out/'transactions.json'}", file=sys.stderr)

    if not transactions:
        sys.exit("No transactions found in the file.")

    print("Analysing ...", file=sys.stderr)
    report = run_agent(transactions, budgets)
    (out / "report.md").write_text(report, encoding="utf-8")

    print("\n" + report)
    print(f"\nSaved: {out/'transactions.json'} and {out/'report.md'}", file=sys.stderr)


if __name__ == "__main__":
    main()