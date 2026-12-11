# Personal Finance Assistant Agent (Gemini)

Upload a bank statement or expense list. The agent:

1. Extracts transactions into JSON (Gemini, structured output)
2. Categorizes every transaction
3. Calls tools that do the math in Python: `calculate_budget`, `spending_trends`, `saving_tips`
4. Writes a final report with budget status, trends and saving tips

## Setup

```bash
pip install -r requirements.txt
```

Put your key in the `.env` file next to `agent.py` (get one at https://aistudio.google.com):

```
GEMINI_API_KEY=your-key-here
```

Never share or upload the `.env` file.

## Run (web UI)

```bash
streamlit run app.py
```

Optionally add budget limits in the sidebar, upload a statement, click **Extract & categorize**, fix any wrong categories in the table, then click **Generate AI report**. Charts and numbers update live from the table; the report and transactions can be downloaded.

## Run (command line)

```bash
python agent.py sample_statement.csv
python agent.py sample_statement.csv --budgets budgets.json
python agent.py my_statement.pdf --budgets budgets.json --out results
```

Outputs go to `output/` (or `--out`): `transactions.json` and `report.md`.

## Files

| File | Purpose |
|------|---------|
| `app.py` | Streamlit web UI |
| `agent.py` | File reading, Gemini extraction, agent loop, CLI |
| `tools.py` | Budget, trends and saving-tips calculations (pure Python) |
| `agent_claude.py` | Previous Claude version (needs ANTHROPIC_API_KEY and `pip install anthropic`) |
| `budgets.json` | Optional budget limits per category |
| `sample_statement.csv` | Example input |

## Notes

- Default model is `gemini-3.8-flash`. Change it with `GEMINI_MODEL` in `.env` (or in the sidebar).
- Budget limits are compared against total spending over the whole statement period. They are optional; without them the agent does not invent any.
- Supported inputs: CSV, TXT, text-based PDF. Scanned PDFs (images) need OCR, which is not included.
- Categories are defined in `CATEGORIES` in `agent.py`.