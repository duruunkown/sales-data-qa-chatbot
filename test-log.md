---

### `test-log.md`

```markdown
# Test Log — AI-05 Sales Data Q&A Chatbot

## Environment & Setup Checks
- **Python & Packages:** Python 3.12+ environment configured with `streamlit`, `pandas`, and `groq`.
- **Dataset Generation:** Ran `make_data.py` to generate `data/sales_transactions.csv` (250 rows; columns: `order_id`, `order_date`, `region`, `product_category`, `units`, `unit_price`, `salesperson`).
- **Folder & Secrets Setup:** Fixed nested folder paths so `.streamlit/secrets.toml`, `data/sales_transactions.csv`, and `prompts/*.txt` sit cleanly under `sales-data-qa-chatbot/`.

## Functional & Edge-Case Test Cases

| # | Prompt / Scenario | Expected Behavior | Actual Result | Status |
|---|---|---|---|---|
| 1 | App startup & CSV load (`sales_transactions.csv`) | Loads CSV without parse errors, computes `revenue`, and displays Data Preview. | Loaded cleanly after verifying non-empty `data/sales_transactions.csv` and valid `GROQ_API_KEY` in `.streamlit/secrets.toml`. | Pass |
| 2 | Grouped category aggregation (e.g., total units by `product_category`) | Generates a structured query plan, aggregates `units` in `pandas`, shows result table and **Query Plan Used**. | Returned `units_sum` grouped by `product_category` (`Home: 756`, `Accessories: 706`, `Electronics: 682`, `Groceries: 664`, `Apparel: 513`) with **Query Plan Used** expandable. | Pass |
| 3 | Out-of-scope metric: `"What is the profit margin?"` | Recognizes profit margin is not present in the dataset and avoids inventing numbers. | Responded `"This data does not contain that information."` | Pass |