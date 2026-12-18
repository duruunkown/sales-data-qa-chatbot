import json
import os
import pandas as pd
import streamlit as st
from groq import Groq

st.set_page_config(page_title="Sales Data Q&A Chatbot", layout="wide")

REQUIRED_COLS = [
    "order_id",
    "order_date",
    "region",
    "product_category",
    "units",
    "unit_price",
    "salesperson",
]
ALLOWED_COLS = set(REQUIRED_COLS + ["revenue"])
ALLOWED_AGGS = {"sum", "mean", "count", "min", "max", "distinct", "unique"}
ALLOWED_OPS = {"eq", "ne", "gt", "gte", "lt", "lte", "contains", "month_eq", "year_eq"}
NOT_FOUND_MSG = "This data does not contain that information."
DEFAULT_MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]


def get_api_key() -> str | None:
    try:
        if "GROQ_API_KEY" in st.secrets and st.secrets["GROQ_API_KEY"]:
            return str(st.secrets["GROQ_API_KEY"]).strip()
    except Exception:
        pass
    env_key = os.getenv("GROQ_API_KEY")
    return env_key.strip() if env_key else None


def load_prompt(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def prepare_dataframe(uploaded_file) -> tuple[pd.DataFrame | None, str | None]:
    try:
        if uploaded_file is None:
            df = pd.read_csv("data/sales_transactions.csv")
        else:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file)
    except Exception as e:
        return None, f"Could not read CSV file: {e}"

    if df.empty:
        return None, "The uploaded CSV file is empty."

    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        return None, f"Missing required columns: {', '.join(missing)}"

    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    df["units"] = pd.to_numeric(df["units"], errors="coerce")
    df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce")
    df = df.dropna(subset=["order_date", "units", "unit_price"])
    df["revenue"] = df["units"] * df["unit_price"]
    return df, None


def build_schema_summary(df: pd.DataFrame) -> str:
    min_d = df["order_date"].min().strftime("%Y-%m-%d")
    max_d = df["order_date"].max().strftime("%Y-%m-%d")
    months = sorted(df["order_date"].dt.month.unique().tolist())
    years = sorted(df["order_date"].dt.year.unique().tolist())
    return (
        f"Rows: {len(df)}\n"
        f"Date range: {min_d} to {max_d} (available years: {years}, available months: {months})\n"
        f"Regions: {sorted(df['region'].dropna().astype(str).unique().tolist())}\n"
        f"Categories: {sorted(df['product_category'].dropna().astype(str).unique().tolist())}\n"
        f"Salespeople: {sorted(df['salesperson'].dropna().astype(str).unique().tolist())}"
    )


def get_query_plan(
    client: Groq, question: str, schema_info: str, model_name: str
) -> tuple[dict | None, str | None]:
    system_prompt = load_prompt("prompts/query_plan_system.txt")
    user_msg = f"Dataset summary:\n{schema_info}\n\nQuestion: {question}"
    try:
        resp = client.chat.completions.create(
            model=model_name,
            temperature=0.01,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
            ],
        )
        raw_text = resp.choices[0].message.content
        plan = json.loads(raw_text)
        if not isinstance(plan, dict) or "answerable" not in plan:
            return None, "AI returned an invalid query plan format."
        return plan, None
    except Exception as e:
        return None, f"Groq API error while creating query plan: {e}"


def execute_safe_plan(df: pd.DataFrame, plan: dict) -> tuple[pd.DataFrame | None, str | None]:
    agg = str(plan.get("agg") or "").strip().lower()
    metric = plan.get("metric_column")
    is_distinct_valid = agg in {"distinct", "unique"} and metric in ALLOWED_COLS

    if not plan.get("answerable", False) and not is_distinct_valid:
        return None, NOT_FOUND_MSG

    work = df.copy()
    filters = plan.get("filters") or []
    if not isinstance(filters, list):
        return None, "Invalid filters in query plan."

    for flt in filters:
        if not isinstance(flt, dict):
            continue
        col = flt.get("column")
        op = flt.get("op")
        val = flt.get("value")
        if col not in ALLOWED_COLS or op not in ALLOWED_OPS:
            continue

        if op == "month_eq":
            work = work[work["order_date"].dt.month == int(val)]
        elif op == "year_eq":
            work = work[work["order_date"].dt.year == int(val)]
        elif op == "eq":
            work = work[work[col].astype(str).str.lower() == str(val).lower()]
        elif op == "ne":
            work = work[work[col].astype(str).str.lower() != str(val).lower()]
        elif op == "contains":
            work = work[work[col].astype(str).str.contains(str(val), case=False, na=False)]
        elif op in {"gt", "gte", "lt", "lte"}:
            num_val = float(val)
            if op == "gt":
                work = work[work[col] > num_val]
            elif op == "gte":
                work = work[work[col] >= num_val]
            elif op == "lt":
                work = work[work[col] < num_val]
            elif op == "lte":
                work = work[work[col] <= num_val]

    if work.empty:
        return None, NOT_FOUND_MSG

    limit = plan.get("limit")
    limit_num = limit if isinstance(limit, int) and limit > 0 else None

    if agg in {"distinct", "unique"}:
        target_col = metric if metric in ALLOWED_COLS else "salesperson"
        vals = work[target_col].dropna().astype(str).str.strip()
        vals = vals[vals != ""]
        unique_vals = sorted(vals.unique().tolist())
        if not unique_vals:
            return None, NOT_FOUND_MSG
        result = pd.DataFrame({target_col: unique_vals})
        if limit_num:
            result = result.head(limit_num)
        return result, None

    if metric not in ALLOWED_COLS:
        metric = "revenue"

    if agg not in {"sum", "mean", "count", "min", "max"}:
        agg = "sum"

    group_by = [c for c in (plan.get("group_by") or []) if c in ALLOWED_COLS]

    if group_by:
        result = work.groupby(group_by, as_index=False)[metric].agg(agg)
        result = result.rename(columns={metric: f"{metric}_{agg}"})
        sort_col = plan.get("sort_by")
        if sort_col not in result.columns:
            sort_col = f"{metric}_{agg}"
        asc = bool(plan.get("ascending", False))
        result = result.sort_values(by=sort_col, ascending=asc)
    else:
        val = getattr(work[metric], agg)()
        if agg == "count":
            val = int(val)
        else:
            val = round(float(val), 2)
        result = pd.DataFrame([{f"{metric}_{agg}": val}])

    if limit_num:
        result = result.head(limit_num)

    return result, None


def explain_result(client: Groq, question: str, result_df: pd.DataFrame, model_name: str) -> str:
    system_prompt = load_prompt("prompts/answer_summary_system.txt")
    table_csv = result_df.head(20).to_csv(index=False)
    user_msg = f"Question: {question}\nComputed result table:\n{table_csv}"
    try:
        resp = client.chat.completions.create(
            model=model_name,
            temperature=0.2,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
            ],
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"Could not generate summary due to API error: {e}"


st.title("Sales Data Q&A Chatbot")
st.caption("Ask plain-English questions about your sales CSV. All calculations run in pandas.")

api_key = get_api_key()
selected_model = st.sidebar.selectbox("Groq Model", DEFAULT_MODELS, index=0)
custom_model = st.sidebar.text_input("Custom Model ID (optional)", value="")
model_name = custom_model.strip() if custom_model.strip() else selected_model

if not api_key:
    st.warning("GROQ_API_KEY not found. Set it in your environment or Streamlit secrets.")

uploaded = st.file_uploader("Upload sales_transactions.csv", type=["csv"])
current_source = (
    ("default", "data/sales_transactions.csv")
    if uploaded is None
    else ("upload", uploaded.name, uploaded.size)
)

if st.session_state.get("data_source") != current_source:
    st.session_state["data_source"] = current_source
    st.session_state["messages"] = []

df, err = prepare_dataframe(uploaded)

if err:
    st.error(err)
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

st.subheader("Data Preview")
st.caption(
    f"Source: {'Uploaded CSV (' + uploaded.name + ')' if uploaded is not None else 'Default (data/sales_transactions.csv)'} | "
    f"Rows: {len(df)}"
)
st.dataframe(df.head(15), use_container_width=True)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "table" in msg and msg["table"] is not None:
            st.dataframe(msg["table"], use_container_width=True)
        if "plan" in msg and msg["plan"] is not None:
            with st.expander("Query Plan Used"):
                st.json(msg["plan"])

question = st.chat_input("Ask a question (e.g., Top region in March?)")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    if not api_key:
        reply = "Missing GROQ_API_KEY. Please configure it to ask AI questions."
        st.session_state.messages.append({"role": "assistant", "content": reply})
        with st.chat_message("assistant"):
            st.error(reply)
    else:
        client = Groq(api_key=api_key)
        schema_info = build_schema_summary(df)
        plan, plan_err = get_query_plan(client, question, schema_info, model_name)

        if plan_err:
            st.session_state.messages.append({"role": "assistant", "content": plan_err})
            with st.chat_message("assistant"):
                st.error(plan_err)
        else:
            result_df, exec_err = execute_safe_plan(df, plan)
            if exec_err:
                st.session_state.messages.append(
                    {"role": "assistant", "content": exec_err, "plan": plan}
                )
                with st.chat_message("assistant"):
                    st.markdown(exec_err)
                    with st.expander("Query Plan Used"):
                        st.json(plan)
            else:
                summary = explain_result(client, question, result_df, model_name)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": summary,
                        "table": result_df,
                        "plan": plan,
                    }
                )
                with st.chat_message("assistant"):
                    st.markdown(summary)
                    st.dataframe(result_df, use_container_width=True)
                    with st.expander("Query Plan Used"):
                        st.json(plan)