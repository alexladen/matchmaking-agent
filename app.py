import os
import streamlit as st
from openai import OpenAI
import data_tools as dt
from agent import answer_question, Usage

st.set_page_config(page_title="Matchmaking CEO Agent", page_icon="💍", layout="wide")

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
MAX_QUESTIONS = 30  # per browser session -- protects your $10 budget

EXAMPLES = [
    "Does enforcing same education plus an age gap of at most 3 years improve success? How many couples would we lose?",
    "Does the age gap matter once we control for education match and husband's age?",
    "At what husband and wife ages does success drop sharply?",
    "Which factors are most strongly related to marriage success?",
    "Which acquisition channel has the lowest CAC compared with VIP fee revenue?",
]


@st.cache_data
def get_df():
    return dt.load_data()


@st.cache_resource
def get_conn():
    return dt.make_connection(get_df())


@st.cache_resource
def get_client():
    key = os.getenv("OPENAI_API_KEY") or st.secrets.get("OPENAI_API_KEY", None)
    return OpenAI(api_key=key) if key else None


@st.cache_resource
def answer_cache():
    return {}  # same question -> reuse answer, no extra API cost


df, conn, client = get_df(), get_conn(), get_client()
if "usage" not in st.session_state:
    st.session_state.usage, st.session_state.history = Usage(), []

st.title("💍 Matchmaking CEO Analytics Agent")
st.caption("Dataset: Marriage_Data.xlsx (synthetic, observational). All numbers come from running real "
           "analysis on this data; the AI only plans the analysis and explains the result.")

with st.sidebar:
    st.header("API budget")
    u = st.session_state.usage
    st.metric("Estimated spend this session", f"${u.cost:.4f}")
    st.write(f"{u.calls} API calls · {u.prompt + u.completion:,} tokens")
    st.write(f"Questions asked: {len(st.session_state.history)} / {MAX_QUESTIONS}")
    st.write(f"Model: `{MODEL}`")
    if client is None:
        st.error("No OPENAI_API_KEY found. Dashboard works; Q&A is disabled.")

tab_dash, tab_ask = st.tabs(["📊 CEO Dashboard", "🤖 Ask the Data"])

# ---------------- Dashboard ----------------
with tab_dash:
    cols = st.columns(5)
    for c, (label, val) in zip(cols, dt.kpis(df).items()):
        c.metric(label, val)
    st.subheader("Success rate (%) by couple characteristic")
    tables = dt.dashboard_tables(df)
    names = list(tables)
    for i in range(0, len(names), 2):
        left, right = st.columns(2)
        for col, name in zip((left, right), names[i:i + 2]):
            with col:
                st.markdown(f"**{name}**")
                st.bar_chart(tables[name]["Success rate %"], height=250)
                with st.expander("Show numbers"):
                    st.dataframe(tables[name])
    st.subheader("HW#1 recommendations tested against this data")
    st.dataframe(dt.hw1_check(df), use_container_width=True, hide_index=True)
    st.info("These are associations in synthetic data, not proof of cause and effect.")

# ---------------- Q&A ----------------
def render(r):
    if r["error"]:
        st.error(f"Something went wrong: {r['error']}")
        return
    rep = r["report"]
    st.markdown(f"### {rep.get('headline','')}")
    for f in rep.get("findings", []):
        st.markdown(f"- {f}")
    if r["result"] is not None:
        st.dataframe(r["result"], use_container_width=True)
    if rep.get("recommendations"):
        st.markdown("**Recommendations**")
        for x in rep["recommendations"]:
            st.markdown(f"- {x}")
    if rep.get("calculation"):
        with st.expander("How was this calculated?"):
            st.write(rep["calculation"])
            plan = r["plan"] or {}
            st.write(f"Tool: `{plan.get('tool')}` — {plan.get('approach','')}")
            if plan.get("sql"):
                st.code(plan["sql"], language="sql")
    if rep.get("caveats") or rep.get("missing_info"):
        with st.expander("Caveats and missing information", expanded=True):
            for x in rep.get("caveats", []):
                st.markdown(f"- ⚠️ {x}")
            for x in rep.get("missing_info", []):
                st.markdown(f"- ❓ {x}")


with tab_ask:
    def set_q(q):
        st.session_state.q = q

    st.write("Ask in plain English, or click an example:")
    for q in EXAMPLES:
        st.button(q, on_click=set_q, args=(q,), key=f"ex_{q}")
    question = st.text_area("Your question", key="q", height=80)
    go = st.button("Analyze", type="primary", disabled=client is None)

    if go and question.strip():
        if len(st.session_state.history) >= MAX_QUESTIONS:
            st.warning("Question limit reached for this session (budget protection). Reload to reset.")
        else:
            key = question.strip().lower()
            cache = answer_cache()
            if key in cache:
                res = cache[key]
            else:
                with st.spinner("Planning and running the analysis..."):
                    res = answer_question(client, MODEL, question.strip(), df, conn, st.session_state.usage)
                if not res["error"]:
                    cache[key] = res
            st.session_state.history.insert(0, res)

    for i, r in enumerate(st.session_state.history):
        st.divider()
        st.markdown(f"**Q: {r['question']}**")
        render(r)
