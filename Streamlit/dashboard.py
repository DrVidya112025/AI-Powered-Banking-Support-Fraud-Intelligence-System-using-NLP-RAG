"""Banking Support & Fraud Intelligence dashboard for banking_ai_project_3.

Put this file in the project root (next to the app/ and models/ folders) and run:
    python -m streamlit run dashboard.py
"""
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
import sklearn
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PROCESSED = ROOT / "data" / "processed"
REQUIRED_SKLEARN = "1.10.0"

FRAUD_SIGNALS = r"unauthori[sz]ed|(didn['’]?t|did not|never) (make|made|authori[sz]|request|sign)|don['’]?t recogni[sz]e|do not recogni[sz]e|without my|stolen|hacked|scam|phish|fraud|sim swap|skimm"
TONES = {
    "Urgent": r"urgent|immediately|asap|right now|right away|emergency|hurry|quickly|block (my|the)",
    "Frustrated": r"frustrat|angry|annoyed|fed up|worst|useless|ridiculous|pathetic|unacceptable|disappoint|still (not|no|pending|waiting)|no (response|reply)|how many times",
    "Anxious": r"worried|scared|afraid|panic|anxious|please help|is my (account|money) safe|lost (all|my money)",
}


# ------------------------------------------------------------------ loading
@st.cache_resource(show_spinner="Loading the project's services...")
def services():
    from app.modules.decision_support_service import assess_customer_case, classify_policy_risk
    from app.modules.fraud_service import predict_fraud_risk
    from app.modules.rag_service import answer_customer_query
    return {"rag": answer_customer_query, "fraud": predict_fraud_risk,
            "policy_risk": classify_policy_risk, "assess": assess_customer_case}


@st.cache_resource
def intent_model():
    import joblib
    return joblib.load(ROOT / "models" / "best_intent_classifier.joblib")


@st.cache_data
def read_csv(relative):
    path = PROCESSED / relative
    return pd.read_csv(path) if path.exists() else None


@st.cache_resource
def ticket_search():
    tickets = read_csv("support_tickets_cleaned.csv")
    if tickets is None:
        return None
    unique = tickets.drop_duplicates("query_text").reset_index(drop=True)
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    return unique, vec, vec.fit_transform(unique.query_text.astype(str))


def similar_tickets(query, k=3):
    found = ticket_search()
    if not found:
        return []
    tickets, vec, matrix = found
    scores = linear_kernel(vec.transform([query]), matrix).ravel()
    return [(tickets.iloc[i], float(scores[i])) for i in scores.argsort()[::-1][:k] if scores[i] > 0.1]


# ------------------------------------------------------------------ logic
def sentiment_of(text):
    return next((tone for tone, pattern in TONES.items() if re.search(pattern, text, re.I)), "Neutral")


def group_intent(query, detected, category):
    """Map the service's detailed intents to Fraud / Loan / KYC / General."""
    names = " ".join(detected).lower()
    if re.search(FRAUD_SIGNALS, query, re.I) or re.search(r"fraud|unauthor|phish|stolen", names):
        return "Fraud"
    for label, pattern in (("KYC", r"kyc|aadhaar"), ("Loan", r"loan|emi(_|\b)")):
        if re.search(pattern, names):
            return label
    if not detected and category in ("Loan", "KYC"):
        return category
    if not detected and str(category).startswith("Fraud"):
        return "Fraud"
    return "General"


def overall_risk(query, intent, policy="", alert=""):
    """Banner level: the highest of the policy amount band and the ML alert."""
    levels = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
    checks = [levels[v.upper()] for v in (policy, alert) if v.upper() in levels]
    if intent == "Fraud":
        severe = re.search(r"otp|phish|sim swap|cvv|stolen|hacked|multiple|several", query, re.I)
        floor = 2 if severe or not checks else 0   # no amount to judge by: stay High
    else:
        floor = 1 if intent in ("KYC", "Loan") else 0
    return ["Low", "Medium", "High"][max([floor, *checks])]


def actions_for(intent, tone, query):
    out = []
    if intent == "Fraud":
        if re.search(r"card|atm|otp|upi|net ?banking|cvv|sim", query, re.I):
            out.append(("Block card", "Ask an authorised agent to block the card or payment channel."))
        out.append(("Escalate ticket", "Send to the fraud team."))
        out.append(("Request documents", "Collect transaction date, amount, reference number and statement."))
    elif intent == "KYC":
        out.append(("Request documents", "Ask for the documents listed in the KYC policy."))
    elif intent == "Loan":
        out.append(("Request documents", "Ask for the application number and income documents."))
    if intent != "Fraud" and tone != "Neutral":
        out.append(("Escalate ticket", "Hand over to a human agent because the customer is upset or in a hurry."))
    return out


def mask(text):
    text = re.sub(r"[\w.+-]+@[\w-]+\.\w[\w.]*", "<EMAIL>", text)
    text = re.sub(r"\b[A-Z]{5}\d{4}[A-Z]\b", "<PAN>", text, flags=re.I)
    text = re.sub(r"(?<![₹\d,])\d(?:[ -]?\d){8,18}(?!\d)", "<NUMBER>", text)
    return re.sub(r"\b(otp|pin|cvv|password)(\s*(is|:|=)\s*)\S+", r"\1\2<SECRET>", text, flags=re.I)


def claude_reply(key, query, grounded, tone, risk):
    key = key.strip().strip("\"'")
    if not key.startswith("sk-ant-api"):
        raise ValueError("Use an Anthropic API key (starts with sk-ant-api).")
    system = ("You draft replies for a bank support agent. Use only the rules and numbers in POLICY TEXT. "
              "If it does not answer the question, say so and offer a human agent. Never ask for OTP, PIN, CVV or password. "
              "Never claim a card was blocked, a ticket escalated or a refund approved.")
    res = requests.post("https://api.anthropic.com/v1/messages", timeout=60,
                        headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
                        json={"model": os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-6"), "max_tokens": 1000, "system": system,
                              "messages": [{"role": "user", "content": f"POLICY TEXT:\n{grounded}\n\nSENTIMENT: {tone}\nRISK: {risk}\nCUSTOMER: {mask(query)}"}]})
    if not res.ok:
        raise RuntimeError(f"{res.status_code}: {res.text[:300]}")
    return "".join(b["text"] for b in res.json()["content"] if b["type"] == "text")


def show(value):
    if isinstance(value, dict):
        for k, v in value.items():
            st.write(f"**{str(k).replace('_', ' ').capitalize()}:** {v}")
    else:
        st.write(value)


def analyse(query, amount, hour, key):
    s = services()
    if amount > 0:
        full = s["assess"](query=query, amount_inr=amount, hour_of_day=hour)
        rag = s["rag"](query)
        detected, answer = full["detected_intents"], full["policy_answer"]
    else:
        full, rag = None, s["rag"](query)
        detected, answer = rag["intents"], rag["answer"]
    try:
        category = intent_model().predict([query])[0]
    except Exception:
        category = "unavailable"
    intent, tone = group_intent(query, detected, category), sentiment_of(query)
    policy = str(full["policy_risk_assessment"].get("category", "")) if full else ""
    alert = str(full["fraud_assessment"].get("risk_level", "")) if full else ""
    risk = overall_risk(query, intent, policy, alert)
    reply, note = answer, "Grounded answer from the project's RAG service"
    if key:
        try:
            reply, note = claude_reply(key, query, answer, tone, risk), "Drafted by Claude from the retrieved policy text"
        except Exception as e:
            st.error(f"Claude call failed, showing the RAG answer instead: {e}")
    return {"query": query, "intent": intent, "detected": detected, "category": category, "tone": tone, "risk": risk,
            "reply": reply, "note": note, "sources": rag["sources"], "full": full, "amount": amount,
            "id": datetime.now().strftime("%H%M%S%f")}


# ------------------------------------------------------------------ pages
def support_page():
    st.header("Customer support")
    with st.sidebar:
        key = st.text_input("Anthropic API key (optional)", os.environ.get("ANTHROPIC_API_KEY", ""), type="password",
                            help="Rewrites the policy answer as a reply. The masked query is sent to Anthropic.")
    with st.form("query"):
        query = st.text_area("Customer query", "I see a transaction of Rs 10000 that I didn't make.")
        a, b = st.columns(2)
        amount = a.number_input("Transaction amount in ₹ (0 if none)", 0.0, 10_000_000.0, 10000.0, 500.0)
        hour = b.slider("Hour of transaction", 0, 23, 14)
        go = st.form_submit_button("Analyse", type="primary")
    if go and query.strip():
        st.session_state.case = None
        try:
            with st.spinner("Analysing..."):
                st.session_state.case = analyse(query, amount, hour, key)
        except Exception as e:
            st.error("The analysis failed.")
            st.exception(e)
    case = st.session_state.get("case")
    if not case:
        return
    st.caption("Result for: " + case["query"])

    box, label = {"High": (st.error, "🔴 HIGH RISK"), "Medium": (st.warning, "🟠 MEDIUM RISK"),
                  "Low": (st.success, "🟢 LOW RISK")}[case["risk"]]
    box(f"**{label}: {case['intent']}**")
    st.caption("The banner takes the highest of the complaint type, the policy amount band and the ML alert. "
               "A Low banner does not close a fraud complaint: follow the suggested actions.")
    full = case["full"]
    if full:
        st.subheader(f"Transaction assessment for ₹{case['amount']:,.0f}")
        left, right = st.columns(2)
        with left:
            st.markdown("##### Policy amount risk")
            show(full["policy_risk_assessment"])
        with right:
            st.markdown("##### ML fraud alert")
            show(full["fraud_assessment"])
        st.caption("These are separate checks and can disagree. The model score is not a probability of fraud.")

    a, b, c = st.columns(3)
    a.metric("Intent", case["intent"])
    b.metric("Sentiment", case["tone"])
    c.metric("Classifier category", str(case["category"]))
    st.caption("Detected intents: " + (", ".join(case["detected"]) or "none") + ". Sentiment uses word rules, not the experimental model.")

    st.subheader("Response")
    st.caption(case["note"] + ". Review before sending.")
    st.markdown(case["reply"])

    st.subheader("Suggested actions")
    st.caption("Buttons only record a decision. No card is blocked and no real ticket is created.")
    log = st.session_state.setdefault("log", [])
    actions = actions_for(case["intent"], case["tone"], case["query"])
    if not actions:
        st.write("No action needed.")
    for name, why in actions:
        left, right = st.columns([1, 3])
        done = any(e["case"] == case["id"] and e["action"] == name for e in log)
        if left.button(("✓ " if done else "") + name, key=case["id"] + name, disabled=done):
            log.append({"case": case["id"], "action": name, "intent": case["intent"], "risk": case["risk"],
                        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
            st.rerun()
        right.write(why)
    if full and full.get("agent_recommendations"):
        st.markdown("##### Agent recommendations")
        for item in full["agent_recommendations"]:
            st.write("- " + str(item))
    if log:
        frame = pd.DataFrame(log)
        st.dataframe(frame, hide_index=True)
        st.download_button("Download action log", frame.to_csv(index=False), "action_log.csv", "text/csv")

    st.subheader("Retrieved evidence")
    policies, tickets, cases = st.tabs(["Policy sources", "Past tickets", "Fraud case histories"])
    with policies:
        for src in case["sources"]:
            st.write(f"**{src['source']}** · {src['section']} · similarity {src['score']:.3f}")
    with tickets:
        found = similar_tickets(case["query"])
        if not found:
            st.write("Nothing similar found.")
        for row, score in found:
            with st.expander(f"{row.get('ticket_id', '')} · {row.get('category', '')} · similarity {score:.2f}"):
                st.write("**Customer:** " + str(row.get("query_text", "")))
                st.write("**Resolution:** " + str(row.get("resolution_text", "not recorded")))
    with cases:
        tx = read_csv("transactions_cleaned.csv")
        if case["intent"] != "Fraud" or case["amount"] <= 0 or tx is None:
            st.write("Shown for fraud queries with a transaction amount.")
        else:
            fraud = tx[tx.fraud_label == 1]
            near = fraud.loc[(fraud.amount_inr - case["amount"]).abs().sort_values().index[:5]]
            cols = ["transaction_id", "amount_inr", "transaction_type", "merchant_category", "city", "hour_of_day", "fraud_reason"]
            st.caption("Confirmed fraud cases closest in amount (synthetic data).")
            st.dataframe(near[[c for c in cols if c in near]], hide_index=True)


def fraud_page():
    st.header("Fraud check")
    with st.form("fraud"):
        a, b = st.columns(2)
        amount = a.number_input("Amount (₹)", 1.0, 10_000_000.0, 10000.0, 500.0)
        hour = b.slider("Hour of day", 0, 23, 14)
        go = st.form_submit_button("Score", type="primary")
    if go:
        try:
            s = services()
            result = s["fraud"](amount, hour)
            a, b = st.columns(2)
            a.metric("Model score", f"{result['fraud_percentage']:.2f}%")
            b.metric("ML alert", str(result["risk_level"]))
            st.info(str(result["recommendation"]))
            st.markdown("##### Policy amount risk")
            show(s["policy_risk"](amount))
        except Exception as e:
            st.error("Scoring failed.")
            st.exception(e)

    st.subheader("Score a CSV")
    st.write("Columns needed: `amount_inr` and `hour_of_day`. Up to 500 rows are scored.")
    up = st.file_uploader("Transactions", type="csv")
    if up:
        try:
            rows = pd.read_csv(up).dropna(subset=["amount_inr", "hour_of_day"]).head(500)
            results = [services()["fraud"](float(r.amount_inr), int(r.hour_of_day)) for r in rows.itertuples()]
            rows["model_score_%"] = [r["fraud_percentage"] for r in results]
            rows["ml_alert"] = [r["risk_level"] for r in results]
            st.dataframe(rows, hide_index=True)
            st.download_button("Download results", rows.to_csv(index=False), "fraud_scores.csv", "text/csv")
        except Exception as e:
            st.error(f"Could not score this file: {e}")


def insights_page():
    st.header("Data insights")
    tickets, tx = read_csv("support_tickets_cleaned.csv"), read_csv("transactions_cleaned.csv")
    if tickets is not None:
        a, b, c = st.columns(3)
        a.metric("Support tickets", len(tickets))
        b.metric("Unique queries", tickets.query_text.nunique())
        c.metric("Escalated", f"{(tickets.escalated == 'Yes').mean():.0%}")
        for column, title in (("category", "Tickets by category"), ("risk_level", "Tickets by risk level"),
                              ("sentiment", "Tickets by sentiment label"), ("channel", "Tickets by channel")):
            st.subheader(title)
            st.bar_chart(tickets[column].value_counts())
    if tx is not None:
        st.subheader("Transactions")
        a, b = st.columns(2)
        a.metric("Transactions", f"{len(tx):,}")
        b.metric("Fraud rate", f"{tx.fraud_label.mean():.1%}")
        st.write("Fraud cases by hour of day")
        st.bar_chart(tx.groupby("hour_of_day").fraud_label.sum())
    if tickets is None and tx is None:
        st.warning(f"No cleaned data found in {PROCESSED}")


def evaluation_page():
    st.header("Model evaluation")
    rag = read_csv("reports/rag_retrieval_evaluation.csv")
    if rag is not None:
        st.subheader("RAG retrieval")
        a, b = st.columns(2)
        for column, col, title in (("top1_correct", a, "Top-1 correct policy"), ("top3_correct", b, "Top-3 correct policy")):
            if column in rag:
                values = rag[column].dropna().astype(str).str.lower()
                col.metric(title, f"{(values == 'true').mean():.0%}" if len(values) else "n/a")
        st.caption("Measured on a small set of questions that was also used while tuning the content.")
        st.dataframe(rag, hide_index=True)
    for title, name in (("Fraud model comparison", "fraud_numeric_only_comparison"), ("Threshold validation", "fraud_threshold_validation"),
                        ("Reserved period evaluation", "fraud_reserved_evaluation"), ("Intent model comparison", "intent_model_comparison")):
        st.subheader(title)
        report = read_csv(f"reports/{name}.csv")
        if report is None:
            st.write("Report not found.")
        else:
            st.dataframe(report, hide_index=True)
    st.info("The reserved period had been examined in earlier experiments, so treat its results as exploratory.")


def main():
    st.set_page_config(page_title="Banking Support & Fraud Intelligence", page_icon="🏦", layout="wide")
    with st.sidebar:
        st.title("🏦 Bank Intelligence")
        page = st.radio("Page", ["Customer support", "Fraud check", "Data insights", "Model evaluation"])
        st.caption("Demonstration on synthetic data. Human review is required.")
    if sklearn.__version__ != REQUIRED_SKLEARN:
        st.error(f"This Python has scikit-learn {sklearn.__version__}, but the models need {REQUIRED_SKLEARN}. "
                 f"Run: \"{sys.executable}\" -m pip install scikit-learn=={REQUIRED_SKLEARN}  then restart Streamlit.")
        st.stop()
    {"Customer support": support_page, "Fraud check": fraud_page,
     "Data insights": insights_page, "Model evaluation": evaluation_page}[page]()


main()
