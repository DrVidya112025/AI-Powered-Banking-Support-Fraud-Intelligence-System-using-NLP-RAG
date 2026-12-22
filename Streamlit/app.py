"""AI-Powered Banking Support & Fraud Intelligence dashboard.

Run:  streamlit run app.py
Support assistant: NLP -> RAG (FAISS) -> LLM response -> risk -> actions.
Built on notebooks 01-03 and 05. Data is read from a folder or from uploaded files.
"""
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import faiss
import plotly.express as px
import requests
import streamlit as st
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_recall_curve, precision_score, recall_score)
from sklearn.metrics.pairwise import linear_kernel
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_union
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None

SEED = 42
POLICY_FILES = {"fraud": "fraud_handling_policy.txt", "kyc": "kyc_policy.txt",
                "loan": "loan_processing_policy.txt", "refund": "refund_dispute_policy.txt"}
POLICY_NAMES = {"fraud": "Fraud Handling Policy", "kyc": "KYC Policy",
                "loan": "Loan Processing Policy", "refund": "Refund & Dispute Policy"}
REQUIRED = ["01_support_tickets.csv", "02_transactions.csv", "04_qa_pairs.json", *POLICY_FILES.values()]
DEFAULT_DIR = r"D:\HCL_PROJECTS\AI-Powered Banking Support & Fraud Intelligence System using NLP + RAG\RAG_Banking_DataSet-20261215T032525Z-1-001\RAG_Banking_DataSet\files"


# ------------------------------------------------------------------ data
def find_data_dir():
    here = Path(__file__).resolve().parent
    for p in [os.environ.get("BANK_DATA_DIR"), DEFAULT_DIR, here / "data", here / "files", here]:
        if p and (Path(p) / REQUIRED[0]).exists():
            return str(p)
    return ""


@st.cache_data
def load_data(folder, stamp):
    d = Path(folder)
    tickets = pd.read_csv(d / "01_support_tickets.csv", parse_dates=["date_created"])
    txns = pd.read_csv(d / "02_transactions.csv", parse_dates=["timestamp"])
    qa = pd.DataFrame(json.loads((d / "04_qa_pairs.json").read_text(encoding="utf-8")))
    policies = {k: (d / v).read_text(encoding="utf-8") for k, v in POLICY_FILES.items()}
    return tickets, txns, qa, policies


# ------------------------------------------------------------------ intent + risk (notebook 02)
ORDER = {"Low": 0, "Medium": 1, "High": 2}
INV = {v: k for k, v in ORDER.items()}
HIGH_KW = r"sim swap|phish|vishing|never requested|multiple|several|abroad|international|cross-border|hacked|takeover|cvv|compromis|skimm|without (my )?(consent|knowledge)|but i'?m in "
MED_KW = r"recurring|monthly|merchant|dispute|not delivered|never received"
CONF_THRESHOLD = 0.55
URGENT = {"Angry", "Urgent", "Frustrated", "Anxious"}
ACTIONS = {"High": "Immediate escalation: block payment instruments, reset credentials, notify the fraud risk team within 1 hour (Fraud Policy §6)",
           "Medium": "Senior agent review", "Low": "Standard agent handling"}


def normalise(t):
    t = re.sub(r"\b\d{1,2}[-/ ][A-Za-z]{3}[-/ ]\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b", " <DATE> ", t)
    t = re.sub(r"₹\s?[\d,]+(?:\.\d+)?(?:\s?(?:lakh|L|crore|cr))?", " <AMT> ", t, flags=re.I)
    return re.sub(r"\s+", " ", t).strip().lower()


def parse_amount(text):
    m = re.search(r"₹\s?(\d[\d,]*(?:\.\d+)?)\s?(lakh|l\b|crore|cr\b)?", text, flags=re.I)
    if not m:
        return None
    v, u = float(m.group(1).replace(",", "")), (m.group(2) or "").lower()
    return v * 1e5 if u in ("lakh", "l") else v * 1e7 if u in ("crore", "cr") else v


def rule_risk(text, category):
    if category != "Fraud/Unauthorized":
        return "Low"
    t, amt = text.lower(), parse_amount(text)
    if re.search(HIGH_KW, t) or (amt and amt > 50000):
        return "High"
    if re.search(MED_KW, t) or (amt and amt >= 10000):
        return "Medium"
    return "Low"


def tfidf():
    return make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                      TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2))


@st.cache_resource(show_spinner="Training intent and risk models...")
def intent_models(folder, stamp):
    tickets = load_data(folder, stamp)[0]
    text = tickets.query_text.map(normalise)
    cat = Pipeline([("tfidf", tfidf()), ("clf", RandomForestClassifier(n_estimators=300, random_state=SEED))])
    risk = Pipeline([("tfidf", tfidf()), ("clf", LogisticRegression(C=10, max_iter=2000, class_weight="balanced"))])
    return cat.fit(text, tickets.category), risk.fit(text, tickets.risk_level)


def predict_intent(models, message, sentiment="Neutral"):
    cat_model, risk_model = models
    t = normalise(message)
    proba = cat_model.predict_proba([t])[0]
    cat, conf = cat_model.classes_[proba.argmax()], float(proba.max())
    risk = risk_model.predict([t])[0]
    if cat == "Fraud/Unauthorized":   # policy rules can raise the ML risk, never lower it
        risk = INV[max(ORDER[risk], ORDER[rule_risk(message, cat)])]
    priority = "P1" if (risk == "High" or (sentiment in URGENT and risk != "Low")) else "P2" if risk == "Medium" else "P3"
    return {"category": cat, "confidence": conf, "risk": risk, "priority": priority,
            "action": ACTIONS[risk], "proba": dict(zip(cat_model.classes_, proba))}


# ------------------------------------------------------------------ retrieval (notebook 03)
@dataclass
class Chunk:
    doc: str
    section: str
    title: str
    clause: str | None
    text: str

    @property
    def cite(self):
        return f"{POLICY_NAMES[self.doc]} §{self.clause or self.section}"

    @property
    def content(self):
        return f"{POLICY_NAMES[self.doc]} | {self.title}\n{self.text}"


def chunk_policy(doc, text):
    chunks, sec, title, buf, clauses, cur = [], None, None, [], [], None

    def flush():
        if sec is None:
            return
        body = "\n".join(buf).strip()
        if body:
            chunks.append(Chunk(doc, sec, title, None, body))
        for cid, lines in clauses:
            chunks.append(Chunk(doc, sec, title, cid, "\n".join(lines).strip()))

    for ln in text.splitlines():
        m = re.match(r"^(\d+)\.\s+([A-Z]{2}.*)$", ln)
        c = re.match(r"^\s{0,2}(\d+\.\d+)\s", ln)
        if m:
            flush()
            sec, title = m.group(1), re.sub(r"\s*\(.*?\)", "", m.group(2)).title()
            buf, clauses, cur = [], [], None
        elif sec is None:
            continue
        elif c:
            cur = [ln.strip()]
            clauses.append((c.group(1), cur))
            buf.append(ln)
        elif ln.strip():
            buf.append(ln)
            if cur is not None:
                cur.append(ln.strip())
    flush()
    return chunks


TOKEN = re.compile(r"[a-z0-9₹]+")
STOP = set("a an the of to in on for and or is are was be by with at as it this that from my i me can do does what how will should if you your we our not no any".split())
GLOSSARY = {"document": ["ovd", "identification", "checklist"], "refund": ["credit", "reversal", "liability"],
            "otp": ["phishing", "sim", "credential"], "fix": ["update", "correction"], "often": ["periodic", "review"],
            "update": ["periodic", "review"], "late": ["delay"], "reject": ["rejection"],
            "lock": ["suspend", "block", "reset"], "pause": ["restructur", "moratorium"], "salary": ["neft", "credit"]}


def stem(w):
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and not w.endswith("ss") and len(w) - len(suf) >= 3:
            w = w[:-len(suf)]
            break
    return w[:-1] if w.endswith("e") and len(w) > 4 else w


def toks(t):
    return [stem(w) for w in TOKEN.findall(t.lower()) if w not in STOP]


class Retriever:
    """TF-IDF cosine + BM25, merged with Reciprocal Rank Fusion."""

    def __init__(self, chunks):
        self.chunks = chunks
        docs = [toks(c.content) for c in chunks]
        self.vec = TfidfVectorizer(tokenizer=str.split, lowercase=False, ngram_range=(1, 2),
                                   sublinear_tf=True, token_pattern=None)
        self.X = self.vec.fit_transform([" ".join(d) for d in docs])
        self.tf, self.len = [Counter(d) for d in docs], [len(d) for d in docs]
        self.avg = sum(self.len) / len(docs)
        df = Counter(w for d in docs for w in set(d))
        self.idf = {w: math.log(1 + (len(docs) - n + .5) / (n + .5)) for w, n in df.items()}

    def bm25(self, qt, k1=1.5, b=0.75):
        return np.array([sum(self.idf[w] * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * dl / self.avg))
                             for w in qt if w in tf) for tf, dl in zip(self.tf, self.len)], dtype=float)

    def search(self, q, k=3, docs=None):
        mask = np.array([docs is None or c.doc in docs for c in self.chunks])
        qt = toks(q)
        qt += [stem(x) for t in qt for x in GLOSSARY.get(t, [])]
        cos = linear_kernel(self.vec.transform([" ".join(qt)]), self.X).ravel()
        fused = np.zeros(len(self.chunks))
        for s in (cos, self.bm25(qt)):
            for r, i in enumerate(np.argsort(-np.where(mask, s, -1))[:50]):
                fused[i] += 1 / (60 + r + 1)
        order = np.argsort(-np.where(mask, fused, -1))[:k]
        return [(self.chunks[i], float(fused[i]), float(cos[i])) for i in order if mask[i]]


@st.cache_resource
def retriever_for(folder, stamp):
    policies = load_data(folder, stamp)[3]
    return Retriever([c for d, t in policies.items() for c in chunk_policy(d, t)])


CATEGORY_TO_DOCS = {"Fraud/Unauthorized": ["fraud", "refund"], "Loan": ["loan", "refund"],
                    "KYC": ["kyc"], "Account Access": ["kyc", "fraud", "refund"]}
UNCOVERED = re.compile(r"net ?banking.*(lock|access|login)|locked out|salary|joint account", re.I)
# ------------------------------------------------------------------ assistant: NLP layer
FRAUD_SIGNALS = re.compile(r"unauthori[sz]ed|(didn['’]?t|did not|never) (make|made|authori[sz]|request|sign)|without my|stolen|hacked|scam|phish|fraud|sim swap|skimm|cvv|unknown (merchant|transaction)", re.I)
TONE_WORDS = {
    "Urgency": r"urgent|immediately|asap|right now|right away|emergency|hurry|quickly|today itself|block (my|the)",
    "Frustration": r"frustrat|angry|annoyed|fed up|worst|useless|ridiculous|pathetic|unacceptable|disappoint|still (not|no|pending|waiting)|again and again|no (one|response|reply)|how many times|!!",
    "Anxiety": r"worried|scared|afraid|panic|anxious|please help|is my (account|money) safe|lost (all|my money)",
}


def detect_sentiment(text):
    """Word-list rules: returns (label, matched words)."""
    found = {k: [m.group(0) for m in re.finditer(p, text, re.I)] for k, p in TONE_WORDS.items()}
    found = {k: v for k, v in found.items() if v}
    label = next((k for k in ("Urgency", "Frustration", "Anxiety") if k in found), "Neutral")
    return label, [w for v in found.values() for w in v]


def analyse(models, message):
    r = predict_intent(models, message)
    fraud_signal = bool(FRAUD_SIGNALS.search(message))
    unsure = r["confidence"] < CONF_THRESHOLD and not fraud_signal
    if fraud_signal or (r["category"] == "Fraud/Unauthorized" and not unsure):
        intent = "Fraud"
    elif not unsure and r["category"] in ("Loan", "KYC"):
        intent = r["category"]
    else:
        intent = "General"
    tone, words = detect_sentiment(message)
    risk = {"Fraud": "High", "KYC": "Medium", "Loan": "Medium", "General": "Low"}[intent]
    priority = "P1" if risk == "High" else "P2" if risk == "Medium" or tone != "Neutral" else "P3"
    return {"intent": intent, "model_category": r["category"], "confidence": r["confidence"], "unsure": unsure,
            "fraud_signal": fraud_signal, "sentiment": tone, "words": words, "risk": risk, "priority": priority}


def suggest_actions(a, message):
    out = []
    if a["intent"] == "Fraud":
        if re.search(r"card|cvv|atm|otp|sim|net ?banking|upi", message, re.I):
            out.append(("Block card", "Block the affected card or payment instrument and reset credentials."))
        out.append(("Escalate ticket", "Send to the fraud risk team (Fraud Policy §6)."))
        out.append(("Request documents", "Ask for transaction date, amount, reference number and a bank statement."))
    elif a["intent"] == "KYC":
        out.append(("Request documents", "Ask for the identity and address documents listed in the KYC Policy."))
    elif a["intent"] == "Loan":
        out.append(("Request documents", "Ask for the loan application number and income documents."))
    if a["intent"] != "Fraud" and (a["unsure"] or a["sentiment"] != "Neutral"):
        out.append(("Escalate ticket", "Hand over to a human agent (unclear request or upset customer)."))
    return out


# ------------------------------------------------------------------ assistant: RAG
EMBED_MODEL = os.environ.get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")


@st.cache_resource(show_spinner="Loading embedding model (first run downloads it)...")
def load_encoder():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(EMBED_MODEL), None
    except Exception as e:
        return None, f"{type(e).__name__}: {str(e)[:150]}"


class VectorStore:
    """Texts -> embeddings -> FAISS inner-product index (cosine on unit vectors)."""

    def __init__(self, texts, encoder):
        self.texts, self.encoder = texts, encoder
        if encoder is None:   # fallback: TF-IDF + SVD vectors (word overlap, little real meaning)
            self.tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
            X = self.tfidf.fit_transform(texts)
            self.svd = TruncatedSVD(max(2, min(128, min(X.shape) - 1)), random_state=SEED).fit(X)
        vectors = self.embed(texts)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def embed(self, texts):
        if self.encoder is None:
            v = self.svd.transform(self.tfidf.transform(texts))
        else:
            v = self.encoder.encode(texts, show_progress_bar=False)
        v = np.ascontiguousarray(v, dtype="float32")
        faiss.normalize_L2(v)
        return v

    def search(self, query, k):
        scores, ids = self.index.search(self.embed([query]), min(k, len(self.texts)))
        return [(int(i), float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]


def mask_pii(text):
    text = re.sub(r"[\w.+-]+@[\w-]+\.\w[\w.]*", "<EMAIL>", str(text))
    text = re.sub(r"\b[A-Z]{5}\d{4}[A-Z]\b", "<PAN>", text, flags=re.I)
    text = re.sub(r"(?<![₹\d,])\d(?:[ -]?\d){8,18}(?!\d)", "<NUMBER>", text)
    return re.sub(r"\b(otp|pin|cvv|password)(\s*(is|:|=)\s*)\S+", r"\1\2<SECRET>", text, flags=re.I)


@st.cache_resource(show_spinner="Building FAISS indexes...")
def knowledge_base(folder, stamp, extra):
    tickets, txns, _, _ = load_data(folder, stamp)
    encoder = load_encoder()[0]
    policy = retriever_for(folder, stamp)
    past = tickets.dropna(subset=["resolution_text"])
    past = past[~past.assign(q=past.query_text.map(normalise))[["q", "resolution_text"]].duplicated()]
    past_texts = [mask_pii(f"{r.ticket_id} | {r.category}\nCustomer: {r.query_text}\nResolution: {r.resolution_text}")
                  for r in past.itertuples()]
    case_texts = []
    for r in txns[txns.fraud_label == 1].itertuples():
        parts = [f"₹{r.amount_inr:,.0f}"] + [str(getattr(r, c)) for c in ("transaction_type", "merchant_category", "city") if hasattr(r, c)]
        case_texts.append(f"Confirmed fraud {r.transaction_id}: " + ", ".join(parts) + f". Reason: {getattr(r, 'fraud_reason', 'not recorded')}")
    for name, _ in extra:
        rows = pd.read_csv(Path(folder) / name, nrows=2000).fillna("")
        rows = rows.drop(columns=[c for c in rows.columns if re.search(r"customer|account|name|phone|email|aadhaar|pan|address", c, re.I)])
        case_texts += [mask_pii(f"{name} | " + "; ".join(f"{c}: {v}" for c, v in row.items() if v != "")) for row in rows.to_dict("records")]
    return {"policy": VectorStore([c.content for c in policy.chunks], encoder),
            "tickets": VectorStore(past_texts, encoder) if past_texts else None,
            "cases": VectorStore(case_texts, encoder) if case_texts else None}


INTENT_DOCS = {"Fraud": ["fraud", "refund"], "Loan": ["loan", "refund"], "KYC": ["kyc"], "General": None}


def retrieve_context(kb, retriever, message, intent, k):
    """Policies: FAISS + BM25 rank fusion. Past tickets and cases: FAISS."""
    docs = INTENT_DOCS[intent]
    chunks = retriever.chunks
    mask = np.array([docs is None or c.doc in docs for c in chunks])
    qt = toks(message)
    qt += [stem(x) for t in qt for x in GLOSSARY.get(t, [])]
    fused = np.zeros(len(chunks))
    dense = [i for i, _ in kb["policy"].search(message, len(chunks)) if mask[i]]
    sparse = [i for i in np.argsort(-retriever.bm25(qt)) if mask[i]]
    for ranking in (dense, sparse):
        for rank, i in enumerate(ranking[:50]):
            fused[i] += 1 / (60 + rank + 1)
    top = [chunks[i] for i in np.argsort(-np.where(mask, fused, -1))[:k] if mask[i]]
    lexical = max((h[2] for h in retriever.search(message, k=k, docs=docs)), default=0)
    covered = bool(top) and lexical >= 0.10 and not UNCOVERED.search(message)
    other = {name: [(kb[name].texts[i], s) for i, s in kb[name].search(mask_pii(message), 3) if s > 0.15] if kb[name] else []
             for name in ("tickets", "cases")}
    return {"policy": top, "covered": covered, **other}


# ------------------------------------------------------------------ assistant: response generation
SYSTEM_PROMPT = """You are a retail-banking support assistant drafting a reply to a customer.
- Take every rule, number, timeline and limit from POLICY only. Never invent any.
- PAST TICKETS and CASE HISTORIES show how similar issues went. They are not policy, and their details are not this customer's.
- Be empathetic and match the urgency of the customer's tone.
- Never ask for OTP, PIN, CVV or password.
- Do not claim that a card was blocked or a ticket escalated; an agent does that.
- If POLICY does not answer the question, say so and offer a human agent.
- End with the policy citations you used."""


def llm_answer(message, ctx, a, key):
    key = key.strip().strip("\"'")
    if not key.startswith("sk-ant-api"):
        raise ValueError("this is not an Anthropic API key. Create one in the Claude Console; it starts with sk-ant-api")
    block = lambda items: "\n\n".join(items) or "(none)"
    prompt = (f"POLICY:\n{block([f'[{c.cite}]' + chr(10) + c.text for c in ctx['policy']] if ctx['covered'] else [])}\n\n"
              f"PAST TICKETS:\n{block([t for t, _ in ctx['tickets']])}\n\n"
              f"CASE HISTORIES:\n{block([t for t, _ in ctx['cases']])}\n\n"
              f"INTENT: {a['intent']} | SENTIMENT: {a['sentiment']} | RISK: {a['risk']}\n"
              f"CUSTOMER MESSAGE: {mask_pii(message)}")
    # Called directly so that ANTHROPIC_AUTH_TOKEN / ANTHROPIC_BASE_URL on this computer cannot override the key
    res = requests.post("https://api.anthropic.com/v1/messages", timeout=60,
                        headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
                        json={"model": os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-6"), "max_tokens": 1000,
                              "system": SYSTEM_PROMPT, "messages": [{"role": "user", "content": prompt}]})
    if not res.ok:
        raise RuntimeError(f"{res.status_code}: {res.text[:300]}")
    return "".join(b["text"] for b in res.json()["content"] if b["type"] == "text")


def template_answer(a, ctx):
    if not ctx["covered"]:
        return "I could not find this in our policies. I am connecting you to a human agent who can help."
    opening = {"Neutral": "Thank you for contacting us.", "Urgency": "We understand this is urgent.",
               "Frustration": "We are sorry for the trouble you have faced.", "Anxiety": "We understand why this is worrying."}[a["sentiment"]]
    lines = "\n".join(f"- {' '.join(c.text.split())} *({c.cite})*" for c in ctx["policy"])
    return f"{opening} Here is what our policy says:\n\n{lines}"


# ------------------------------------------------------------------ fraud model (notebook 05, set D)
FEATURES = ["amount_inr", "log_amount", "hour", "hour_sin", "hour_cos", "is_night", "is_weekend",
            "amt_vs_acct_mean", "amt_vs_acct_max", "txn_prior_24h", "hrs_since_last", "acct_prior_n"]
FN_FIXED_DEFAULT, FP_DEFAULT = 2000, 150


def add_features(df):
    """Behavioural features; each row only sees the same account's EARLIER transactions."""
    tx = df.sort_values("timestamp", kind="stable").copy()
    tx["hour"] = tx.timestamp.dt.hour
    tx["is_night"] = tx.hour.between(0, 5).astype(int)
    tx["is_weekend"] = (tx.timestamp.dt.dayofweek >= 5).astype(int)
    tx["log_amount"] = np.log1p(tx.amount_inr)
    tx["hour_sin"], tx["hour_cos"] = np.sin(2 * np.pi * tx.hour / 24), np.cos(2 * np.pi * tx.hour / 24)
    g = tx.groupby("account_id")
    tx["acct_prior_n"] = g.cumcount()
    tx["amt_vs_acct_mean"] = (tx.amount_inr / g.amount_inr.transform(lambda s: s.expanding().mean().shift(1))).fillna(1.0)
    tx["amt_vs_acct_max"] = (tx.amount_inr / g.amount_inr.transform(lambda s: s.expanding().max().shift(1))).fillna(1.0)
    tx["hrs_since_last"] = g.timestamp.diff().dt.total_seconds().div(3600).fillna(24 * 30)
    prior = pd.Series(0, index=tx.index)
    for _, gr in g:
        t = gr.timestamp.values
        prior.loc[gr.index] = [int((t[:i] > t[i] - np.timedelta64(24, "h")).sum()) for i in range(len(t))]
    tx["txn_prior_24h"] = prior
    return tx


def candidate_models(spw):
    m = {"LogReg": LogisticRegression(max_iter=2000, class_weight="balanced"),
         "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
         "HistGB": HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, class_weight="balanced", random_state=SEED)}
    if XGBClassifier:
        m["XGBoost"] = XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.06, subsample=0.8, colsample_bytree=0.8,
                                     scale_pos_weight=spw, eval_metric="aucpr", random_state=SEED, n_jobs=2)
    return m


@st.cache_resource(show_spinner="Training fraud models...")
def fraud_model(folder, stamp):
    tx = add_features(load_data(folder, stamp)[1]).reset_index(drop=True)
    cut = int(len(tx) * 0.8)
    tr, te = tx.iloc[:cut], tx.iloc[cut:]
    rows, fitted = [], {}
    for name, clf in candidate_models((tr.fraud_label == 0).sum() / (tr.fraud_label == 1).sum()).items():
        pipe = Pipeline([("prep", ColumnTransformer([("num", StandardScaler(), FEATURES)])), ("clf", clf)])
        fitted[name] = pipe.fit(tr[FEATURES], tr.fraud_label)
        p = pipe.predict_proba(te[FEATURES])[:, 1]
        rows.append({"model": name, "PR-AUC": average_precision_score(te.fraud_label, p),
                     "recall @0.5": recall_score(te.fraud_label, p >= .5),
                     "precision @0.5": precision_score(te.fraud_label, p >= .5, zero_division=0)})
    table = pd.DataFrame(rows).set_index("model")
    best = table["PR-AUC"].idxmax()
    pipe = fitted[best]
    # out-of-fold scores on the training period only, so the hold-out stays untouched for evaluation
    oof = cross_val_predict(clone(pipe), tr[FEATURES], tr.fraud_label, method="predict_proba",
                            cv=StratifiedKFold(5, shuffle=True, random_state=SEED))[:, 1]
    imp = permutation_importance(pipe, te[FEATURES], te.fraud_label, scoring="average_precision", n_repeats=10, random_state=SEED)
    return {"pipe": pipe, "best": best, "table": table, "train": tr, "oof": oof,
            "test": te.assign(score=pipe.predict_proba(te[FEATURES])[:, 1]),
            "importance": pd.Series(imp.importances_mean, index=FEATURES).sort_values()}


def best_threshold(train, oof, fp_cost, fn_fixed):
    ths = np.linspace(0.05, 0.95, 91)
    fraud = train.fraud_label.values == 1
    loss = train.amount_inr.values + fn_fixed
    costs = np.array([loss[(oof < t) & fraud].sum() + fp_cost * ((oof >= t) & ~fraud).sum() for t in ths])
    return float(ths[costs.argmin()]), pd.DataFrame({"threshold": ths, "expected loss (₹)": costs})


def decide(score, amount, review, high=0.8):
    high = max(high, review)
    if score >= high or amount > 50000:
        return "HIGH", "Auto-block card/instrument, reset credentials, notify fraud risk team within 1h, start chargeback within 24h (Fraud §6)"
    if score >= review:
        return "MEDIUM", "Hold transaction, step-up authentication and senior-agent review (Fraud §5)"
    return "LOW", "Allow; keep monitoring"


# ------------------------------------------------------------------ pages
def bar(series, title, horizontal=True):
    d = series.rename("value").rename_axis("name").reset_index()
    fig = px.bar(d, x="value" if horizontal else "name", y="name" if horizontal else "value",
                 orientation="h" if horizontal else "v", title=title)
    fig.update_layout(xaxis_title=None, yaxis_title=None, height=320, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig)


def page_overview(folder, stamp):
    tickets, txns, _, _ = load_data(folder, stamp)
    st.header("Overview")
    st.subheader("Support tickets")
    cats = st.multiselect("Category", sorted(tickets.category.unique()), placeholder="All categories")
    t = tickets[tickets.category.isin(cats)] if cats else tickets
    a, b, c, d = st.columns(4)
    a.metric("Tickets", f"{len(t):,}")
    b.metric("High risk", f"{(t.risk_level == 'High').mean():.0%}")
    c.metric("Escalated", f"{(t.escalated == 'Yes').mean():.0%}")
    d.metric("Mean CSAT", f"{t.customer_satisfaction.mean():.2f}")
    a, b = st.columns(2)
    with a:
        bar(t.category.value_counts(), "Tickets per category")
        bar(t.channel.value_counts(), "Contact channel")
    with b:
        bar(t.risk_level.value_counts(), "Risk level")
        bar(t.groupby("category").resolution_time_minutes.median(), "Median resolution time (min)")
    st.subheader("Transactions")
    a, b, c = st.columns(3)
    a.metric("Transactions", f"{len(txns):,}")
    b.metric("Fraud rate", f"{txns.fraud_label.mean():.1%}")
    c.metric("Fraud value", f"₹{txns.loc[txns.fraud_label == 1, 'amount_inr'].sum():,.0f}")
    monthly = txns.assign(month=txns.timestamp.dt.to_period("M").astype(str)).groupby("month").fraud_label.sum()
    a, b = st.columns(2)
    with a:
        bar(monthly, "Fraud cases per month", horizontal=False)
    with b:
        bar(txns[txns.fraud_label == 1].fraud_reason.value_counts(), "Recorded fraud reasons")


def page_assistant(folder, stamp):
    st.header("Support assistant")
    models, retriever = intent_models(folder, stamp), retriever_for(folder, stamp)
    with st.sidebar:
        st.subheader("Assistant settings")
        key = st.text_input("Anthropic API key", os.environ.get("ANTHROPIC_API_KEY", ""), type="password",
                            help="Needed for LLM replies. The masked message and retrieved text are sent to the API.")
        k = st.slider("Policy clauses to retrieve", 1, 6, 4)
        others = sorted(p.name for p in Path(folder).glob("*.csv") if p.name not in REQUIRED)
        extra = st.multiselect("Extra case-history files", others) if others else []
    kb = knowledge_base(folder, stamp, tuple((n, (Path(folder) / n).stat().st_mtime_ns) for n in extra))
    if load_encoder()[1]:
        st.warning(f"Embedding model not loaded ({load_encoder()[1]}). Using a weaker word-based fallback.")

    with st.form("ask"):
        q = st.text_area("Customer query", "Someone used my OTP to transfer ₹75,000 from my account. Please help urgently!")
        go = st.form_submit_button("Analyse", type="primary")
    if go and q.strip():
        a = analyse(models, q)
        ctx = retrieve_context(kb, retriever, q, a["intent"], k)
        answer, source = None, "Policy template (no LLM)"
        if key:
            try:
                with st.spinner("Writing the response..."):
                    answer, source = llm_answer(q, ctx, a, key), "Drafted by Claude"
            except Exception as e:
                st.error(f"LLM call failed, showing the policy template instead: {e}")
        st.session_state.case = {"q": q, "a": a, "ctx": ctx, "answer": answer or template_answer(a, ctx), "source": source,
                                 "id": hashlib.sha256(f"{q}{pd.Timestamp.now()}".encode()).hexdigest()[:8].upper()}
    case = st.session_state.get("case")
    if not case:
        return
    a, ctx = case["a"], case["ctx"]
    st.caption(f"Ticket {case['id']}: {case['q']}")

    banner = {"High": (st.error, "🔴 HIGH RISK: fraud"), "Medium": (st.warning, "🟠 MEDIUM RISK: sensitive"),
              "Low": (st.success, "🟢 LOW RISK: general")}[a["risk"]]
    banner[0](f"**{banner[1]}** · Priority {a['priority']}")
    x, y, z = st.columns(3)
    x.metric("Intent", a["intent"])
    y.metric("Sentiment", a["sentiment"])
    z.metric("Model confidence", f"{a['confidence']:.0%}")
    notes = []
    if a["words"]:
        notes.append("Tone words: " + ", ".join(a["words"]))
    if a["fraud_signal"]:
        notes.append("Fraud wording found, so intent is set to Fraud")
    if a["unsure"]:
        notes.append("Low confidence: confirm with a human")
    if notes:
        st.caption(" · ".join(notes))

    st.subheader("Response")
    st.caption(case["source"] + ". Review before sending to the customer.")
    st.markdown(case["answer"])

    st.subheader("Suggested actions")
    st.caption("Buttons record the decision in the log below. They are not connected to bank systems.")
    log = st.session_state.setdefault("log", [])
    actions = suggest_actions(a, case["q"])
    if not actions:
        st.write("No action needed.")
    for name, why in actions:
        left, right = st.columns([1, 3])
        done = any(e["ticket"] == case["id"] and e["action"] == name for e in log)
        if left.button(("✓ " if done else "") + name, key=f"{case['id']}-{name}", disabled=done, width="stretch"):
            log.append({"ticket": case["id"], "action": name, "intent": a["intent"], "risk": a["risk"],
                        "time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")})
            st.rerun()
        right.write(why)
    if log:
        frame = pd.DataFrame(log)
        st.dataframe(frame, hide_index=True)
        st.download_button("Download action log", frame.to_csv(index=False), "action_log.csv", "text/csv")

    st.subheader("Retrieved evidence")
    p, t, c = st.tabs(["Policies", "Past tickets", "Case histories"])
    with p:
        if not ctx["covered"]:
            st.info("Weak policy match. These clauses were not used in the response.")
        for ch in ctx["policy"]:
            with st.expander(ch.cite + " · " + ch.title):
                st.text(ch.text)
    for tab, items in ((t, ctx["tickets"]), (c, ctx["cases"])):
        with tab:
            if not items:
                st.write("Nothing similar found.")
            for text, score in items:
                with st.expander(f"{text.splitlines()[0][:100]} (similarity {score:.2f})"):
                    st.text(text)


def page_fraud(folder, stamp):
    st.header("Fraud detection")
    txns = load_data(folder, stamp)[1]
    m = fraud_model(folder, stamp)
    st.caption("Uses only amount, time and each account's own history. City, channel, merchant and flag columns are "
               "left out because notebook 05 found they give away the fraud label.")
    with st.sidebar:
        st.subheader("Business costs")
        fp = st.number_input("False alarm (₹)", 0, 100000, FP_DEFAULT, 50)
        fn = st.number_input("Missed fraud handling, plus amount (₹)", 0, 100000, FN_FIXED_DEFAULT, 500)
    th, curve = best_threshold(m["train"], m["oof"], fp, fn)
    te = m["test"]
    flag = te.score >= th
    a, b, c, d = st.columns(4)
    a.metric("Model", m["best"])
    b.metric("Review threshold", f"{th:.2f}")
    c.metric("Hold-out recall", f"{recall_score(te.fraud_label, flag, zero_division=0):.0%}")
    d.metric("Hold-out precision", f"{precision_score(te.fraud_label, flag, zero_division=0):.0%}")
    one, batch, perf = st.tabs(["Score a transaction", "Score a CSV", "Model performance"])

    with one:
        with st.form("txn"):
            a, b = st.columns(2)
            acct = a.selectbox("Account", sorted(txns.account_id.astype(str).unique()))
            amount = b.number_input("Amount (₹)", 1.0, 10_000_000.0, 25000.0, 500.0)
            last = txns.timestamp.max()
            date = a.date_input("Date", last.date())
            time = b.time_input("Time", pd.Timestamp("02:00").time())
            go = st.form_submit_button("Score", type="primary")
        if go:
            when = pd.Timestamp.combine(date, time)
            hist = txns[(txns.account_id.astype(str) == acct) & (txns.timestamp < when)]
            new = pd.DataFrame([{"account_id": acct, "timestamp": when, "amount_inr": amount}])
            old = hist[["account_id", "timestamp", "amount_inr"]].astype({"account_id": str})
            row = add_features(pd.concat([old, new], ignore_index=True) if len(old) else new).iloc[[-1]]
            score = float(m["pipe"].predict_proba(row[FEATURES])[0, 1])
            tier, action = decide(score, amount, th)
            a, b, c = st.columns(3)
            a.metric("Fraud score", f"{score:.2f}")
            b.metric("Tier", tier)
            c.metric("Earlier transactions on account", len(hist))
            {"HIGH": st.error, "MEDIUM": st.warning, "LOW": st.success}[tier](action)

    with batch:
        st.write("Columns needed: `transaction_id`, `account_id`, `timestamp`, `amount_inr`.")
        up = st.file_uploader("New transactions", type="csv", key="batch")
        if up:
            try:
                new = pd.read_csv(up, parse_dates=["timestamp"], dtype={"account_id": str, "transaction_id": str})
                cols = ["transaction_id", "account_id", "timestamp", "amount_inr"]
                new = new[cols].dropna()
                if new.empty or not pd.api.types.is_datetime64_any_dtype(new.timestamp):
                    raise ValueError("no valid rows, or timestamps could not be read")
                old = txns[cols].astype({"account_id": str, "transaction_id": str})
                old = old[~old.transaction_id.isin(new.transaction_id)]
                both = add_features(pd.concat([old.assign(_new=False), new.assign(_new=True)], ignore_index=True))
                out = both[both._new.astype(bool)].copy()
                out["score"] = m["pipe"].predict_proba(out[FEATURES])[:, 1]
                out["tier"] = [decide(s, a, th)[0] for s, a in zip(out.score, out.amount_inr)]
                out = out[cols + ["score", "tier"]].sort_values("score", ascending=False)
                st.dataframe(out, hide_index=True)
                st.download_button("Download scores", out.to_csv(index=False), "fraud_scores.csv", "text/csv")
            except (ValueError, KeyError, TypeError) as e:
                st.error(f"Could not score this file: {e}")

    with perf:
        st.write(f"Time-based hold-out: the latest 20% of transactions ({len(te)} rows).")
        st.dataframe(m["table"].style.format("{:.3f}"))
        a, b = st.columns(2)
        prec, rec, _ = precision_recall_curve(te.fraud_label, te.score)
        a.plotly_chart(px.line(x=rec, y=prec, labels={"x": "recall", "y": "precision"}, title="Precision / recall"))
        b.plotly_chart(px.line(curve, x="threshold", y="expected loss (₹)", title="Cost vs threshold (training folds)"))
        bar(m["importance"], "Permutation importance (drop in PR-AUC)")
        tiers = [decide(s, a, th)[0] for s, a in zip(te.score, te.amount_inr)]
        st.write("Tier against actual label")
        st.dataframe(pd.crosstab(pd.Series(tiers, name="tier"), te.fraud_label.map({0: "legit", 1: "fraud"}).values,
                                 colnames=["actual"]))


@st.cache_data(show_spinner="Running evaluation...")
def evaluate(folder, stamp):
    tickets, _, qa, _ = load_data(folder, stamp)
    models, retriever = intent_models(folder, stamp), retriever_for(folder, stamp)
    text = tickets.query_text.map(normalise)
    pred = cross_val_predict(clone(models[0]), text, tickets.category, groups=text.factorize()[0],
                             cv=StratifiedGroupKFold(5, shuffle=True, random_state=SEED))
    rows = []
    for _, r in qa.iterrows():
        out = predict_intent(models, r.question)
        doc = next((k for k in ["fraud", "kyc", "loan"] if k in r.policy_ref.lower()), None)
        secs = {s.split(".")[0] for s in re.findall(r"§\s*(\d+(?:\.\d+)?)", r.policy_ref)}
        hit = any(c.doc == doc and c.section in secs for c, _, _ in retriever.search(r.question, k=3)) if secs else None
        truth = "Fraud/Unauthorized" if r.category == "Fraud" else r.category
        rows.append({"id": r.id, "question": r.question, "category": truth, "predicted": out["category"],
                     "confidence": round(out["confidence"], 2), "risk": r.risk_level, "predicted risk": out["risk"],
                     "retrieval hit@3": hit})
    return accuracy_score(tickets.category, pred), f1_score(tickets.category, pred, average="macro"), pd.DataFrame(rows)


def page_evaluation(folder, stamp):
    st.header("Model evaluation")
    acc, f1, ev = evaluate(folder, stamp)
    hits = ev["retrieval hit@3"].dropna().astype(bool)
    a, b, c, d, e = st.columns(5)
    a.metric("Intent CV accuracy", f"{acc:.0%}")
    b.metric("Intent CV macro-F1", f"{f1:.2f}")
    c.metric("Q&A intent accuracy", f"{(ev.category == ev.predicted).mean():.0%}")
    d.metric("Q&A risk agreement", f"{(ev.risk == ev['predicted risk']).mean():.0%}")
    e.metric("Retrieval hit@3", f"{hits.mean():.0%}" if len(hits) else "n/a")
    st.caption("Retrieval searches all policies and uses a glossary written after seeing misses on these questions, "
               "so hit@3 is optimistic. Several reference answers are not supported by the policy text (notebook 01).")
    st.dataframe(ev, hide_index=True)


# ------------------------------------------------------------------ app
def main():
    st.set_page_config(page_title="Banking Support & Fraud Intelligence", page_icon="🏦", layout="wide")
    with st.sidebar:
        st.title("🏦 Bank Intelligence")
        page = st.radio("Page", ["Support assistant", "Overview", "Fraud detection", "Model evaluation"])
        with st.expander("Data source", expanded=not find_data_dir()):
            folder = st.text_input("Data folder", find_data_dir()).strip().strip('"')
            ups = st.file_uploader("...or upload the 7 files", accept_multiple_files=True, type=["csv", "json", "txt"])
    if ups:
        files = {u.name: u.getvalue() for u in ups if u.name in REQUIRED}
        if len(files) == len(REQUIRED):
            digest = hashlib.sha256(b"".join(files[n] for n in REQUIRED)).hexdigest()[:16]
            tmp = Path(tempfile.gettempdir()) / f"bankdash_{digest}"
            tmp.mkdir(exist_ok=True)
            for name, data in files.items():
                (tmp / name).write_bytes(data)
            folder = str(tmp)
    missing = [n for n in REQUIRED if not folder or not (Path(folder) / n).exists()]
    if missing:
        st.info("Point the sidebar at your data folder, or upload the files. Still missing: " + ", ".join(missing))
        return
    stamp = tuple((Path(folder) / n).stat().st_mtime_ns for n in REQUIRED)
    {"Overview": page_overview, "Support assistant": page_assistant,
     "Fraud detection": page_fraud, "Model evaluation": page_evaluation}[page](folder, stamp)


main()
