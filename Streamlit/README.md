# Banking Support & Fraud Intelligence Dashboard

A Streamlit app that reads a customer query, works out intent, sentiment and risk, retrieves related policies and past cases, drafts a reply and suggests actions. It also scores transactions for fraud.

## Files

| File | Purpose |
|---|---|
| `app.py` | The whole dashboard |
| `requirements.txt` | Python packages to install |
| `README.md` | This guide |

## Setup

You need Python 3.10 or later. In the folder containing `app.py`:

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the embedding model, so it needs internet access.

## Data

The data files are not included. These seven are required:

- `01_support_tickets.csv`
- `02_transactions.csv`
- `04_qa_pairs.json`
- `fraud_handling_policy.txt`
- `kyc_policy.txt`
- `loan_processing_policy.txt`
- `refund_dispute_policy.txt`

Give the app the data in any of these ways:

1. Type the folder path under **Data source** in the sidebar.
2. Upload the seven files there.
3. Set the `BANK_DATA_DIR` environment variable to the folder.
4. Put the files in a `data` folder next to `app.py`.

Other CSV files in the data folder can be added as case histories from **Extra case-history files** in the sidebar.

## Claude replies (optional)

Paste an Anthropic API key (it starts with `sk-ant-api`) into the sidebar, or set `ANTHROPIC_API_KEY` before starting the app. API usage is billed separately from a Claude.ai subscription. Without a key, the app shows a fixed template built from the policy clauses.

To use a different model, set `CLAUDE_MODEL`. To use a different embedding model, set `EMBED_MODEL`.

## Pages

| Page | What it shows |
|---|---|
| **Support assistant** | Query input, risk indicator, drafted response, suggested actions, retrieved evidence |
| **Overview** | Ticket and transaction figures and charts |
| **Fraud detection** | Score one transaction or a CSV, and view model performance |
| **Model evaluation** | Intent accuracy, risk agreement and retrieval hit rate |

## How the support assistant works

1. **NLP:** a Random Forest classifier predicts the intent, shown as Fraud, Loan, KYC or General. Fraud wording in the message forces Fraud. Word lists detect urgency, frustration and anxiety.
2. **Retrieval:** policies, resolved tickets and confirmed fraud cases are embedded (`all-MiniLM-L6-v2`) and stored in FAISS. Policy search also uses BM25 keyword ranking.
3. **Response:** Claude drafts a reply. It is told to take rules and numbers from policy only.
4. **Risk:** Fraud is High, Loan and KYC are Medium, General is Low.
5. **Actions:** the app suggests Block card, Escalate ticket or Request documents.

## Fraud scoring

The model uses only the amount, time and the account's earlier transactions. City, channel, merchant and flag columns are excluded because they give away the fraud label in this dataset. The app trains several models and keeps the one with the best PR-AUC on the latest 20% of transactions. The review threshold depends on the costs you set in the sidebar.

A CSV for batch scoring needs `transaction_id`, `account_id`, `timestamp` and `amount_inr`.

## Limitations

- This is a demonstration, not a production system.
- Action buttons only record a log. They do not block cards or open tickets, and the log is lost when the session ends unless you download it.
- Replies are drafts. A person should review them before they reach a customer.
- Card numbers, emails, PAN and similar details are masked before text goes to the API, but masking is pattern-based and does not catch names or addresses.
- The dataset is small and synthetic-looking, so scores will not carry over to real bank data. The same model chooses and reports the fraud hold-out result, which makes it slightly optimistic.
- Some reference answers in the Q&A file are not supported by the policy text.
- If the embedding model cannot load, a yellow warning appears and a weaker word-based fallback is used.

## Troubleshooting

| Problem | Fix |
|---|---|
| "Still missing: ..." | Check the data folder path and file names |
| `401` authentication error | Create a new API key, restart the app and paste it in the sidebar |
| Embedding model warning | Check internet access to huggingface.co, then restart |
| `streamlit` is not recognised | Activate the virtual environment, or run `python -m streamlit run app.py` |
