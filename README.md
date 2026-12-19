# MacroOps AI

GenAI-powered Fulfillment & Last-Mile Operations Intelligence Platform for quick-commerce dark stores (Blinkit / Zepto / Amazon style).

**Phase 03 | MacroEdtech GenAI Research Internship**
Author: Tamanna | Mentor: Sagar Sakalley

All data and SOP documents in this repository are **synthetic** and made for prototype, analytics and AI evaluation. They are not real company data.

## What it does

| Module | Status |
|---|---|
| Synthetic data generator (cause and effect logic), profiling, master table | Done |
| EDA and KPI framework | Done |
| Streamlit Operations Dashboard (6 pages, dark theme) | Done |
| SLA risk model: 3 stages, XGBoost + SHAP | Done |
| RAG over 11 SOP documents (LangChain + ChromaDB + HuggingFace + Ollama) | Done |
| AI Operations Copilot: 6 tools, memory, rule router + LLM fallback | Done |
| REST API (FastAPI, 8 endpoints) | Done |
| Live scoring, weather and promotion features, Docker | Next |

## Screenshots

![Overview](docs/screenshots/01_overview.png)

| At-risk orders (SHAP explanation) | AI Copilot |
|---|---|
| ![Risk](docs/screenshots/05_at_risk.png) | ![Copilot](docs/screenshots/06_copilot.png) |

![API](docs/screenshots/07_api_docs.png)

## Results

| Area | Result |
|---|---|
| Data | 100,000 orders, 100 stores, 30 days. Breach rate 27.13 percent, on-time 72.87 percent against an assumed 90 percent target |
| Peak vs off-peak breach | 39.4 percent vs 11.5 percent |
| SLA risk model (test week) | AUC 0.808 (order placed), 0.852 (picking done), 0.920 (rider assigned). At the last stage: precision 0.69, recall 0.74 |
| Logistic regression baseline | AUC 0.822, 0.867, 0.928 (slightly higher than XGBoost, so the synthetic data is mostly additive) |
| RAG (25 questions) | Right SOP in top 4: 100 percent. MRR 0.91. Off-topic refused: 100 percent. Answer contains expected fact: 84 percent |
| Copilot, hybrid (18 questions) | Right tool 100 percent, expected fact 100 percent, average 5.2 s |
| Copilot, raw model only | Right tool 83 percent, expected fact 78 percent, average 43.4 s |
| Router on 75 unseen phrasings | 73 percent first look. Misses fall back to the model. Wrong-tool routes: 2 found, both fixed, 0 now |

## Quick start (Windows PowerShell)

Needs Python 3.10+, and [Ollama](https://ollama.com) with the model pulled once: `ollama pull qwen2.5:3b`.

```powershell
git clone https://github.com/tamanna26072/macroops-ai.git
cd macroops-ai
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m src.generate_data     # 5 CSVs into data/raw (fixed seed 42)
python -m src.build_master      # joins tables into data/processed/master.parquet
python -m src.kpi               # prints the KPI report
python -m src.train_model       # 3 risk models, SHAP charts, risk scores
python -m src.rag --build       # builds the SOP vector index (first run downloads MiniLM)

streamlit run app/dashboard.py  # dashboard at localhost:8501
uvicorn api.main:app --reload   # API docs at 127.0.0.1:8000/docs
python -m src.copilot           # Copilot in the terminal
```

`data/`, `outputs/` and `chroma_db/` are git-ignored. Everything is recreated by the commands above.

## Evaluation commands

```powershell
python -m src.rag_eval                       # RAG: hit at 4, MRR, refusal
python -X utf8 -m src.rag_eval --llm         # plus answer fact match
python -X utf8 -m src.copilot_eval           # Copilot, hybrid
python -X utf8 -m src.copilot_eval --llm-only   # Copilot, raw model
python -m src.router_eval                    # router on 75 unseen phrasings
```

## How the Copilot works

1. **Memory.** The store id and role are extracted by rules and saved. "My store" is rewritten to the real id before anything else.
2. **Router.** Clear questions (KPI, store, worst stores, risky orders, one order, SOP) go straight to a tool. Python writes the answer from the tool result, so it is fast and the numbers are exact.
3. **SOP answers.** The tool finds excerpts. Time threshold rules (for example "over 5 minutes", "over 10 minutes") are filtered and listed by code, because a 3B model skips lines. Other SOP text is written by the LLM with sources.
4. **LLM agent.** Open questions use qwen2.5:3b tool calling with guard rails. Off-topic questions are refused by code.

## Project structure

```
macroops-ai/
├── app/dashboard.py          Streamlit dashboard (6 pages)
├── api/main.py               FastAPI service
├── src/
│   ├── config.py, data_loader.py, generate_data.py, profile_data.py, diagnose.py
│   ├── build_master.py       master table + validation checks
│   ├── eda.py, kpi.py        EDA charts, KPI framework
│   ├── features.py, train_model.py, predict.py     SLA risk model + SHAP
│   ├── rag.py, rag_eval.py                         RAG + evaluation
│   ├── tools.py, router.py, copilot.py             Copilot
│   └── copilot_eval.py, router_eval.py             Copilot evaluation
├── knowledge_base/           11 SOP documents
├── models/                   trained XGBoost models and thresholds
├── docs/                     screenshots, data dictionary, KPI definitions, decisions, progress
└── .streamlit/config.toml    dark theme
```

## Documentation

- [Data dictionary](docs/data_dictionary.md)
- [KPI definitions](docs/kpi_definitions.md)
- [Why dataset v2 was generated](docs/data_v2_decision.md)

## Known limitations

- The data is synthetic and its causes were written by the author. Results show the pipeline works, not how a real dark store behaves.
- A logistic regression scores slightly higher than XGBoost on this data. The model also learned a false Saturday effect, because the rain day and promotion day both fell on Saturdays and no weather or promotion feature exists yet.
- The risk page is a backtest on history. Live scoring of new orders is not built.
- The Copilot runs a 3B model on a laptop CPU. SOP free-text answers take 10 to 30 seconds.

## Tech stack

Python, Pandas, Plotly, Streamlit, XGBoost, SHAP, LangChain, ChromaDB, HuggingFace sentence-transformers, Ollama (qwen2.5:3b), FastAPI, GitHub.