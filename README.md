# AI-Powered Sales Performance Analyst

A FastAPI service where managers ask questions about sales data and company documents, and get a performance report
drafted by a multi-agent workflow that **waits for human approval** before release.

- **Data questions** ("Top 5 products by profit in the North region") are answered by an agent that writes read-only SQL and shows the SQL it used.
- **Mixed questions** ("What was the North return rate in 2025, and is it within our target?") are split in two, answered by the data agent and the RAG chain in parallel, and combined into one answer with SQL and citations.
- **Policy and KPI questions** ("Who approves a discount above 15 percent?") are answered from PDF documents with citations, or with a clear "not found".
- **Reports** ("performance report for 2025") are built by a LangGraph workflow: Data Analyst and Document Researcher run in parallel, the Report Writer drafts, and a human approves or sends it back for revision.
- Everything runs on free tools: SQLite, Chroma, a local embedding model, and an open-source LLM (Gemma via Ollama on Colab). Switching to a cloud or company model is a `.env` change.

## Architecture

```mermaid
flowchart TD
    C[Client / Swagger] -->|X-API-Key| A[FastAPI + Pydantic validation]
    A --> S[LangGraph supervisor + checkpointer]
    S --> R{Intent router}
    R -->|data| DA[Data agent: LangChain tools]
    R -->|policy| RAG[RAG chain: LCEL]
    R -->|both| SP[Split into two questions] --> DA
    SP --> RAG
    R -->|report| P[Analyst and Researcher in parallel]
    R -->|other| X[Safe refusal]
    DA --> G[SQL guard: 5 layers + audit log]
    G --> DB[(sales.db read-only)]
    RAG --> V[(Chroma index of PDFs)]
    P --> G
    P --> V
    P --> W[Report writer] --> H{Human approval}
    H -->|revise| W
    H -->|approve| OUT[Released report]
    S --> CP[(checkpoints.db)]
    DA --> LLM[[LLM: Ollama on Colab, or any OpenAI-compatible API]]
    RAG --> LLM
    W --> LLM
    R --> LLM
```

## Project structure

```
sales-performance-analyst/
├─ src/        api, supervisor, report_graph, reports, router, agent, tools, rag, rag_chain, llm, chat_model,
│              prompts, repository, db, config, logger, evaluation   (+ empty __init__.py)
├─ scripts/    compare_models.py, evaluate.py            (+ empty __init__.py)
├─ data/       generate_data.py, generate_docs.py, golden_dataset.json
├─ tests/      conftest.py and test_*.py
├─ colab/      llm_server_cell.txt   (the LLM server you paste into Colab)
├─ docs/       solution_document.md
└─ README.md, requirements.txt, .env.example, .gitignore
```

## Setup (Windows PowerShell, Python 3.11+)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env          # then edit .env
python data\generate_data.py    # sales.db: 55,000 orders, fixed random seed
python data\generate_docs.py    # four dummy policy PDFs in data\docs
python -c "from src.rag import PolicyIndex; print(PolicyIndex().ingest())"   # build the document index
```

**LLM server:** open a Colab GPU notebook, add `NGROK_TOKEN` and `PROXY_SECRET` in Colab Secrets, paste `colab/llm_server_cell.txt` into a cell and run it.
Put the printed URL in `.env` as `LLM_BASE_URL` and the secret as `LLM_PROXY_KEY`.

## Run

```
uvicorn src.api:app --reload
```
Open http://127.0.0.1:8000/docs, click **Authorize** and enter your `API_KEY`.

| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness check, no key needed |
| `GET /sales/summary?year=` | orders, revenue and profit per region |
| `POST /ask` | `{"question": "..."}`: routed to data, policy, both (data and policy together), report or a refusal. Returns answer, SQL used, citations, `thread_id`, `status` |
| `POST /report` | `{"year": 2025}`: starts a report, returns a draft with `status: pending_approval` |
| `GET /report/{thread_id}` | current draft or released report (state is saved, so it survives a restart) |
| `POST /report/{thread_id}/decision` | `{"approved": true}` releases it, or `{"approved": false, "feedback": "..."}` sends it back (max 3 revisions) |

## Tests and evaluation

```
python -m pytest -v | Tee-Object test_results.txt     # all tests, no model needed (fakes are used)
python -m scripts.compare_models                       # 10 questions, local vs cloud model -> comparison.md
python -m scripts.evaluate                             # 34-question golden dataset -> evaluation_results.md
```

## Security design

- API key on every endpoint except `/health`; compared in constant time; locked if no key is configured.
- SQL written by the model passes five layers: text checks, read-only connection, forced row limit (100), SQLite authorizer that only allows reads, 10-second time limit. Every tool call is written to `logs/tool_calls.jsonl`.
- Prompts keep rules in the system message and treat user text and documents as untrusted data.
- The router fails closed: anything unclear is refused. Report numbers are calculated in code, never by the model.
- Errors returned to clients never include internal details. Secrets live only in `.env` and Colab Secrets.

## Moving to a provided API or company embedding model

Edit `.env` only: `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, and leave `LLM_PROXY_KEY` empty. For embeddings set
`EMBED_PROVIDER=api`, `EMBED_BASE_URL`, `EMBED_API_KEY`, `EMBED_MODEL`, then **run the ingest command again** and re-check `RAG_MIN_SCORE`.
Afterwards run the tests, `compare_models` and `evaluate` again.