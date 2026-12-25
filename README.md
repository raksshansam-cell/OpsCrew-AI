# OpsCrew AI — Multi-Agent Operations Orchestration

**OpsCrew AI** is a full-stack, portfolio-ready multi-agent operations platform built on top of the [LangGraph 101](https://github.com/langchain-ai/langgraph-101) starter repository. It combines a LangGraph Supervisor orchestrating five specialized tool-calling agents, dual LLM provider support (**Groq** and **Google Gemini**) with automatic fallback, SQLite persistence, a FastAPI backend, and a responsive web dashboard.

---

## Architecture

```mermaid
flowchart TD
    UI["OpsCrew AI Web Dashboard (HTML/CSS/JS)"] -->|REST API| API["FastAPI Backend (opscrew/api.py)"]
    API -->|Persists state & events| DB[("SQLite (opscrew.db)")]
    API -->|Executes| SUP["Supervisor Agent (LangGraph StateGraph)"]

    SUP -->|Conditional Routing| RES["Research Agent"]
    SUP -->|Conditional Routing| EML["Email Triage Agent (Read-Only)"]
    SUP -->|Conditional Routing| PLN["Task Planning Agent"]
    SUP -->|Conditional Routing| REP["Report Generation Agent"]
    SUP -->|Conditional Routing| QAR["Quality Review Agent"]

    RES --> SUP
    EML --> SUP
    PLN --> SUP
    REP --> SUP
    QAR --> SUP

    SUP -->|Primary / Fallback| LLM["LLM Router (Groq <-> Gemini)"]
```

### Newly Developed Application Code vs. Starter Materials

| Directory / File | Origin | Purpose |
| --- | --- | --- |
| `opscrew/` | **New (OpsCrew AI)** | Core multi-agent graph, specialized agents, tools, LLM fallback, SQLite store, FastAPI API, and dashboard UI |
| `tests/` | **New (OpsCrew AI)** | Automated `pytest` suite covering routing, model fallback, persistence, API endpoints, and error handling |
| `notebooks/` | **Starter (Preserved)** | Original LangGraph 101 & 201 tutorial notebooks preserved as learning resources |
| `agents/`, `utils/` | **Starter (Preserved)** | Original standalone LangGraph Studio examples and utilities |
| `LICENSE` | **Starter (Preserved)** | Original MIT License (`Copyright (c) 2024 LangChain`) |

---

## Features

- **LangGraph Supervisor Orchestration**: Dynamic conditional routing across 5 specialized agents (`research_agent`, `email_triage_agent`, `task_planning_agent`, `report_generation_agent`, `quality_review_agent`) with shared `OpsCrewState`, `MemorySaver` thread memory, and iteration caps.
- **Tool Calling & Structured Outputs**: Every specialized agent invokes domain tools (e.g., runbook search, system metrics snapshot, read-only inbox inspection, effort estimation, Markdown formatting, quality rubric scoring) and emits Pydantic-validated structured outputs.
- **Groq + Gemini Integration & Provider Fallback**: Configurable provider/model selection with automatic fallback between Groq (`ChatGroq`) and Gemini (`ChatGoogleGenerativeAI`) plus live model availability verification.
- **Read-Only Email Triage**: Pre-seeded SQLite `sample_emails` inbox with strictly read-only inspection tools (`list_sample_emails`, `search_sample_emails`, `get_sample_email`).
- **FastAPI Backend & SQLite Persistence**: Asynchronous task execution, live activity event stream, conversation history, and health endpoints.
- **Responsive Operations Dashboard**: Task submission with presets, model selector, live 6-node agent topology, execution progress bar, structured output inspector, and conversation history sidebar.

---

## Setup (Git Bash)

1. **Activate the virtual environment and sync dependencies:**
   ```bash
   source .venv/Scripts/activate
   uv sync
   ```

2. **Configure `.env` with valid API credentials:**
   ```env
   GROQ_API_KEY="your-real-groq-api-key"
   GROQ_MODEL="openai/gpt-oss-20b"
   GOOGLE_API_KEY="your-real-google-api-key"
   GOOGLE_MODEL="gemini-2.5-flash"
   LANGSMITH_TRACING="false"
   ```
   > **Note:** Never commit `.env` or expose real API keys.

---

## Usage & Startup Commands (Git Bash)

### Start the OpsCrew AI Server & Dashboard
```bash
source .venv/Scripts/activate
uvicorn opscrew.api:app --host 127.0.0.1 --port 8000 --reload
```
Open `http://127.0.0.1:8000` in your browser.

### Run the Automated Test Suite
```bash
source .venv/Scripts/activate
python -m pytest -v
```

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Serves the OpsCrew AI responsive web dashboard |
| `GET` | `/api/health` | Returns backend, SQLite, and provider configuration status |
| `GET` | `/api/models` | Lists Groq/Gemini model catalogs; pass `?verify=true` to probe live model availability |
| `GET` | `/api/emails` | Lists the read-only sample inbox emails |
| `POST` | `/api/tasks` | Submits a task (`query`, `thread_id`, `provider`, `model`, `allow_fallback`, `sync`) |
| `GET` | `/api/tasks/{task_id}` | Returns task status, progress, routing history, agent outputs, and final response |
| `GET` | `/api/tasks/{task_id}/activity` | Returns chronological agent/tool/fallback events for a task |
| `GET` | `/api/conversations` | Lists recent conversation threads |
| `GET` | `/api/conversations/{thread_id}` | Returns conversation metadata and all associated tasks |

---

## Limitations

- **Live LLM Credentials Required for Real Inference**: If `.env` contains placeholder or invalid `GROQ_API_KEY` / `GOOGLE_API_KEY` values, live `/api/models?verify=true` and task runs will report authentication errors (`401` / `400`).
- **Sample Data Scope**: Email triage operates exclusively on the 5 seeded local SQLite sample emails in read-only mode; no external IMAP/Gmail integration is included.
- **Single-Process Background Execution**: Tasks run via FastAPI `BackgroundTasks` in-process; for horizontal scaling, move execution to a dedicated worker queue.

---

## License & Attribution

This project preserves the original MIT License (`LICENSE`, Copyright (c) 2024 LangChain) from [langchain-ai/langgraph-101](https://github.com/langchain-ai/langgraph-101). All newly developed OpsCrew AI modules reside in `opscrew/` and `tests/`.
