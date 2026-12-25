"""FastAPI backend for OpsCrew AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, Field

from opscrew.config import ProviderName, Settings, get_settings
from opscrew.db import OpsCrewStore
from opscrew.graph import build_opscrew_graph, execute_opscrew_task
from opscrew.llm import verify_model_availability

STATIC_DIR = Path(__file__).resolve().parent / "static"


class TaskSubmitRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    thread_id: str | None = None
    provider: ProviderName = "groq"
    model: str | None = None
    allow_fallback: bool = True
    sync: bool = False


def create_app(
    store: OpsCrewStore | None = None,
    model_factory: Callable[[ProviderName, str | None, float], BaseChatModel] | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """Create and configure the OpsCrew AI FastAPI application."""
    cfg = settings or get_settings()
    db = store or OpsCrewStore(cfg.db_path)
    graph = build_opscrew_graph(db, model_factory=model_factory)

    app = FastAPI(
        title="OpsCrew AI",
        description="Multi-Agent Operations Orchestration Platform built on LangGraph",
        version="0.1.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _run_task_worker(
        task_id: str,
        thread_id: str,
        query: str,
        provider: ProviderName,
        model_name: str,
        allow_fallback: bool,
    ) -> None:
        try:
            execute_opscrew_task(
                graph=graph,
                store=db,
                task_id=task_id,
                thread_id=thread_id,
                user_query=query,
                provider=provider,
                model=model_name,
                allow_fallback=allow_fallback,
                max_iterations=cfg.max_supervisor_iterations,
            )
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            db.add_event(
                task_id=task_id,
                agent_name="system",
                event_type="task_error",
                summary=f"Unhandled execution error: {err[:180]}",
                payload={"error": err},
            )
            db.update_task(task_id, status="failed", progress=100, error=err)

    @app.get("/", include_in_schema=False)
    def serve_dashboard() -> FileResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Dashboard frontend not found.")
        return FileResponse(index_file)

    @app.get("/api/health")
    def health_check() -> dict[str, Any]:
        db_ok = db.check_health()
        return {
            "status": "ok" if db_ok else "degraded",
            "database": "ok" if db_ok else "error",
            "providers": {
                "groq": {
                    "configured": cfg.groq_configured,
                    "default_model": cfg.groq_model,
                },
                "gemini": {
                    "configured": cfg.gemini_configured,
                    "default_model": cfg.google_model,
                },
            },
        }

    @app.get("/api/models")
    def list_models(verify: bool = Query(default=False)) -> dict[str, Any]:
        catalog = cfg.get_model_catalog()
        result: dict[str, Any] = {
            "catalog": catalog,
            "defaults": {"groq": cfg.groq_model, "gemini": cfg.google_model},
            "configured": {"groq": cfg.groq_configured, "gemini": cfg.gemini_configured},
        }
        if verify:
            result["availability"] = [
                verify_model_availability("groq", cfg.groq_model, settings=cfg),
                verify_model_availability("gemini", cfg.google_model, settings=cfg),
            ]
        return result

    @app.get("/api/emails")
    def list_emails() -> dict[str, Any]:
        emails = db.list_sample_emails()
        return {"read_only": True, "count": len(emails), "emails": emails}

    @app.post("/api/tasks", status_code=202)
    def submit_task(
        payload: TaskSubmitRequest,
        background_tasks: BackgroundTasks,
    ) -> dict[str, Any]:
        chosen_model = payload.model or (
            cfg.groq_model if payload.provider == "groq" else cfg.google_model
        )
        thread_id = db.ensure_conversation(payload.thread_id, payload.query)
        task = db.create_task(
            thread_id=thread_id,
            user_query=payload.query,
            selected_provider=payload.provider,
            selected_model=chosen_model,
            max_iterations=cfg.max_supervisor_iterations,
        )
        db.add_event(
            task_id=task["task_id"],
            agent_name="system",
            event_type="task_submitted",
            summary=f"Task queued on {payload.provider} ({chosen_model})",
            payload={"allow_fallback": payload.allow_fallback},
        )

        if payload.sync:
            _run_task_worker(
                task["task_id"],
                thread_id,
                payload.query,
                payload.provider,
                chosen_model,
                payload.allow_fallback,
            )
            return db.get_task(task["task_id"]) or task

        background_tasks.add_task(
            _run_task_worker,
            task["task_id"],
            thread_id,
            payload.query,
            payload.provider,
            chosen_model,
            payload.allow_fallback,
        )
        return task

    @app.get("/api/tasks/{task_id}")
    def get_task_status(task_id: str) -> dict[str, Any]:
        task = db.get_task(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="Task not found")
        return task

    @app.get("/api/tasks/{task_id}/activity")
    def get_task_activity(task_id: str) -> dict[str, Any]:
        task = db.get_task(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="Task not found")
        events = db.get_task_events(task_id)
        return {
            "task_id": task_id,
            "status": task["status"],
            "progress": task["progress"],
            "current_agent": task["current_agent"],
            "events": events,
        }

    @app.get("/api/conversations")
    def get_conversations(limit: int = Query(default=30, ge=1, le=100)) -> dict[str, Any]:
        return {"conversations": db.list_conversations(limit=limit)}

    @app.get("/api/conversations/{thread_id}")
    def get_conversation(thread_id: str) -> dict[str, Any]:
        detail = db.get_conversation_detail(thread_id)
        if not detail:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return detail

    return app


app = create_app()
