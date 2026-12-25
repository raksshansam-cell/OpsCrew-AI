"""Domain tools for OpsCrew AI specialized agents.

Email triage tools are strictly read-only and operate exclusively on the
local SQLite sample_emails table.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import tool

from opscrew.db import OpsCrewStore

_KNOWLEDGE_BASE: list[dict[str, str]] = [
    {
        "topic": "redis connection pool exhaustion checkout latency",
        "title": "Runbook: Redis Connection Pool Mitigation",
        "content": (
            "1) Increase max_connections on checkout-service Redis client from 50 to 200; "
            "2) Enable circuit-breaker fallback for non-critical cart recommendations; "
            "3) Verify connection leak fix in checkout-worker v2.14.3."
        ),
    },
    {
        "topic": "onboarding automation enterprise customer q1 integration",
        "title": "Architecture Note: Customer Onboarding Automation",
        "content": (
            "Recommended stack: Webhook-triggered LangGraph workflow + CRM sync + "
            "automated workspace provisioning. Typical rollout takes 3 phases over 4 weeks: "
            "Phase 1 Discovery & Schema, Phase 2 Sandbox Pilot, Phase 3 Production Cutover."
        ),
    },
    {
        "topic": "oauth secret rotation security hygiene staging",
        "title": "Security SOP: OAuth Client Secret Rotation",
        "content": (
            "Generate dual-active secret in IAM vault, deploy to staging secrets manager, "
            "validate token exchange for 24h, then revoke legacy secret."
        ),
    },
    {
        "topic": "invoice finance approval cloudvector billing",
        "title": "Procurement SOP: SaaS Invoice Approval",
        "content": (
            "Invoices above $2,500 require Engineering Lead verification of usage metrics "
            "followed by Finance PO sign-off at least 3 business days before due date."
        ),
    },
]


def build_agent_tools(store: OpsCrewStore) -> dict[str, list[Any]]:
    """Create toolsets bound to the given OpsCrewStore instance."""

    @tool
    def search_ops_knowledge_base(query: str) -> str:
        """Search internal operations runbooks, SOPs, and architecture notes."""
        terms = [t.lower() for t in query.split() if len(t) > 2]
        matches = []
        for doc in _KNOWLEDGE_BASE:
            haystack = f"{doc['topic']} {doc['title']} {doc['content']}".lower()
            score = sum(1 for t in terms if t in haystack)
            if score > 0:
                matches.append((score, doc))
        matches.sort(key=lambda x: x[0], reverse=True)
        if not matches:
            return json.dumps(
                {
                    "matches": [],
                    "note": "No exact runbook match found; synthesize from general ops best practices.",
                }
            )
        return json.dumps({"matches": [m[1] for m in matches[:3]]})

    @tool
    def get_system_metrics_snapshot(service_name: str = "checkout-service") -> str:
        """Retrieve a read-only operational metrics snapshot for an internal service."""
        snapshots = {
            "checkout-service": {
                "service": "checkout-service",
                "p95_latency_ms": 2450,
                "error_rate_pct": 3.8,
                "redis_active_connections": 50,
                "redis_max_connections": 50,
                "status": "degraded",
            },
            "opscrew-staging": {
                "service": "opscrew-staging",
                "oauth_secret_age_days": 96,
                "status": "rotation_required",
            },
        }
        return json.dumps(
            snapshots.get(
                service_name,
                {"service": service_name, "status": "healthy", "p95_latency_ms": 140},
            )
        )

    @tool
    def list_sample_emails() -> str:
        """List all sample emails in the read-only inbox (no write/delete/send)."""
        emails = store.list_sample_emails()
        return json.dumps({"count": len(emails), "emails": emails})

    @tool
    def search_sample_emails(query: str) -> str:
        """Search sample emails by keyword in subject, sender, or body (read-only)."""
        emails = store.list_sample_emails(query=query)
        return json.dumps({"query": query, "count": len(emails), "emails": emails})

    @tool
    def get_sample_email(email_id: str) -> str:
        """Fetch full details of a single sample email by ID (read-only)."""
        email = store.get_sample_email(email_id)
        if not email:
            return json.dumps({"error": f"Email {email_id} not found"})
        return json.dumps(email)

    @tool
    def estimate_task_effort(task_count: int, complexity: str = "medium") -> str:
        """Estimate total engineering hours and recommended sprint allocation."""
        multipliers = {"low": 2, "medium": 4, "high": 8}
        hrs_per_task = multipliers.get(complexity.lower(), 4)
        total_hours = max(1, task_count) * hrs_per_task
        return json.dumps(
            {
                "task_count": task_count,
                "complexity": complexity,
                "estimated_total_hours": total_hours,
                "recommended_window": "1-2 days" if total_hours <= 16 else "1 sprint",
            }
        )

    @tool
    def format_markdown_report(
        title: str, executive_summary: str, bullets_json: str
    ) -> str:
        """Format structured findings into a clean Markdown executive report."""
        try:
            bullets = json.loads(bullets_json)
            if not isinstance(bullets, list):
                bullets = [str(bullets)]
        except Exception:
            bullets = [bullets_json]
        lines = [f"# {title}", "", "## Executive Summary", executive_summary, "", "## Key Recommendations"]
        for b in bullets:
            lines.append(f"- {b}")
        return "\n".join(lines)

    @tool
    def evaluate_quality_rubric(
        has_evidence: bool, has_action_items: bool, addresses_user_goal: bool
    ) -> str:
        """Score completeness against OpsCrew AI quality gate criteria."""
        score = 4
        if has_evidence:
            score += 2
        if has_action_items:
            score += 2
        if addresses_user_goal:
            score += 2
        return json.dumps(
            {
                "rubric_score": score,
                "passed": score >= 7,
                "criteria": {
                    "has_evidence": has_evidence,
                    "has_action_items": has_action_items,
                    "addresses_user_goal": addresses_user_goal,
                },
            }
        )

    return {
        "research": [search_ops_knowledge_base, get_system_metrics_snapshot],
        "email_triage": [list_sample_emails, search_sample_emails, get_sample_email],
        "task_planning": [estimate_task_effort],
        "report_generation": [format_markdown_report],
        "quality_review": [evaluate_quality_rubric],
    }
