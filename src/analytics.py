"""
analytics.py — Read-only analytics helpers for University KB dashboard.

Reads from ChromaStore.get_all_metadata() and returns plain dicts/lists
safe for Streamlit chart rendering. Never writes to ChromaDB.

Extension points for teammates:
  # [EXTENSION_POINT: BulkIngestionMonitoring]
  #   get_ingestion_job_history() — implemented by BulkMonitor teammate
  # [EXTENSION_POINT: RoleBasedAccessControl]
  #   get_user_query_stats() — implemented by RBAC teammate
"""
from __future__ import annotations
from datetime import datetime


def compute_dept_distribution(all_meta: list[dict]) -> dict[str, int]:
    """Return chunk count per department."""
    dist: dict[str, int] = {}
    for m in all_meta:
        dept = (m.get("department") or "GENERAL").strip()
        dist[dept] = dist.get(dept, 0) + 1
    return dict(sorted(dist.items(), key=lambda x: x[1], reverse=True))


def compute_doc_type_distribution(all_meta: list[dict]) -> dict[str, int]:
    """Return chunk count per doc_type."""
    dist: dict[str, int] = {}
    for m in all_meta:
        dt = m.get("doc_type") or "other"
        dist[dt] = dist.get(dt, 0) + 1
    return dict(sorted(dist.items(), key=lambda x: x[1], reverse=True))


def compute_verification_rate(all_meta: list[dict]) -> float:
    """Return fraction of chunks that are verified (0.0–1.0)."""
    if not all_meta:
        return 0.0
    verified = sum(1 for m in all_meta if m.get("verification_status") == "verified")
    return verified / len(all_meta)


def compute_priority_breakdown(all_meta: list[dict]) -> dict[str, int]:
    """Return count per priority level."""
    counts: dict[str, int] = {"high": 0, "medium": 0, "low": 0}
    for m in all_meta:
        p = m.get("priority") or "medium"
        counts[p] = counts.get(p, 0) + 1
    return counts


def compute_access_split(all_meta: list[dict]) -> dict[str, int]:
    """Return count of public vs internal chunks."""
    dist: dict[str, int] = {"public": 0, "internal": 0}
    for m in all_meta:
        a = m.get("access") or "public"
        dist[a] = dist.get(a, 0) + 1
    return dist


def compute_year_distribution(all_meta: list[dict]) -> dict[str, int]:
    """Return chunk count per year (string keys for chart compatibility)."""
    dist: dict[str, int] = {}
    for m in all_meta:
        y = str(m.get("year") or "Unknown")
        if y != "0":
            dist[y] = dist.get(y, 0) + 1
    return dict(sorted(dist.items()))


def get_pending_queue_count(all_meta: list[dict]) -> int:
    """Return number of chunks awaiting admin verification."""
    return sum(1 for m in all_meta if m.get("verification_status") == "pending")


def get_recent_sources(all_meta: list[dict], limit: int = 5) -> list[dict]:
    """Return the most recently uploaded unique source documents."""
    seen: set[str] = set()
    unique: list[dict] = []
    for m in sorted(all_meta, key=lambda x: x.get("uploaded_time", ""), reverse=True):
        src = m.get("source_file", "")
        if src and src not in seen:
            seen.add(src)
            unique.append(m)
        if len(unique) >= limit:
            break
    return unique


def compute_topic_diversity_score(all_meta: list[dict]) -> float:
    """Return a 0–1 diversity score: more unique topics = higher score."""
    if not all_meta:
        return 0.0
    topics = {m.get("topic", "") for m in all_meta if m.get("topic")}
    return min(1.0, len(topics) / max(1, len(all_meta) * 0.1))
