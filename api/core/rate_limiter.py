"""SQLite-backed distributed rate limiting and bounded heavy-work concurrency guards."""
from __future__ import annotations

import asyncio
import time
from typing import Callable

from fastapi import Depends, HTTPException, Request, status

from api.core.config import get_settings
from api.core.db import get_db, record_audit_event
from api.core.security import extract_client_ip

_HEAVY_JOB_SEMAPHORE: asyncio.Semaphore | None = None
_HEAVY_SEMAPHORE_LIMIT: int | None = None


def get_heavy_job_semaphore() -> asyncio.Semaphore:
    """Return process-level semaphore bounded by configured max_concurrent_heavy_jobs."""
    global _HEAVY_JOB_SEMAPHORE, _HEAVY_SEMAPHORE_LIMIT
    limit = get_settings().max_concurrent_heavy_jobs
    if _HEAVY_JOB_SEMAPHORE is None or _HEAVY_SEMAPHORE_LIMIT != limit:
        _HEAVY_JOB_SEMAPHORE = asyncio.Semaphore(limit)
        _HEAVY_SEMAPHORE_LIMIT = limit
    return _HEAVY_JOB_SEMAPHORE


async def acquire_heavy_slot(timeout_seconds: float = 10.0) -> asyncio.Semaphore:
    """Acquire bounded concurrency slot or shed load with HTTP 503."""
    sem = get_heavy_job_semaphore()
    try:
        await asyncio.wait_for(sem.acquire(), timeout=timeout_seconds)
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Server inference/preparation queue is busy. Please retry shortly.",
            headers={"Retry-After": "5"},
        ) from exc
    return sem


def check_rate_limit(bucket_key: str, *, max_requests: int, window_seconds: int = 60) -> tuple[bool, int, int]:
    """Atomically increment fixed-window counter in SQLite. Returns (allowed, remaining, retry_after)."""
    now = int(time.time())
    window_start = now - (now % window_seconds)
    retry_after = max(1, (window_start + window_seconds) - now)

    with get_db(immediate=True) as conn:
        # Opportunistic cleanup of old rate-limit buckets (> 5 windows behind)
        conn.execute(
            "DELETE FROM rate_limits WHERE window_start < ?",
            (window_start - (window_seconds * 5),),
        )
        row = conn.execute(
            """
            INSERT INTO rate_limits (bucket_key, window_start, count)
            VALUES (?, ?, 1)
            ON CONFLICT(bucket_key, window_start)
            DO UPDATE SET count = rate_limits.count + 1
            RETURNING count
            """,
            (bucket_key, window_start),
        ).fetchone()
        count = int(row["count"])

    remaining = max(0, max_requests - count)
    return count <= max_requests, remaining, retry_after


def rate_limit_dependency(scope: str, *, limit_getter: Callable[[], int], window_seconds: int = 60):
    """FastAPI dependency enforcing multi-worker-safe per-IP/user rate limits."""

    def _guard(request: Request) -> None:
        max_requests = max(1, int(limit_getter()))
        user_id = getattr(request.state, "user_id", None)
        principal = f"user:{user_id}" if user_id else f"ip:{extract_client_ip(request)}"
        bucket_key = f"{scope}:{principal}"
        allowed, _remaining, retry_after = check_rate_limit(
            bucket_key,
            max_requests=max_requests,
            window_seconds=window_seconds,
        )
        if not allowed:
            record_audit_event(
                event_type="RATE_LIMIT_EXCEEDED",
                outcome="blocked",
                user_id=user_id,
                request_id=getattr(request.state, "request_id", None),
                ip_address=extract_client_ip(request),
                resource_type="endpoint_scope",
                resource_id=scope,
                details={"limit": max_requests, "window_seconds": window_seconds},
            )
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded for {scope}. Try again in {retry_after} seconds.",
                headers={"Retry-After": str(retry_after)},
            )

    return Depends(_guard)


def reset_rate_limits() -> None:
    """Utility for tests to clear rate-limit counters."""
    with get_db(immediate=True) as conn:
        conn.execute("DELETE FROM rate_limits")
