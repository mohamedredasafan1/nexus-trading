"""Langfuse tracer — full hierarchical tracing for agent observability."""

from __future__ import annotations

import asyncio
import functools
import time
from contextlib import contextmanager
from typing import Any, Callable

import structlog

from nexus.config import get_settings

logger = structlog.get_logger(__name__)

_langfuse_client: Any = None


def _get_langfuse() -> Any:
    """Get or create Langfuse client singleton."""
    global _langfuse_client
    if _langfuse_client is not None:
        return _langfuse_client

    settings = get_settings()
    if not settings.has_langfuse or not settings.enable_langfuse:
        return None

    try:
        from langfuse import Langfuse
        _langfuse_client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host or "https://cloud.langfuse.com",
        )
        logger.info("langfuse_connected")
        return _langfuse_client
    except (ImportError, Exception) as e:
        logger.warning("langfuse_unavailable", error=str(e))
        return None


class NexusTracer:
    """
    Hierarchical tracer for the NEXUS agent pipeline.
    Wraps Langfuse traces with spans for each agent, LLM call, and decision.
    Falls back to structured logging when Langfuse is unavailable.
    """

    def __init__(self, name: str = "nexus") -> None:
        self._name = name
        self._langfuse = _get_langfuse()
        self._active_traces: dict[str, Any] = {}

    def start_trace(
        self,
        name: str,
        metadata: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> str:
        """Start a new trace. Returns trace_id."""
        trace_id = f"trace_{name}_{int(time.time() * 1000)}"

        if self._langfuse:
            try:
                trace = self._langfuse.start_span(
                    name=name,
                    metadata=metadata or {},
                )
                trace.update_trace(tags=tags or ["nexus"])
                self._active_traces[trace_id] = trace
                trace_id = trace.trace_id
            except Exception as e:
                logger.debug("langfuse_trace_error", error=str(e))

        logger.info("trace_started", trace_id=trace_id, name=name)
        return trace_id

    def add_span(
        self,
        trace_id: str,
        name: str,
        input_data: dict[str, Any] | None = None,
        output_data: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        level: str = "DEFAULT",
    ) -> str:
        """Add a span to an active trace."""
        span_id = f"span_{name}_{int(time.time() * 1000)}"

        trace = self._active_traces.get(trace_id)
        if trace and self._langfuse:
            try:
                span = trace.start_span(
                    name=name,
                    input=input_data,
                    output=output_data,
                    metadata=metadata or {},
                    level=level,
                )
                span_id = span.id
            except Exception:
                pass

        logger.debug("span_added", trace_id=trace_id, span=name)
        return span_id

    def add_generation(
        self,
        trace_id: str,
        name: str,
        model: str,
        input_text: str,
        output_text: str,
        usage: dict[str, int] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Record an LLM generation (token usage, cost)."""
        trace = self._active_traces.get(trace_id)
        if trace and self._langfuse:
            try:
                gen = trace.start_generation(
                    name=name,
                    model=model,
                    input=input_text[:2000],
                    output=output_text[:2000],
                    usage_details=usage or {},
                    metadata=metadata or {},
                )
                gen.end()
            except Exception:
                pass

        logger.debug(
            "llm_generation",
            trace_id=trace_id,
            model=model,
            tokens=usage.get("total", 0) if usage else 0,
        )

    def end_trace(
        self,
        trace_id: str,
        output: dict[str, Any] | None = None,
        status: str = "success",
    ) -> None:
        """End a trace."""
        trace = self._active_traces.pop(trace_id, None)
        if trace and self._langfuse:
            try:
                trace.update_trace(output=output, metadata={"status": status})
                trace.end()
            except Exception:
                pass

        logger.info("trace_ended", trace_id=trace_id, status=status)

    def score_trace(
        self,
        trace_id: str,
        name: str,
        value: float,
        comment: str = "",
    ) -> None:
        """Add a score to a trace (e.g., trade P&L, confidence accuracy)."""
        if self._langfuse:
            try:
                self._langfuse.create_score(
                    trace_id=trace_id,
                    name=name,
                    value=value,
                    comment=comment,
                )
            except Exception:
                pass

    def flush(self) -> None:
        """Flush pending events to Langfuse."""
        if self._langfuse:
            try:
                self._langfuse.flush()
            except Exception:
                pass


# ── Decorators ───────────────────────────────────────────────────────────────

_global_tracer = NexusTracer()


def traced(name: str | None = None, metadata: dict[str, Any] | None = None):
    """Decorator to trace a function execution."""
    def decorator(func: Callable) -> Callable:
        trace_name = name or func.__name__

        if asyncio.iscoroutinefunction(func):
            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                trace_id = _global_tracer.start_trace(trace_name, metadata=metadata)
                start = time.time()
                try:
                    result = await func(*args, **kwargs)
                    latency = (time.time() - start) * 1000
                    _global_tracer.end_trace(trace_id, output={
                        "latency_ms": round(latency, 1),
                        "result_type": type(result).__name__,
                    })
                    return result
                except Exception as e:
                    _global_tracer.end_trace(trace_id, output={"error": str(e)}, status="error")
                    raise
            return async_wrapper
        else:
            @functools.wraps(func)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                trace_id = _global_tracer.start_trace(trace_name, metadata=metadata)
                start = time.time()
                try:
                    result = func(*args, **kwargs)
                    latency = (time.time() - start) * 1000
                    _global_tracer.end_trace(trace_id, output={"latency_ms": round(latency, 1)})
                    return result
                except Exception as e:
                    _global_tracer.end_trace(trace_id, output={"error": str(e)}, status="error")
                    raise
            return sync_wrapper
    return decorator


def get_tracer() -> NexusTracer:
    return _global_tracer
