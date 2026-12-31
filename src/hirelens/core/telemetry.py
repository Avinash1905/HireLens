"""In-memory telemetry metrics and lightweight distributed tracing spans."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
import math
import threading
import time
from typing import Any, Callable, Deque, Dict, Iterator, List, Mapping, Optional, Tuple
import uuid


class MetricType(str, Enum):
    """Supported telemetry metric kinds."""

    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"


@dataclass(frozen=True)
class HistogramSnapshot:
    """Summary statistics computed over histogram observations."""

    count: int
    total: float
    minimum: float
    maximum: float
    mean: float
    p50: float
    p95: float
    p99: float


@dataclass(frozen=True)
class MetricSample:
    """Serialized representation of a metric and its label set."""

    name: str
    metric_type: MetricType
    labels: Tuple[Tuple[str, str], ...]
    value: Any


@dataclass(frozen=True)
class SpanEvent:
    """Timestamped annotation recorded inside a tracing span."""

    name: str
    timestamp: float
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SpanRecord:
    """Completed or in-flight tracing span record."""

    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    name: str
    start_time: float
    end_time: Optional[float] = None
    status: str = "ok"
    error_message: Optional[str] = None
    attributes: Dict[str, Any] = field(default_factory=dict)
    events: List[SpanEvent] = field(default_factory=list)

    @property
    def duration_ms(self) -> float:
        """Elapsed duration in milliseconds (0.0 while running)."""
        if self.end_time is None:
            return 0.0
        return max(0.0, (self.end_time - self.start_time) * 1000.0)


def _normalize_labels(labels: Optional[Mapping[str, str]]) -> Tuple[Tuple[str, str], ...]:
    if not labels:
        return ()
    return tuple(sorted((str(k), str(v)) for k, v in labels.items()))


def _percentile(sorted_values: List[float], quantile: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * quantile
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return sorted_values[low]
    weight = pos - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


class MetricsRegistry:
    """Thread-safe registry for counters, gauges, and bounded histograms."""

    def __init__(self, max_histogram_samples: int = 1024) -> None:
        if max_histogram_samples < 1:
            raise ValueError("max_histogram_samples must be >= 1")
        self._max_samples = max_histogram_samples
        self._lock = threading.RLock()
        self._counters: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], float] = {}
        self._gauges: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], float] = {}
        self._histograms: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], Deque[float]] = {}

    def inc(self, name: str, amount: float = 1.0, labels: Optional[Mapping[str, str]] = None) -> float:
        """Increment a counter and return the updated total."""
        key = (name, _normalize_labels(labels))
        with self._lock:
            new_val = self._counters.get(key, 0.0) + float(amount)
            self._counters[key] = new_val
            return new_val

    def set_gauge(self, name: str, value: float, labels: Optional[Mapping[str, str]] = None) -> None:
        """Set a gauge metric to a specific value."""
        key = (name, _normalize_labels(labels))
        with self._lock:
            self._gauges[key] = float(value)

    def observe(self, name: str, value: float, labels: Optional[Mapping[str, str]] = None) -> None:
        """Record an observation in a bounded histogram bucket."""
        key = (name, _normalize_labels(labels))
        with self._lock:
            bucket = self._histograms.get(key)
            if bucket is None:
                bucket = deque(maxlen=self._max_samples)
                self._histograms[key] = bucket
            bucket.append(float(value))

    def get_histogram(self, name: str, labels: Optional[Mapping[str, str]] = None) -> HistogramSnapshot:
        """Compute summary statistics for a histogram."""
        key = (name, _normalize_labels(labels))
        with self._lock:
            values = sorted(self._histograms.get(key, ()))
        if not values:
            return HistogramSnapshot(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        total = sum(values)
        return HistogramSnapshot(
            count=len(values),
            total=total,
            minimum=values[0],
            maximum=values[-1],
            mean=total / len(values),
            p50=_percentile(values, 0.50),
            p95=_percentile(values, 0.95),
            p99=_percentile(values, 0.99),
        )

    def snapshot(self) -> List[MetricSample]:
        """Return a point-in-time list of all registered metric samples."""
        samples: List[MetricSample] = []
        with self._lock:
            for (name, labels), value in self._counters.items():
                samples.append(MetricSample(name, MetricType.COUNTER, labels, value))
            for (name, labels), value in self._gauges.items():
                samples.append(MetricSample(name, MetricType.GAUGE, labels, value))
            hist_keys = list(self._histograms.keys())
        for name, labels in hist_keys:
            snap = self.get_histogram(name, dict(labels))
            samples.append(MetricSample(name, MetricType.HISTOGRAM, labels, snap))
        return samples

    def reset(self) -> None:
        """Clear all recorded metrics."""
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()


class SpanContext:
    """Mutable handle passed to callers inside a ``Tracer.span`` block."""

    def __init__(self, record: SpanRecord) -> None:
        self._record = record

    @property
    def record(self) -> SpanRecord:
        return self._record

    def set_attribute(self, key: str, value: Any) -> None:
        self._record.attributes[key] = value

    def add_event(self, name: str, attributes: Optional[Mapping[str, Any]] = None) -> None:
        self._record.events.append(SpanEvent(name=name, timestamp=time.time(), attributes=dict(attributes or {})))


class Tracer:
    """Thread-local nested span tracer with optional exporter callback."""

    def __init__(self, metrics: Optional[MetricsRegistry] = None, exporter: Optional[Callable[[SpanRecord], None]] = None) -> None:
        self._local = threading.local()
        self._metrics = metrics
        self._exporter = exporter
        self._completed: Deque[SpanRecord] = deque(maxlen=512)
        self._lock = threading.RLock()

    def _stack(self) -> List[SpanRecord]:
        stack = getattr(self._local, "stack", None)
        if stack is None:
            stack = []
            self._local.stack = stack
        return stack

    @contextmanager
    def span(self, name: str, attributes: Optional[Mapping[str, Any]] = None) -> Iterator[SpanContext]:
        """Trace the execution of a code block and record latency metrics."""
        stack = self._stack()
        parent = stack[-1] if stack else None
        record = SpanRecord(
            trace_id=parent.trace_id if parent else uuid.uuid4().hex,
            span_id=uuid.uuid4().hex[:16],
            parent_span_id=parent.span_id if parent else None,
            name=name,
            start_time=time.perf_counter(),
            attributes=dict(attributes or {}),
        )
        ctx = SpanContext(record)
        stack.append(record)
        try:
            yield ctx
        except Exception as exc:
            record.status = "error"
            record.error_message = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record.end_time = time.perf_counter()
            stack.pop()
            if self._metrics is not None:
                labels = {"span": name, "status": record.status}
                self._metrics.inc("hirelens_span_count", 1.0, labels)
                self._metrics.observe("hirelens_span_duration_ms", record.duration_ms, labels)
            with self._lock:
                self._completed.append(record)
            if self._exporter is not None:
                self._exporter(record)

    def recent_spans(self, limit: int = 50) -> List[SpanRecord]:
        """Return up to ``limit`` most recently completed spans."""
        with self._lock:
            items = list(self._completed)
        return items[-max(0, limit):]
