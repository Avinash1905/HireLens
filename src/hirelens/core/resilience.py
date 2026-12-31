"""Retry policies, backoff calculation, circuit breaker, and bulkhead guards."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import functools
import random
import threading
import time
from typing import Callable, Deque, Optional, Tuple, Type, TypeVar

T = TypeVar("T")


class BackoffStrategy(str, Enum):
    """Delay progression strategy between retry attempts."""

    FIXED = "fixed"
    LINEAR = "linear"
    EXPONENTIAL = "exponential"


class CircuitState(str, Enum):
    """Lifecycle states of a circuit breaker."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpenError(RuntimeError):
    """Raised when a call is rejected because the circuit breaker is open."""


class RetryExhaustedError(RuntimeError):
    """Raised when all retry attempts fail."""

    def __init__(self, attempts: int, last_error: BaseException) -> None:
        super().__init__(f"Operation failed after {attempts} attempt(s): {last_error}")
        self.attempts = attempts
        self.last_error = last_error


@dataclass(frozen=True)
class RetryPolicy:
    """Configuration for retry loops and backoff timing."""

    max_attempts: int = 3
    base_delay_seconds: float = 0.1
    max_delay_seconds: float = 5.0
    strategy: BackoffStrategy = BackoffStrategy.EXPONENTIAL
    jitter_ratio: float = 0.2
    retry_on: Tuple[Type[BaseException], ...] = (Exception,)

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.base_delay_seconds < 0:
            raise ValueError("base_delay_seconds must be >= 0")
        if not 0.0 <= self.jitter_ratio <= 1.0:
            raise ValueError("jitter_ratio must be in [0.0, 1.0]")

    def compute_delay(self, attempt: int, rng: Optional[random.Random] = None) -> float:
        """Compute wait time before the next retry after 1-indexed ``attempt``."""
        step = max(1, attempt)
        if self.strategy is BackoffStrategy.FIXED:
            delay = self.base_delay_seconds
        elif self.strategy is BackoffStrategy.LINEAR:
            delay = self.base_delay_seconds * step
        else:
            delay = self.base_delay_seconds * (2 ** (step - 1))
        delay = min(delay, self.max_delay_seconds)
        if self.jitter_ratio > 0 and delay > 0:
            gen = rng or random
            spread = delay * self.jitter_ratio
            delay = max(0.0, delay + gen.uniform(-spread, spread))
        return delay


def retry_call(
    func: Callable[[], T],
    policy: Optional[RetryPolicy] = None,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
    on_retry: Optional[Callable[[int, BaseException, float], None]] = None,
) -> T:
    """Invoke ``func`` with retries governed by ``policy``."""
    cfg = policy or RetryPolicy()
    last_error: Optional[BaseException] = None
    for attempt in range(1, cfg.max_attempts + 1):
        try:
            return func()
        except cfg.retry_on as exc:
            last_error = exc
            if attempt >= cfg.max_attempts:
                break
            delay = cfg.compute_delay(attempt)
            if on_retry is not None:
                on_retry(attempt, exc, delay)
            if delay > 0:
                sleep_fn(delay)
    assert last_error is not None
    raise RetryExhaustedError(cfg.max_attempts, last_error) from last_error


def retry(policy: Optional[RetryPolicy] = None) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Decorator wrapping a callable with ``retry_call``."""
    cfg = policy or RetryPolicy()

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args: object, **kwargs: object) -> T:
            return retry_call(lambda: func(*args, **kwargs), cfg)

        return wrapper

    return decorator


@dataclass(frozen=True)
class CircuitBreakerConfig:
    """Thresholds controlling circuit breaker transitions."""

    failure_threshold: int = 5
    recovery_timeout_seconds: float = 30.0
    half_open_max_probes: int = 2
    window_size: int = 20

    def __post_init__(self) -> None:
        if self.failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if self.window_size < self.failure_threshold:
            raise ValueError("window_size must be >= failure_threshold")


@dataclass(frozen=True)
class CircuitBreakerSnapshot:
    """Read-only status snapshot of a circuit breaker."""

    name: str
    state: CircuitState
    failure_count: int
    total_in_window: int
    opened_at: Optional[float]


class CircuitBreaker:
    """Thread-safe circuit breaker protecting flaky downstream operations."""

    def __init__(
        self,
        name: str,
        config: Optional[CircuitBreakerConfig] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self.config = config or CircuitBreakerConfig()
        self._clock = clock
        self._lock = threading.RLock()
        self._state = CircuitState.CLOSED
        self._outcomes: Deque[bool] = deque(maxlen=self.config.window_size)
        self._opened_at: Optional[float] = None
        self._half_open_successes = 0

    def _refresh_state_locked(self) -> None:
        if self._state is CircuitState.OPEN and self._opened_at is not None:
            if self._clock() - self._opened_at >= self.config.recovery_timeout_seconds:
                self._state = CircuitState.HALF_OPEN
                self._half_open_successes = 0

    def snapshot(self) -> CircuitBreakerSnapshot:
        """Return a thread-safe summary of current breaker state."""
        with self._lock:
            self._refresh_state_locked()
            failures = sum(1 for ok in self._outcomes if not ok)
            return CircuitBreakerSnapshot(
                name=self.name,
                state=self._state,
                failure_count=failures,
                total_in_window=len(self._outcomes),
                opened_at=self._opened_at,
            )

    def _record_success(self) -> None:
        with self._lock:
            self._outcomes.append(True)
            if self._state is CircuitState.HALF_OPEN:
                self._half_open_successes += 1
                if self._half_open_successes >= self.config.half_open_max_probes:
                    self._state = CircuitState.CLOSED
                    self._opened_at = None
                    self._outcomes.clear()

    def _record_failure(self) -> None:
        with self._lock:
            self._outcomes.append(False)
            failures = sum(1 for ok in self._outcomes if not ok)
            if self._state is CircuitState.HALF_OPEN or failures >= self.config.failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()
                self._half_open_successes = 0

    def call(self, func: Callable[..., T], *args: object, **kwargs: object) -> T:
        """Execute ``func`` if the circuit permits traffic."""
        with self._lock:
            self._refresh_state_locked()
            if self._state is CircuitState.OPEN:
                raise CircuitOpenError(f"Circuit breaker {self.name!r} is open")
        try:
            result = func(*args, **kwargs)
        except Exception:
            self._record_failure()
            raise
        self._record_success()
        return result


class Bulkhead:
    """Bounded concurrency guard backed by a semaphore."""

    def __init__(self, max_concurrent: int, acquire_timeout: float = 5.0) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")
        self._semaphore = threading.BoundedSemaphore(max_concurrent)
        self._timeout = acquire_timeout

    def call(self, func: Callable[..., T], *args: object, **kwargs: object) -> T:
        """Run ``func`` after acquiring a concurrency slot or raise ``TimeoutError``."""
        if not self._semaphore.acquire(timeout=self._timeout):
            raise TimeoutError("Bulkhead concurrency limit reached")
        try:
            return func(*args, **kwargs)
        finally:
            self._semaphore.release()
