"""HMAC-SHA256 signed webhook dispatcher with subscription filtering."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

Transport = Callable[[str, bytes, Mapping[str, str]], tuple[int, str]]


@dataclass(frozen=True)
class WebhookSubscription:
    """Registered webhook endpoint and subscribed event names."""

    subscription_id: str
    url: str
    secret: str
    events: frozenset[str] = field(default_factory=lambda: frozenset({"*"}))
    active: bool = True

    def matches(self, event_type: str) -> bool:
        """Return True when this active subscription listens to event_type."""
        return self.active and ("*" in self.events or event_type in self.events)


@dataclass(frozen=True)
class DeliveryAttempt:
    """Recorded delivery outcome for a signed webhook dispatch."""

    delivery_id: str
    subscription_id: str
    event_type: str
    url: str
    status_code: int
    succeeded: bool
    signature: str
    response_summary: str = ""
    attempts: int = 1

    def to_dict(self) -> dict[str, object]:
        """Serialize delivery attempt record."""
        return {
            "delivery_id": self.delivery_id,
            "subscription_id": self.subscription_id,
            "event_type": self.event_type,
            "url": self.url,
            "status_code": self.status_code,
            "succeeded": self.succeeded,
            "signature": self.signature,
            "attempts": self.attempts,
            "response_summary": self.response_summary,
        }


def compute_signature(secret: str, timestamp: int, raw_body: bytes) -> str:
    """Compute a versioned HMAC-SHA256 signature over timestamp and payload."""
    signed_content = f"{timestamp}.".encode("utf-8") + raw_body
    digest = hmac.new(secret.encode("utf-8"), signed_content, hashlib.sha256).hexdigest()
    return f"v1={digest}"


def verify_signature(
    secret: str,
    timestamp: int,
    raw_body: bytes,
    provided_signature: str,
    tolerance_seconds: int = 300,
    now_timestamp: int | None = None,
) -> bool:
    """Verify HMAC signature in constant time and enforce timestamp replay tolerance."""
    current = int(time.time()) if now_timestamp is None else now_timestamp
    if abs(current - timestamp) > tolerance_seconds:
        return False
    expected = compute_signature(secret, timestamp, raw_body)
    return hmac.compare_digest(expected, provided_signature)


def _noop_transport(url: str, body: bytes, headers: Mapping[str, str]) -> tuple[int, str]:
    del url, body, headers
    return (200, "accepted")


class WebhookDispatcher:
    """Signs, filters, and delivers pipeline events to registered webhook endpoints."""

    def __init__(
        self,
        transport: Transport | None = None,
        max_attempts: int = 3,
    ) -> None:
        self._transport: Transport = transport or _noop_transport
        self.max_attempts = max(1, max_attempts)
        self._subscriptions: dict[str, WebhookSubscription] = {}
        self.history: list[DeliveryAttempt] = []

    def subscribe(self, subscription: WebhookSubscription) -> None:
        """Add or update a webhook subscription."""
        if not subscription.url.startswith(("http://", "https://")):
            raise ValueError(f"Webhook URL must use http/https: {subscription.url}")
        if not subscription.secret:
            raise ValueError("Webhook secret must be non-empty")
        self._subscriptions[subscription.subscription_id] = subscription

    def unsubscribe(self, subscription_id: str) -> None:
        """Remove a subscription if present."""
        self._subscriptions.pop(subscription_id, None)

    def dispatch(
        self,
        event_type: str,
        payload: Mapping[str, Any],
        timestamp: int | None = None,
    ) -> list[DeliveryAttempt]:
        """Fan out a signed JSON event to all matching active subscriptions."""
        ts = int(time.time()) if timestamp is None else timestamp
        envelope = {
            "id": uuid.uuid4().hex,
            "type": event_type,
            "timestamp": ts,
            "data": dict(payload),
        }
        raw_body = json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode("utf-8")
        results: list[DeliveryAttempt] = []

        for sub in self._subscriptions.values():
            if not sub.matches(event_type):
                continue
            delivery_id = uuid.uuid4().hex[:16]
            signature = compute_signature(sub.secret, ts, raw_body)
            headers = {
                "Content-Type": "application/json",
                "X-HireLens-Event": event_type,
                "X-HireLens-Delivery": delivery_id,
                "X-HireLens-Timestamp": str(ts),
                "X-HireLens-Signature": signature,
            }
            attempt = self._deliver_with_retry(sub, event_type, delivery_id, raw_body, headers, signature)
            results.append(attempt)
            self.history.append(attempt)
        return results

    def _deliver_with_retry(
        self,
        sub: WebhookSubscription,
        event_type: str,
        delivery_id: str,
        raw_body: bytes,
        headers: Mapping[str, str],
        signature: str,
    ) -> DeliveryAttempt:
        status_code = 0
        summary = ""
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                status_code, summary = self._transport(sub.url, raw_body, headers)
                if 200 <= status_code < 300:
                    return DeliveryAttempt(
                        delivery_id=delivery_id,
                        subscription_id=sub.subscription_id,
                        event_type=event_type,
                        url=sub.url,
                        status_code=status_code,
                        succeeded=True,
                        signature=signature,
                        response_summary=summary,
                        attempts=attempts,
                    )
                if 400 <= status_code < 500 and status_code != 429:
                    break
            except Exception as exc:  # noqa: BLE001 - capture transport errors
                status_code = 0
                summary = f"{type(exc).__name__}: {exc}"

        return DeliveryAttempt(
            delivery_id=delivery_id,
            subscription_id=sub.subscription_id,
            event_type=event_type,
            url=sub.url,
            status_code=status_code,
            succeeded=False,
            signature=signature,
            response_summary=summary,
            attempts=attempts,
        )
