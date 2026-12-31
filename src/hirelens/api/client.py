"""Typed Python SDK client for the HireLens HTTP API."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional

try:
    import httpx  # type: ignore

    HTTPX_AVAILABLE = True
except ImportError:
    httpx = None  # type: ignore[assignment]
    HTTPX_AVAILABLE = False

from .middleware import REQUEST_ID_HEADER


class HireLensClientError(RuntimeError):
    """Raised when the HireLens API returns an error status."""

    def __init__(self, status_code: int, message: str, payload: Any = None) -> None:
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code
        self.payload = payload


@dataclass
class ClientConfig:
    """Connection settings for :class:`HireLensClient`."""

    base_url: str = "http://127.0.0.1:8000"
    api_key: Optional[str] = None
    timeout_seconds: float = 15.0
    default_headers: Dict[str, str] = field(default_factory=dict)

    def build_headers(self, request_id: Optional[str] = None) -> Dict[str, str]:
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        headers.update(self.default_headers)
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if request_id:
            headers[REQUEST_ID_HEADER] = request_id
        return headers


TransportFn = Callable[[str, str, Optional[Dict[str, Any]], Dict[str, str]], tuple[int, Any]]


class HireLensClient:
    """HTTP client wrapper with optional `httpx` backend and injectable transport."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        *,
        api_key: Optional[str] = None,
        timeout_seconds: float = 15.0,
        transport: Optional[TransportFn] = None,
        headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.config = ClientConfig(
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            default_headers=dict(headers or {}),
        )
        self._transport = transport
        self._http: Any = None
        if self._transport is None:
            if not HTTPX_AVAILABLE:
                raise ImportError(
                    "httpx is required for HireLensClient unless a custom transport is provided. "
                    "Install it with: pip install 'hirelens[client]'"
                )
            self._http = httpx.Client(
                base_url=self.config.base_url,
                timeout=self.config.timeout_seconds,
            )

    def close(self) -> None:
        if self._http is not None:
            self._http.close()

    def __enter__(self) -> "HireLensClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
        request_id: Optional[str] = None,
    ) -> Any:
        headers = self.config.build_headers(request_id=request_id)
        full_path = path
        if params:
            query = "&".join(f"{k}={v}" for k, v in params.items() if v is not None)
            if query:
                full_path = f"{path}?{query}"

        if self._transport is not None:
            status_code, payload = self._transport(method, full_path, json_body, headers)
        else:
            response = self._http.request(
                method,
                path,
                json=json_body,
                params=params,
                headers=headers,
            )
            status_code = response.status_code
            payload = response.json() if response.content else None

        if status_code >= 400:
            detail = payload.get("detail", str(payload)) if isinstance(payload, dict) else str(payload)
            raise HireLensClientError(status_code, detail, payload=payload)
        return payload

    def health(self) -> Dict[str, Any]:
        return self._request("GET", "/health")

    def create_candidate(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._request("POST", "/api/v1/candidates", json_body=payload)

    def list_candidates(
        self,
        job_id: Optional[str] = None,
        stage: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        return self._request("GET", "/api/v1/candidates", params={"job_id": job_id, "stage": stage})

    def ingest_resume(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._request("POST", "/api/v1/resumes/ingest", json_body=payload)

    def match(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._request("POST", "/api/v1/match", json_body=payload)

    def schedule_interview(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._request("POST", "/api/v1/interviews", json_body=payload)

    def submit_scorecard(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._request("POST", "/api/v1/scorecards", json_body=payload)

    def run_fairness_audit(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._request("POST", "/api/v1/admin/fairness/audit", json_body=payload)

    def lint_jd(self, text: str, role_title: str = "") -> Dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/admin/jd/lint",
            json_body={"text": text, "role_title": role_title},
        )

    def verify_audit_chain(self) -> Dict[str, Any]:
        return self._request("GET", "/api/v1/admin/audit-log/verify")


__all__ = [
    "HTTPX_AVAILABLE",
    "ClientConfig",
    "HireLensClient",
    "HireLensClientError",
]
