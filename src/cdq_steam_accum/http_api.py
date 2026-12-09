"""Standard-library ThreadingHTTPServer API for CDQ steam accumulation."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from cdq_steam_accum.cdq_policy_wal.contracts import (
    IdempotencyConflictError,
    OptimisticLockError,
    PolicyNotFoundError,
    StalePolicyVersionError,
)
from cdq_steam_accum.coordinator import CdqPipelineCoordinator
from cdq_steam_accum.quench_window_in.contracts import BatchIngestError

ROUTES = (
    "GET /healthz",
    "GET /routes",
    "GET /api/v1/cdq/state",
    "POST /api/v1/cdq/batches",
    "POST /api/v1/cdq/policies/rollback",
    "GET /api/v1/cdq/audit",
)


class CdqHttpApp:
    """Pure Python HTTP request dispatcher backed by CdqPipelineCoordinator."""

    def __init__(self, coordinator: CdqPipelineCoordinator) -> None:
        self._coord = coordinator

    def dispatch(self, method: str, raw_path: str, body: bytes = b"") -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP request and return (status_code, json_payload)."""
        parsed = urlparse(raw_path)
        path = parsed.path
        query = parse_qs(parsed.query)
        upper_method = method.upper()

        try:
            if upper_method == "GET" and path == "/healthz":
                state = self._coord.get_state()
                return HTTPStatus.OK, {
                    "status": "ok",
                    "active_policy_version": state["policy"]["version"],
                    "step_index": state["checkpoint"]["step_index"],
                }

            if upper_method == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": list(ROUTES)}

            if upper_method == "GET" and path == "/api/v1/cdq/state":
                return HTTPStatus.OK, self._coord.get_state()

            if upper_method == "GET" and path == "/api/v1/cdq/audit":
                limit_raw = query.get("limit", ["50"])[0]
                limit = max(1, min(500, int(limit_raw)))
                return HTTPStatus.OK, self._coord.get_audit(limit=limit)

            if upper_method == "POST" and path == "/api/v1/cdq/batches":
                payload = self._decode_json(body)
                batch_id = str(payload.get("batch_id", "")).strip()
                records = payload.get("records")
                if not isinstance(records, list):
                    return HTTPStatus.BAD_REQUEST, {"error": "records must be a JSON array"}
                result = self._coord.process_batch(
                    batch_id=batch_id,
                    records=records,
                    idempotency_key=str(payload.get("idempotency_key", "")),
                    cutoff_window_seq=int(payload.get("cutoff_window_seq", 100)),
                    micro_batch_size=int(payload.get("micro_batch_size", 0)),
                    sharded=bool(payload.get("sharded", False)),
                )
                return HTTPStatus.OK, result

            if upper_method == "POST" and path == "/api/v1/cdq/policies/rollback":
                payload = self._decode_json(body)
                target_version = str(payload.get("target_version", "")).strip()
                if not target_version:
                    return HTTPStatus.BAD_REQUEST, {"error": "target_version is required"}
                expected_lock = int(payload.get("expected_lock_version", 0))
                reason = str(payload.get("reason", "api_rollback"))
                return HTTPStatus.OK, self._coord.rollback_policy(
                    target_version=target_version,
                    expected_lock_version=expected_lock,
                    reason=reason,
                )

            return HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {upper_method} {path}"}

        except (BatchIngestError, ValueError, json.JSONDecodeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
        except (OptimisticLockError, IdempotencyConflictError, StalePolicyVersionError) as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc)}
        except PolicyNotFoundError as exc:
            return HTTPStatus.NOT_FOUND, {"error": str(exc)}

    @staticmethod
    def _decode_json(body: bytes) -> dict[str, Any]:
        if not body:
            return {}
        data = json.loads(body.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON request body must be an object.")
        return data


def create_http_server(
    host: str,
    port: int,
    coordinator: CdqPipelineCoordinator,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to host:port using CdqHttpApp."""
    app = CdqHttpApp(coordinator)

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            status, payload = app.dispatch("GET", self.path)
            self._write_json(status, payload)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw_body = self.rfile.read(length) if length > 0 else b""
            status, payload = app.dispatch("POST", self.path, raw_body)
            self._write_json(status, payload)

        def _write_json(self, status: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), _Handler)
