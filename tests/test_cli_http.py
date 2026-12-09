"""End-to-end coordinator, CLI, and HTTP API tests."""

import io
import json
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout

from cdq_steam_accum.cli import main as cli_main
from cdq_steam_accum.coordinator import CdqPipelineCoordinator
from cdq_steam_accum.http_api import CdqHttpApp, create_http_server


def _sample_payload_records() -> list[dict[str, object]]:
    return [
        {
            "record_id": f"REC-{i:03d}",
            "shift_id": ("SHIFT-A", "SHIFT-B", "SHIFT-C")[i % 3],
            "chamber_id": ("CDQ-1", "CDQ-2", "CDQ-3")[i % 3],
            "window_seq": 10 + (i // 3),
            "event_ts": float(600 + i * 10),
            "red_coke_temp_c": 995.0 + (i - 4) * 3.0,
            "circ_gas_flow_knm3h": 200.0 + (i - 4) * 2.0,
            "outlet_gas_temp_c": 880.0 + (i - 4) * 2.5,
            "inlet_gas_temp_c": 140.0 + (i % 3),
            "coke_flow_tph": 150.0 + (i % 4),
            "steam_yield_t_per_t": 0.54 + 0.004 * (i - 4),
        }
        for i in range(9)
    ]


class TestCliAndHttp(unittest.TestCase):
    def test_http_dispatch_health_routes_state_and_404(self) -> None:
        coord = CdqPipelineCoordinator(":memory:")
        try:
            app = CdqHttpApp(coord)
            status, health = app.dispatch("GET", "/healthz")
            self.assertEqual(status, 200)
            self.assertEqual(health["status"], "ok")

            status, routes = app.dispatch("GET", "/routes")
            self.assertEqual(status, 200)
            self.assertIn("POST /api/v1/cdq/batches", routes["routes"])

            status, state = app.dispatch("GET", "/api/v1/cdq/state")
            self.assertEqual(status, 200)
            self.assertEqual(state["policy"]["version"], "cdq-pol-v1")

            status, missing = app.dispatch("GET", "/api/v1/unknown")
            self.assertEqual(status, 404)
            self.assertIn("error", missing)
        finally:
            coord.close()

    def test_http_batch_commit_idempotency_and_audit(self) -> None:
        coord = CdqPipelineCoordinator(":memory:")
        try:
            app = CdqHttpApp(coord)
            body = json.dumps(
                {
                    "batch_id": "http-b1",
                    "idempotency_key": "http-k1",
                    "cutoff_window_seq": 50,
                    "micro_batch_size": 3,
                    "records": _sample_payload_records(),
                }
            ).encode("utf-8")
            status1, res1 = app.dispatch("POST", "/api/v1/cdq/batches", body)
            self.assertEqual(status1, 200)
            self.assertEqual(res1["status"], "COMMITTED")
            self.assertEqual(res1["step_index"], 1)
            self.assertFalse(res1["idempotent_replay"])

            status2, res2 = app.dispatch("POST", "/api/v1/cdq/batches", body)
            self.assertEqual(status2, 200)
            self.assertTrue(res2["idempotent_replay"])
            self.assertEqual(res2["step_index"], 1)

            status_audit, audit = app.dispatch("GET", "/api/v1/cdq/audit?limit=10")
            self.assertEqual(status_audit, 200)
            self.assertGreaterEqual(len(audit["events"]), 2)
            self.assertEqual(len(audit["batches"]), 1)
        finally:
            coord.close()

    def test_http_policy_rollback_endpoint_and_conflict_handling(self) -> None:
        coord = CdqPipelineCoordinator(":memory:")
        try:
            app = CdqHttpApp(coord)
            pol_v1 = coord.get_state()["policy"]
            pol_v2 = coord.publish_policy(
                "cdq-pol-v2", {"huber_delta": 0.25}, expected_lock_version=pol_v1["lock_version"]
            )
            batch_body = json.dumps(
                {"batch_id": "http-v2-b1", "cutoff_window_seq": 50, "records": _sample_payload_records()}
            ).encode("utf-8")
            s_b, r_b = app.dispatch("POST", "/api/v1/cdq/batches", batch_body)
            self.assertEqual(s_b, 200)
            self.assertEqual(r_b["policy_version"], "cdq-pol-v2")

            bad_rb = json.dumps({"target_version": "cdq-pol-v1", "expected_lock_version": 999}).encode("utf-8")
            s_err, _ = app.dispatch("POST", "/api/v1/cdq/policies/rollback", bad_rb)
            self.assertEqual(s_err, 409)

            ok_rb = json.dumps(
                {"target_version": "cdq-pol-v1", "expected_lock_version": pol_v2["lock_version"]}
            ).encode("utf-8")
            s_ok, res_rb = app.dispatch("POST", "/api/v1/cdq/policies/rollback", ok_rb)
            self.assertEqual(s_ok, 200)
            self.assertEqual(res_rb["active_policy"]["version"], "cdq-pol-v1")
            self.assertEqual(res_rb["isolated_batches"], 1)
        finally:
            coord.close()

    def test_http_bad_requests_return_400(self) -> None:
        coord = CdqPipelineCoordinator(":memory:")
        try:
            app = CdqHttpApp(coord)
            s1, _ = app.dispatch("POST", "/api/v1/cdq/batches", b"not-json")
            self.assertEqual(s1, 400)
            s2, _ = app.dispatch("POST", "/api/v1/cdq/batches", b'{"batch_id":"x","records":"bad"}')
            self.assertEqual(s2, 400)
            s3, _ = app.dispatch("POST", "/api/v1/cdq/policies/rollback", b"{}")
            self.assertEqual(s3, 400)
        finally:
            coord.close()

    def test_ephemeral_port_http_smoke(self) -> None:
        coord = CdqPipelineCoordinator(":memory:")
        server = create_http_server("127.0.0.1", 0, coord)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            coord.close()

    def test_cli_demo_and_bench_outputs_valid_json(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_out = json.loads(buf_demo.getvalue())
        self.assertTrue(demo_out["parity"]["all_passed"])

        buf_bench = io.StringIO()
        with redirect_stdout(buf_bench):
            rc_bench = cli_main(["bench", "--items", "200", "--batch-size", "40"])
        self.assertEqual(rc_bench, 0)
        bench_out = json.loads(buf_bench.getvalue())
        self.assertEqual(bench_out["items"], 200)

    def test_cli_fault_replay_and_fuzz_alias(self) -> None:
        for cmd in ("fault-replay", "fuzz"):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main([cmd])
            self.assertEqual(rc, 0)
            data = json.loads(buf.getvalue())
            self.assertTrue(data["all_passed"])
