"""Command-line interface for CDQ waste-heat steam yield gradient accumulation."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from cdq_steam_accum.coordinator import CdqPipelineCoordinator
from cdq_steam_accum.http_api import create_http_server
from cdq_steam_accum.quench_replay_probe.service import QuenchReplayProbe


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser supporting demo, bench, fault-replay/fuzz, and serve."""
    parser = argparse.ArgumentParser(
        prog="cdq_steam_accum",
        description="CDQ waste-heat steam yield batch-invariant gradient accumulation CLI",
    )
    parser.add_argument(
        "--db",
        default=os.environ.get("CDQ_DB_PATH", ":memory:"),
        help="SQLite WAL database path (default: $CDQ_DB_PATH or :memory:)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run end-to-end CDQ batch pipeline and 5-way parity demo")

    bench_p = sub.add_parser("bench", help="Run linear throughput and tracemalloc memory benchmark")
    bench_p.add_argument("--items", type=int, default=1500, help="Number of observations to process")
    bench_p.add_argument("--batch-size", type=int, default=50, help="Micro-batch size for benchmark")

    sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Replay large-offset, zero-scale, sentinel, padding, and rollback faults",
    )

    serve_p = sub.add_parser("serve", help="Start standard-library HTTP API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        coord = CdqPipelineCoordinator(args.db)
        try:
            report = coord.run_demo()
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["parity"]["all_passed"] else 1
        finally:
            coord.close()

    if args.command == "bench":
        probe = QuenchReplayProbe()
        bench = probe.run_linear_benchmark(items=args.items, batch_size=args.batch_size)
        print(json.dumps(bench.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.command in {"fault-replay", "fuzz"}:
        probe = QuenchReplayProbe()
        outcomes = probe.run_fault_replay()
        payload = {
            "all_passed": all(item.passed for item in outcomes),
            "checks": [
                {"scenario": item.scenario, "passed": item.passed, "detail": item.detail}
                for item in outcomes
            ],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload["all_passed"] else 1

    if args.command == "serve":
        coord = CdqPipelineCoordinator(args.db)
        server = create_http_server(args.host, args.port, coord)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coord.close()
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
