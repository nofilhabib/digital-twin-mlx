"""End-to-end throughput & SQLite WAL concurrent polling latency benchmark."""

from __future__ import annotations

import argparse
import sqlite3
import tempfile
import threading
import time
from pathlib import Path

from digital_twin.etl import ChatDBExtractor
from digital_twin.filtering import PersonaPolicy
from digital_twin.synthetic_db import generate_synthetic_chat_db, unix_to_apple_ns
from digital_twin.wal_poller import WALMessagePoller


def percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = int(round((len(sorted_values) - 1) * pct))
    return sorted_values[idx]


def run_benchmark(num_pairs: int, wal_writes: int) -> None:
    with tempfile.TemporaryDirectory(prefix="digital_twin_bench_") as tmp:
        tmp_dir = Path(tmp)
        db_path = tmp_dir / "synthetic_chat.db"
        out_dir = tmp_dir / "export"

        t_gen0 = time.perf_counter()
        db_stats = generate_synthetic_chat_db(
            db_path,
            num_pairs=num_pairs,
            seed=42,
            enable_wal=True,
            clean_ratio=0.94,
        )
        t_gen = time.perf_counter() - t_gen0

        policy = PersonaPolicy(persona_name="AssistantTwin", enforce_lowercase=True)
        extractor = ChatDBExtractor(db_path, policy=policy, batch_size=4096)

        t_etl0 = time.perf_counter()
        etl_report = extractor.export_jsonl("+15550100001", out_dir, train_ratio=0.9, seed=42)
        t_etl = time.perf_counter() - t_etl0

        gen_rows_per_sec = db_stats.total_messages / max(t_gen, 1e-9)
        etl_rows_per_sec = etl_report.raw_rows_scanned / max(t_etl, 1e-9)
        etl_pairs_per_sec = etl_report.total_pairs / max(t_etl, 1e-9)

        # Concurrent WAL write vs. read-only poll stress test
        poll_latencies_ms: list[float] = []
        observed_count = 0
        lock_errors = 0
        done_writing = threading.Event()

        with WALMessagePoller(db_path, "+15550100001", max_history=10) as poller:
            poller.hydrate(limit=15)

            def writer_worker() -> None:
                conn = sqlite3.connect(str(db_path), timeout=5.0)
                try:
                    conn.execute("PRAGMA journal_mode=WAL;")
                    conn.execute("PRAGMA synchronous=NORMAL;")
                    base_ts = 1_765_000_000.0
                    for idx in range(wal_writes):
                        with conn:
                            conn.execute(
                                """
                                INSERT INTO message(
                                    guid, text, handle_id, date, is_from_me,
                                    associated_message_type, cache_has_attachments
                                ) VALUES (?, ?, 1, ?, 0, 0, 0)
                                """,
                                (
                                    f"bench-wal-{idx}",
                                    f"concurrent benchmark event #{idx}",
                                    unix_to_apple_ns(base_ts + idx),
                                ),
                            )
                        time.sleep(0.0004)
                finally:
                    conn.close()
                    done_writing.set()

            writer = threading.Thread(target=writer_worker, daemon=True)
            t_wal0 = time.perf_counter()
            writer.start()

            while not done_writing.is_set() or len(poll_latencies_ms) < 50:
                p0 = time.perf_counter()
                try:
                    batch = poller.poll_once()
                    observed_count += len(batch)
                except sqlite3.OperationalError:
                    lock_errors += 1
                poll_latencies_ms.append((time.perf_counter() - p0) * 1000.0)
                if done_writing.is_set():
                    break

            writer.join(timeout=10.0)
            observed_count += len(poller.poll_once())
            t_wal = time.perf_counter() - t_wal0

        poll_latencies_ms.sort()
        mean_poll_ms = sum(poll_latencies_ms) / max(len(poll_latencies_ms), 1)
        p50_ms = percentile(poll_latencies_ms, 0.50)
        p95_ms = percentile(poll_latencies_ms, 0.95)
        p99_ms = percentile(poll_latencies_ms, 0.99)
        max_poll_ms = poll_latencies_ms[-1] if poll_latencies_ms else 0.0
        capture_pct = (observed_count / max(wal_writes, 1)) * 100.0

        print("=== Digital Twin MLX Pipeline Benchmarks ===\n")
        print("### Stage 1 & 2: Synthetic DB Generation & Full Streaming ETL + Filtering\n")
        print("| Metric | Measured Value |")
        print("| :--- | ---: |")
        print(
            f"| Synthetic SQLite Rows Generated | {db_stats.total_messages:,} rows "
            f"({t_gen:.3f} s, {gen_rows_per_sec:,.0f} rows/s) |"
        )
        print(f"| Target Handle Rows Scanned | {etl_report.raw_rows_scanned:,} rows |")
        print(
            f"| Normalized Interaction Pairs Exported | {etl_report.total_pairs:,} pairs "
            f"(train={etl_report.train_pairs:,}, valid={etl_report.valid_pairs:,}) |"
        )
        print(f"| End-to-End ETL + Filter + JSONL Time | {t_etl:.3f} s |")
        print(f"| ETL Scan Throughput | {etl_rows_per_sec:,.0f} rows/s |")
        print(f"| Normalized Pair Throughput | {etl_pairs_per_sec:,.0f} pairs/s |")
        print(
            f"| Filtered Noise Breakdown | semantic={etl_report.filter_stats.rejected_semantic:,}, "
            f"tapbacks={etl_report.filter_stats.rejected_tapback:,}, "
            f"attachments={etl_report.filter_stats.rejected_attachment:,} |"
        )
        print("\n### Stage 3: Concurrent SQLite WAL Non-Blocking Polling Under Write Load\n")
        print("| Metric | Measured Value |")
        print("| :--- | ---: |")
        writes_per_sec = wal_writes / max(t_wal, 1e-9)
        print(
            f"| Concurrent Writer Transactions | {wal_writes:,} commits in "
            f"{t_wal:.3f} s ({writes_per_sec:,.0f} writes/s) |"
        )
        print(f"| Read-Only Poll Iterations | {len(poll_latencies_ms):,} polls |")
        print(f"| Poll Latency (Mean / p50) | {mean_poll_ms:.3f} ms / {p50_ms:.3f} ms |")
        print(
            "| Poll Latency (p95 / p99 / Max) | "
            f"{p95_ms:.3f} ms / {p99_ms:.3f} ms / {max_poll_ms:.3f} ms |"
        )
        print(f"| SQLite Lock Errors | {lock_errors} |")
        print(f"| Event Capture Integrity | {observed_count}/{wal_writes} ({capture_pct:.1f}%) |")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark ETL throughput and WAL polling latency")
    parser.add_argument("--pairs", type=int, default=37_000)
    parser.add_argument("--wal-writes", type=int, default=600)
    args = parser.parse_args()
    run_benchmark(num_pairs=args.pairs, wal_writes=args.wal_writes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
