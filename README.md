# High-Throughput Autonomous AI Systems (Digital Twin — MLX)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Apple MLX](https://img.shields.io/badge/AI-Apple%20MLX%20LoRA-purple)
![SQLite WAL](https://img.shields.io/badge/Storage-SQLite%20WAL--Sync-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

A high-throughput local data engineering, semantic filtering, and **Apple MLX LoRA** fine-tuning & inference pipeline engineered to normalize **33,000+ conversational interaction pairs** from SQLite `chat.db` schemas, execute non-blocking real-time **WAL-synchronized** polling, and enforce persona-driven stylistic policies.

> Includes a deterministic **synthetic `chat.db` generator** (`digital_twin.synthetic_db`) so the entire 33,000+ pair ETL pipeline, WAL concurrency stress test, and LoRA dataset export can be reproduced out of the box with zero private data.

---

## System Architecture

```mermaid
graph LR
    SYN["Synthetic chat.db Generator<br/>(WAL Mode + Core Data Schema)"] --> DB[(SQLite chat.db<br/>+ -wal / -shm)]
    DB -->|"Chunked Read-Only Stream<br/>(mode=ro, query_only=ON)"| ETL["ChatDBExtractor<br/>Streaming ETL &<br/>Burst Coalescing"]
    ETL --> GATE["SemanticFilter &<br/>StyleEnforcer<br/>(Regex + PII Gate)"]
    GATE -->|"90/10 Seeded Split"| JSONL["ChatML JSONL<br/>(train.jsonl / valid.jsonl)"]
    JSONL -->|"LoRA Rank=16, Alpha=32<br/>3,000 Iters"| MLX["Apple MLX<br/>Llama 3 8B 4-bit"]
    DB -->|"ROWID Watermark<br/>Non-Blocking Polls"| WAL["WALMessagePoller"]
    WAL --> AGENT["DigitalTwinAgent<br/>(@twin / @assistant)"]
    MLX --> AGENT
```

---

## Core Engineering Components

### 1. Streaming ETL & Synthetic Schema Reproducibility (`etl.py`, `synthetic_db.py`)
* **Synthetic `chat.db` Reproducer:** Generates an authentic WAL-enabled Apple Core Data schema (`handle`, `chat`, `message`, `chat_message_join`, `chat_handle_join`, plus composite `(handle_id, ROWID)` index) containing binary `streamtyped` `attributedBody` blobs, tapback reactions, attachment placeholders (`\ufffc`), multi-bubble bursts, and distractor handles.
* **Streaming Read-Only Ingestion:** Connects via read-only URI (`?mode=ro`, `PRAGMA query_only=ON`), executes strictly parameterized queries (`WHERE h.id = ?`), converts Core Data nanosecond/second timestamps (`2001-01-01` epoch), coalesces consecutive same-sender bursts within a configurable window (`120 s`), and emits ChatML JSONL (`train.jsonl` / `valid.jsonl`).

### 2. SQLite WAL-Synchronized Non-Blocking Polling (`wal_poller.py`)
* Enables concurrent high-throughput writes into `chat.db-wal` alongside continuous low-latency reads from `WALMessagePoller`.
* Tracks a monotonic `ROWID` high-watermark indexed on `(handle_id, ROWID)`, converting poll queries from full-table scans into $O(\log N + \Delta)$ B-tree lookups with zero writer lock contention.

### 3. Semantic Filtering & Stylistic Enforcement Engine (`filtering.py`)
* **Artifact Decoding (`clean_apple_artifacts`):** Extracts clean UTF-8 text from legacy `NSString+` / `streamtyped@` binary payloads, strips Apple metadata footers (`NSDictionary`, `__kIM`, `NSData`, `NSNumber`), removes zero-width/control characters, and normalizes Unicode NFC.
* **Regex Quality Gate (`SemanticFilter`):** Word-boundary regex rules (`\bsorry\b`, `\bapologi[sz]...`, `\bmy\s+bad\b`, `\bas\s+an\s+ai\b`, tapback detection) eliminate apologetic or robotic turns without substring false positives, while optional PII scrubbing masks emails and phone numbers (`[EMAIL]`, `[PHONE]`).
* **Stylistic Enforcement & Loop Guard (`StyleEnforcer`):** Enforces consistent lowercase persona formatting and strips invocation prefixes (`@twin`, `@assistant`) from sliding context history (`deque(maxlen=10)`) to prevent recursive prompt loops.

### 4. Apple MLX LoRA Fine-Tuning (`lora.py`, `configs/lora_llama3_8b.yaml`)

| Hyperparameter | Value |
| :--- | :--- |
| Base Model | `mlx-community/Meta-Llama-3-8B-Instruct-4bit` |
| Adaptation Method | LoRA (`rank=16`, `alpha=32.0`, `dropout=0.05`, `scale=2.0`) |
| Active Layers / Seq Len | `num_layers=16`, `max_seq_length=512`, `grad_checkpoint=true` |
| Optimization | `iters=3000`, `batch_size=4`, `learning_rate=1e-5` |

---

## Reproducible Benchmarks

Measured on Apple Silicon (`arm64`, Python 3.13.5) via `PYTHONPATH=src python3 benchmarks/run_benchmarks.py`:

### Stage 1 & 2: Synthetic DB Generation & Full 33k+ Pair Streaming ETL

| Metric | Measured Value |
| :--- | ---: |
| Synthetic SQLite Rows Generated | 81,566 rows (0.495 s — 164,669 rows/s) |
| Target Handle Rows Scanned | 80,566 rows |
| Normalized Interaction Pairs Exported | **34,761 pairs** (`train=31,284`, `valid=3,477`) |
| End-to-End ETL + Regex Filter + JSONL Time | 1.046 s |
| ETL Scan Throughput | **77,022 rows/s** |
| Normalized Pair Export Throughput | **33,232 pairs/s** |
| Filtered Noise Breakdown | semantic=2,239 · tapbacks=1,850 · attachments=1,850 |

### Stage 3: Concurrent SQLite WAL Non-Blocking Polling Under Write Load

| Metric | Measured Value |
| :--- | ---: |
| Concurrent Writer Transactions | 600 commits in 0.412 s (1,458 writes/s) |
| Read-Only Poll Iterations Executed | 48,864 polls |
| Poll Latency (Mean / p50) | **0.008 ms / 0.008 ms** (8 µs) |
| Poll Latency (p95 / p99 / Max) | **0.013 ms / 0.026 ms / 0.125 ms** |
| SQLite Lock Errors | **0** |
| Event Capture Integrity | **600 / 600 (100.0%)** |

---

## Running Tests, Type Checks & Benchmarks

```bash
# Run unit & multi-threaded WAL concurrency tests
PYTHONPATH=src python3 -m pytest -v

# Run strict static type checking
PYTHONPATH=src python3 -m mypy src

# Reproduce 34,761-pair ETL & WAL concurrency benchmark using synthetic chat.db
PYTHONPATH=src python3 benchmarks/run_benchmarks.py

# CLI pipeline example (synthetic DB -> ETL -> dataset schema check)
PYTHONPATH=src python3 -m digital_twin generate-synthetic --db-path /tmp/synth_chat.db --pairs 37000
PYTHONPATH=src python3 -m digital_twin etl --db-path /tmp/synth_chat.db --handle "+15550100001" --output-dir /tmp/synth_data
PYTHONPATH=src python3 -m digital_twin validate-dataset --data-dir /tmp/synth_data
```

## License

MIT License — see [LICENSE](LICENSE).
