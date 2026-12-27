# Plain Qwen4 generation on M3 Ultra

Start each server in a fresh process. For oMLX, give each launch a new
base directory to avoid persistent prefix hits. On both servers use the
same local MLX snapshot, disable thinking and speculative decoding, and
load only Qwen4-35B-A3B-4bit. For the AFM runs below, set
`AFM_QWEN4_PREFILL_BUFFERS=1` when starting the server.

Run the client once per launch. Change the port to match the server.

```sh
python3 Scripts/benchmarks/benchmark_qwen4_plain.py --port 8080 --repetitions 400 --tokens 1024
```

The client warms up with 256 generated tokens. Each measured request
must produce all requested tokens (256 by default, 512 or 1,024 optional)
with zero cached tokens. The client rejects cached warm-ups too. Use a
fresh cache directory if it reports a hit. Each stream must finish with
`length` or `stop`, include final usage and end with `[DONE]`. A disconnected
stream can report usage before it closes, so discard incomplete runs.
Rates come from server usage fields. First text and total time come from
the streaming client.

## Sustained generation on December 9, 2026

The 512 GB M3 Ultra used MLX snapshot
`8f55c0174eea7d6ee46ccaefdc1b59b219800209`. Each row reports the
median of three requests with 4,448–4,449 prompt tokens and 1,024
generated tokens, one request at a time at temperature zero.

| Server | Prefill tokens/s | Decode tokens/s | First text (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: |
| AFM with prompt scheduling | 2,927.16 | 143.39 | 1.5360 | 8.6827 |
| Stock oMLX 0.8.5 | 2,812.25 | 153.56 | 1.5894 | 8.2592 |

AFM served the first text 53 ms earlier. Its 6.6% lower decode rate
left it 424 ms behind at completion. This measures matched request
lengths. The servers produced different text. The AFM binary came from
a paired workspace and had SHA-256
`398c554d96a8f4b0f777b8d77b83567f47cd09cd39212363cda2a9b8948e7e02`.
A separate SwiftPM resolution of maclocal-api `93a2aad` verified AFMKit
`e31b2f1` without lockfile changes.

A 256-token scheduling screen measured 144.56 and 144.34 decode tokens/s
in the controls. Setting `MLX_BFS_MAX_WIDTH` to 4, 8 and 64 yielded
140.88, 144.18 and 144.58 respectively. `MLX_METAL_FAST_SYNCH=1` yielded
144.02. The small difference at width 64 was within the observed spread,
so these settings remain unchanged.

## Kernel experiments

Two experimental release builds each passed 104 focused Swift tests.
The sparse attention experiment staged two, four or eight keys and
values per iteration. The corresponding 256-token rates were 143.85,
143.48 and 142.66 tokens/s, below both controls (144.56 and 144.10).
The recurrent kernel varied SIMD groups per threadgroup and rows per
SIMD group. The best short run used eight groups and one row, reaching
144.54 versus an initial 144.15. The final control fell to 138.34,
so we repeated the comparison with longer generations.

The table follows launch order. Each AFM launch used the same experimental
executable with single-entry attention. The controls used the original
16 groups and one row. Each server generated three 1,024-token completions
after warm-up.

| Configuration | Decode tokens/s | Total (s) |
| --- | ---: | ---: |
| 8 groups, 1 row | 143.29 | 8.6949 |
| Control | 143.33 | 8.6958 |
| 16 groups, 2 rows | 143.36 | 8.6864 |
| Control | 142.77 | 8.7122 |
| 8 groups, 1 row | 143.30 | 8.6852 |
| Stock oMLX 0.8.5 | 152.95 | 8.2718 |

All five AFM configurations produced the same visible text hashes and
cache replay results. Neither kernel change showed a repeatable speedup.
The branch retains the existing kernels.

## Concurrent Qwen4 matrix

Use `benchmark_qwen4_matrix.py` to measure one warmed local HTTP server at a
time. Run the server and client on the same Mac. Use a local snapshot on an
external volume and leave download caches there. Stop competing inference
jobs before measuring. For paired development, build the AFM tree against
the changed SDK using the repository wrapper. The released CLI and its
pinned SDK stay unchanged.

```sh
MACLOCAL_AFMKIT_PATH=/path/to/AFMKit Scripts/swiftpm-reliable.sh build -c release --product afm
export MODEL=/Volumes/models/Qwen4-35B-A3B-4bit
export CLIENTS=4
.build/release/afm mlx -m "$MODEL" --hostname 127.0.0.1 --port 9999 \
    --no-think --disable-prefix-caching --concurrent "$CLIENTS"
```

Run the client in another terminal with the same model and client variables.

```sh
python3 Scripts/benchmarks/benchmark_qwen4_matrix.py \
    --url http://127.0.0.1:9999/v1 --model "$MODEL" --clients "$CLIENTS" \
    > "baseline-$CLIENTS.jsonl"
```

Restart with the candidate settings in the AFMKit Qwen4 notes and repeat
the client command with `--compare "baseline-$CLIENTS.jsonl"` and a separate
output file. Use client counts 1, 2, 4 and 8, restarting the server at each
count. Each run warms the server twice and then requests 256 output tokens
per client at approximately 4K, 16K, 64K and 128K. Set any explicit server
context limit above 131,328. For oMLX or mlx-serve use the corresponding
model alias and port, disable caches and speculation, and omit `--compare`.
Verify prompt lengths agree and record the server versions, checkpoint
revision and binary hashes alongside the JSONL.

- `aggregate_tps` counts output tokens from the first request submission
  through the last completion. It includes queueing and prefill.
- `ttft` starts at submission and ends at the first non-whitespace text.
  `stream_tps` uses the remaining token count over the remaining time.
  Chunk coalescing can affect that rate. Prompt tokens divided by TTFT
  include HTTP and scheduling time.
- The reported p95 is a nearest-rank observation within a cohort. At these
  client counts it equals the maximum. Use many independent runs before
  making latency percentile claims. Use the process sampler below for footprint.
  Capture Metal allocator counters separately when available.
- `--quality` runs six single-client probes instead of the throughput
  workload. Compare with the same option on both runs. A formatting error
  fails the exact answer check even when the two servers agree. The
  `matches` field compares the two streams independently. Treat exit status
  1 as a failed check and inspect individual results.

Keep the generated JSONL outside the repository.

### Measuring server memory on macOS

For a local server, pass the PID of the process that owns the model to
`--server-pid`. For example, start the built AFM binary directly in the
background in the same shell, record its PID with `server_pid=$!`, and wait
for it to be ready. Use the model and client variables defined above.

```sh
python3 Scripts/benchmarks/benchmark_qwen4_matrix.py \
    --url http://127.0.0.1:9999/v1 --model "$MODEL" --clients "$CLIENTS" \
    --server-pid "$server_pid" > "memory-$CLIENTS.jsonl"
```

The optional sampler reads macOS `ri_phys_footprint` at the cohort boundaries
and every 0.5 seconds. `peak_footprint_bytes` is the largest observed value.
`footprint_samples` is the number of observations. Divide bytes by 1,073,741,824
for GiB. An unreadable or replaced process fails the measurement. The PID
must identify the inference process itself. The sampler excludes children,
can miss transient spikes and cannot isolate GPU allocations.

Use the same warmup, sequence of prompt sizes and cache policy for each
engine. Report the inference process and flags. Compare answers with a
single-client reference for each prompt if simultaneous arrivals produce
different results. A run that returns the correct number of tokens can still
have a different response hash.
