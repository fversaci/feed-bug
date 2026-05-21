# feed-bug

Minimal reproducer for a DALI bug: `AccessOrder::wait()` crashes on second `feed_input` in a CPU-only pipeline.

The bug is in `dali/core/access_order.cc` (DALI ≥ 2.1.0). When a CPU-only pipeline uses an `InputOperator` that forwards `feed_input` data to a workspace output, calling `feed_input` a second time crashes with a CUDA runtime error (e.g. `cudaErrorInvalidResourceHandle` on GPU systems, `cudaErrorInsufficientDriver` on systems without a CUDA driver).

See [bug-description.md](./bug-description.md) for the full root cause analysis and proposed fix.

## Build and run

```bash
uv sync
uv run python scripts/build.py
uv run main.py
```

The reproducer crashes on the second `feed_input` call, confirming the bug. On GPU systems the crash may be non-deterministic depending on CUDA stream lifecycle timing.