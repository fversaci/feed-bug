# AGENTS.md — feed-bug

Minimal reproducer for a DALI bug (`AccessOrder::wait()` crashes on second `feed_input` in CPU-only pipeline). Not a production project.

---

## Project Structure

```
feed-bug/
├── main.py              # Bug reproducer (Python entry point)
├── pyproject.toml       # Python package config (setuptools + CMake build)
├── scripts/
│   └── build.py      # Pure Python CMake invoker (copies .so to repo root)
├── setup.py             # Custom build_ext using CMake
├── bug-description.md   # Full bug analysis and root cause
└── feedbug/
    ├── feedbug.cc       # C++ InputOperator<CPUBackend> plugin
    └── CMakeLists.txt   # C++ build (called by setup.py)
```

---

## Essential Commands

```bash
# Install Python deps and build C++ plugin
uv sync
uv run python scripts/build.py

# Run the reproducer (always crashes on second feed_input; error may not be printed)
uv run main.py
```

**Build gotchas**:
- `nvidia-dali-cuda130` must be in `build-system.requires` so it's available in the build isolation environment during `uv sync`
- CMake queries DALI via `python -c "import nvidia.dali..."` so DALI must be importable during build
- `tool.uv.scripts` (uv run scripts) requires uv ≥ 0.40; use `uv run python scripts/build.py` instead
- `main.py` searches for `libfeedbug.so` in the repo root with fallback glob patterns

---

## Architecture

### What the reproducer does

1. `main.py` loads the compiled C++ plugin via `plugin_manager.load_library()`
2. Builds a CPU-only DALI pipeline (`device_id=None`) with `.gpu()` conversion downstream
3. Calls `pipe.feed_input()` twice — the second call always triggers a crash in
   `AccessOrder::wait()`, but the visible error is non-deterministic (RuntimeError,
   silent segfault, or hang). You may need to run `main.py` several times to see the error.

### C++ plugin

`FeedBug` is an `InputOperator<CPUBackend>` that mirrors `ExternalSource<CPUBackend>::RunImpl`:
- Accepts data via `feed_input`, forwards to `ws.Output<CPUBackend>(0)`
- The `.gpu()` conversion forces executor2 to mark CPU outputs as **pinned** (needed for copy to GPU)
- This pinned state is what causes the device-ordered `AccessOrder` to leak through

### Build system

- `setup.py` defines a custom `build_ext` that calls CMake on `feedbug/CMakeLists.txt`
- `pyproject.toml` declares `setuptools>=64` and `cmake>=3.25` as build requirements
- CMake queries DALI's include/lib dirs and compile flags via `python -c "import nvidia.dali as dali; ..."`
- The build script copies the shared library to the repo root as `libfeedbug.so`

---

## Key Gotchas

- **Bug always triggers on second `feed_input`**, but the visible error is non-deterministic:
  sometimes a Python `RuntimeError` is printed, sometimes the program silently stops (segfault),
  and sometimes it hangs. **You may need to run `main.py` several times to see the error.**
  The underlying condition (device-ordered `AccessOrder` in the CachingList) is always triggered.
- **`.gpu()` call is required** — without a GPU conversion downstream, executor2 doesn't mark
  CPU outputs as pinned, and the device-order leak does not occur.
- **CUDA toolkit headers required to build** — CMake needs `driver_types.h` from CUDA toolkit.
  Set `CUDA_ROOT` or `CUDA_PATH` if non-standard location.
- **No `max_batch_size` in Python call** — `Pipeline::PrepareOpSpec` already injects
  `max_batch_size` before the operator runs. Passing it from Python causes a duplicate-argument
  assert.
- **DALI schema's `AddArg` requires type info** — `.AddArg("name")` without type info is not
  valid; the schema must use typed `AddArg` variants.

---

## Dependencies

- Python ≥ 3.12
- `nvidia-dali-cuda130>=2.1` (runtime)
- `setuptools>=64`, `cmake>=3.25` (build-time only)
- CUDA toolkit headers (for C++ plugin compilation)