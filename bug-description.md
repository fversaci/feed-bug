# DALI Bug: `AccessOrder::wait()` Crashes on Second `feed_input` in CPU-Only Pipeline

**Severity**: High
**Affected versions**: DALI >= 2.1.0 (introduced in commit `268704ef`, Oct 2024)
**Component**: `dali/core/access_order.cc`, executor2 (`dali/pipeline/executor/executor2/`)

---

## Summary

In a CPU-only DALI pipeline (`device_id=None`) that uses an `InputOperator` which
forwards `feed_input` data directly to a workspace output (the same pattern used by
`ExternalSource<CPUBackend>`), calling `feed_input` a second time triggers a crash
deep inside `AccessOrder::wait()`. The crash **always happens** on the second
`feed_input` when the CUDA runtime is present but no driver is installed — however,
the **visible error behavior is non-deterministic**: the program may print a Python
`RuntimeError`, silently stop (segfault), or hang indefinitely. On GPU systems the
behavior is similarly non-deterministic (`cudaErrorInvalidResourceHandle`, hang, or
silent stop).

The root cause is that `AccessOrder::wait()` unconditionally calls `cudaGetDevice()`
in its **host-order branch**, which crashes when the CUDA runtime is present but
no driver is installed. The device-order call in the host branch was introduced in
DALI commit `268704ef` ("ExternalSource refactoring and fixing", Oct 2024).

---

## Reproducer

```bash
uv sync
uv run python scripts/build.py
uv run main.py    # ← always triggers crash on second feed_input; error may not be printed
```

On GPU systems, the crash is non-deterministic (timing-dependent `cudaErrorInvalidResourceHandle`, hang, or silent stop). On systems without a CUDA driver, the crash is always triggered on the second `feed_input`, but the visible error behavior varies: sometimes a Python `RuntimeError` is printed, sometimes the program silently stops (segfault), and sometimes it hangs indefinitely. **You may need to run the reproducer several times to see the error printed** — the underlying bug always happens, but the runtime's error reporting is non-deterministic.

### What the reproducer does

The reproducer consists of two files:

- **`feedbug/feedbug.cc`** — a minimal `InputOperator<CPUBackend>` that
  mirrors `ExternalSource<CPUBackend>::RunImpl`. It accepts data via
  `feed_input` and forwards it to `ws.Output<CPUBackend>(0)`:

  ```cpp
  void FeedBug::RunImpl(dali::Workspace &ws) {
    auto &output = ws.Output<dali::CPUBackend>(0);
    auto &thread_pool = ws.GetThreadPool();
    this->ForwardCurrentData(output, data_id_, thread_pool);
    SetDepletedOperatorTrace(ws, !HasDataInQueue());
  }
  ```

- **`main.py`** — builds a CPU-only pipeline (`device_id=None`) with a GPU consumer
  downstream (`.gpu()`) to force executor2 to mark the CPU output as pinned. It calls
  `feed_input` twice:

  ```python
  pipe.feed_input("Reader", batch1)
  results1 = pipe.run()      # works
  pipe.feed_input("Reader", batch2)  # ← crash here
  results2 = pipe.run()
  ```

The GPU consumer downstream is **required**: without it, executor2 marks all CPU
buffers as non-pinned and the device-order leak does not occur.

---

## Root Cause Analysis

### 1. The crash site: `AccessOrder::wait()` host branch

`dali/core/access_order.cc` — added in `268704ef`:

```cpp
void AccessOrder::wait(const AccessOrder &other) const {
  if (*this == other) return;
  if (!has_value() || !other.is_device()) return;

  // BUG: Defined unconditionally -- called even in the host branch below
  auto current_dev = []() {
    int dev;
    CUDA_CALL(cudaGetDevice(&dev));  // ← crashes here when no driver
    return dev;
  };

  auto need_device_switch = [&]() {
    return is_ambiguous_handle(other.stream_) && other.device_id() != current_dev();
  };

  if (is_device()) {
    // device branch -- uses need_device_switch() correctly
    // ...
  } else {
    // host branch -- STILL calls need_device_switch() → cudaGetDevice()!
    if (need_device_switch()) {
      DeviceGuard dg(device_id_);     // device_id_ == -1 for host order!
      CUDA_CALL(cudaStreamSynchronize(other.stream()));
    } else {
      CUDA_CALL(cudaStreamSynchronize(other.stream()));
    }
  }
}
```

The `current_dev` and `need_device_switch` lambdas are defined unconditionally,
**before** the `is_device()` branch. The host branch calls `need_device_switch()`
which invokes `cudaGetDevice()` — even though host-side stream synchronization
does not require a CUDA device context.

### 2. How a device-ordered `AccessOrder` leaks into a CPU-only pipeline

For a CPU pipeline with `device_id=None`, all `AccessOrder` instances should be
host-ordered. The bug triggers because a **device-ordered** `AccessOrder` leaks
into internal state. The leak path is:

**Step 1 — executor2 assigns a CUDA stream to CPU nodes**
`dali/pipeline/executor/executor2/exec2.cc:421` in `SetupStreamsImpl`:
```cpp
node.env.order = stream_idx.has_value()
               ? AccessOrder(streams_[*stream_idx].get())
               : AccessOrder::host();
```
When there are GPU nodes in the graph, `stream_idx` has a value for CPU nodes too,
so they receive a device-ordered `AccessOrder`.

**Step 2 — Pinned CPU outputs get the device order**
`dali/pipeline/executor/executor2/exec_node_task.cc:270-271` in `SetupOutputs`:
```cpp
if (pinned) {
    tl->set_order(ws.output_order(), false);  // writes device order to CPU TensorList
    tl->set_device_id(device);
}
```
For CPU outputs marked `pinned`, the code calls `set_order(ws.output_order(), false)`
where `ws.output_order()` is the device-ordered `AccessOrder` from step 1.

**Step 3 — ForwardCurrentData swaps the device order into the CachingList**
`dali/pipeline/operator/builtin/input_operator.cc:82-83`:
```cpp
std::swap(target, tensor_list_elm->data);
```
`target` is the workspace output with device order (from step 2). It is swapped
into the recycled queue item in `tl_data_`, so the CachingList now holds a
device-ordered buffer.

**Step 4 — Next feed_input resets the buffer to host order**
`dali/pipeline/operator/builtin/input_operator.h:545` in `GetEmptyOutputBatch`:
```cpp
result->data.set_order(internal_copy_order_);
```
For CPU backend, `internal_copy_order_` is `AccessOrder::host()`. The recycled
buffer (step 3) has device order; changing it to host triggers `host.wait(device)`.

**Step 5 — host.wait(device) calls cudaGetDevice()**
`dali/pipeline/data/buffer.cc:93` in `set_order_impl`:
```cpp
order.wait(order_);  // order=host, order_=device → AccessOrder::wait(host, device)
```

`AccessOrder::wait()` with host `*this` and device `other` reaches the host branch
and calls `cudaGetDevice()` (step 1 above) → **crash**.

### 3. Why it triggers on the second `feed_input`

- After the first `pipe.run()`, the `CachingList` holds a device-ordered queue item.
- `feed_input` calls `GetEmptyOutputBatch` which calls `set_order(host)` on that item.
- This triggers `host.wait(device)` every time — the bug **always happens** on the second
  `feed_input` (and every subsequent one).
- The **visible error** is non-deterministic because of how the CUDA runtime handles the
  `cudaGetDevice()` call in `AccessOrder::wait()`:
  - It may return an error code (`cudaErrorInsufficientDriver` = 35) → caught by `CUDA_CALL`
    → Python `RuntimeError` is printed.
  - It may cause a segfault → no Python exception → program silently stops.
  - The CUDA runtime may hang → program appears frozen.
- The exact outcome depends on the CUDA runtime version, the stream handle type
  (`cudaStreamPerThread` vs. concrete), and thread scheduling. On GPU systems with a
  stale CUDA stream, `cudaStreamSynchronize` produces the same non-deterministic behavior
  (`cudaErrorInvalidResourceHandle`, hang, or silent stop).

---

## Proposed Fix

Move the `current_dev` and `need_device_switch` lambdas inside the `is_device()`
branch. In the host branch, call `cudaStreamSynchronize(other.stream())` directly:

```cpp
void AccessOrder::wait(const AccessOrder &other) const {
  if (*this == other) return;
  if (!has_value() || !other.is_device()) return;

  if (is_device()) {
    auto current_dev = []() {
      int dev;
      CUDA_CALL(cudaGetDevice(&dev));
      return dev;
    };
    auto need_device_switch = [&]() {
      return is_ambiguous_handle(other.stream_) && other.device_id() != current_dev();
    };
    auto &pool = CUDAEventPool::instance();
    int other_dev = other.device_id();
    auto event = pool.Get(other_dev);
    if (need_device_switch()) {
      DeviceGuard dg(other.device_id_);
      CUDA_CALL(cudaEventRecord(event, other.stream()));
    } else {
      CUDA_CALL(cudaEventRecord(event, other.stream()));
    }
    if (is_ambiguous_handle(stream())) {
      DeviceGuard dg(device_id_);
      CUDA_CALL(cudaStreamWaitEvent(stream(), event, 0));
    } else {
      CUDA_CALL(cudaStreamWaitEvent(stream(), event, 0));
    }
    pool.Put(std::move(event), other_dev);
  } else {
    // Host order: synchronize on host. Explicit (non-ambiguous) stream handles
    // can be synchronized from any host thread; no device context needed.
    CUDA_CALL(cudaStreamSynchronize(other.stream()));
  }
}
```

**Key insight**: host-side synchronization of a CUDA stream does not require a
device context switch when the stream handle is an explicit lease from
`CUDAStreamPool`. The `DeviceGuard` with `device_id_ == -1` in the current host
branch is logically invalid anyway.

---

## Affected Components

| File | Role in the bug |
|------|----------------|
| `dali/core/access_order.cc` | Crash site: unconditional `cudaGetDevice()` in host branch |
| `dali/pipeline/executor/executor2/exec2.cc` | Assigns CUDA stream to CPU nodes via `SetupStreamsImpl` |
| `dali/pipeline/executor/executor2/exec_node_task.cc` | Sets device order on pinned CPU outputs in `SetupOutputs` |
| `dali/pipeline/operator/builtin/input_operator.cc` | `std::swap` in `ForwardCurrentData` leaks device order into CachingList |
| `dali/pipeline/operator/builtin/input_operator.h` | `GetEmptyOutputBatch` resets recycled buffer to host, triggering `host.wait(device)` |
| `dali/pipeline/data/buffer.cc` | `set_order_impl` calls `order.wait(order_)` which triggers the crash |

---

## Workarounds

1. **Rebuild pipeline per batch** — avoids stale device-ordered state. ~800% overhead.
2. **Patch DALI** — apply the fix above to `dali/core/access_order.cc`.
3. **Use `source_uuids` instead of `feed_input`** — `fn.crs4.cassandra` (CassandraSelfFeed)
   pre-feeds UUIDs internally via `SetDataSource` and does not expose the `feed_input`
   path that triggers the leak.