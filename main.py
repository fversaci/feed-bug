"""
Minimal reproducer for DALI bug: feed_input triggers crash on second call in CPU pipeline.

The crash always happens on the second feed_input when the CUDA runtime is present
but no driver is installed. However, the visible error is non-deterministic:
sometimes a Python RuntimeError is printed, sometimes the program silently stops
(segfault), and sometimes it hangs indefinitely. You may need to run main.py
several times to see the error.

The crash path:
  1. executor2 assigns a CUDA stream to CPU nodes (even in device_id=None pipelines)
  2. Pinned CPU outputs get set_order(device_stream) from ws.output_order()
  3. ForwardCurrentData(ws.Output<CPUBackend>(0), ...) swaps this device-ordered TL
     into the InputOperator's CachingList
  4. Next feed_input calls GetEmptyOutputBatch -> set_order(host) on the recycled item
  5. Buffer::set_order_impl calls host.wait(device) -> AccessOrder::wait()
  6. AccessOrder::wait() unconditionally calls cudaGetDevice() in its host branch
     → crashes on no-driver systems, or hangs/segfaults non-deterministically

Reproduction conditions:
  - CUDA runtime present but no driver: cudaGetDevice() → error code 35 (sometimes
    printed as RuntimeError, sometimes segfault or hang)
  - GPU system with stale stream: cudaStreamSynchronize() → cudaErrorInvalidResourceHandle
    (400), hang, or silent stop — all non-deterministic
"""

import numpy as np
import sys
import pathlib

import nvidia.dali as dali
import nvidia.dali.fn as fn
import nvidia.dali.plugin_manager as plugin_manager

# Load the feedbug plugin (built by pip install .)
plugin_path = pathlib.Path(__file__).parent / "libfeedbug.so"
if not plugin_path.exists():
    # Fallback: search in build output directory
    for candidate in pathlib.Path(__file__).parent.glob("build/**/libfeedbug*.so"):
        plugin_path = candidate
        break
    else:
        # Last fallback: any feedbug*.so anywhere
        for candidate in pathlib.Path(__file__).parent.glob("**/feedbug*.so"):
            plugin_path = candidate
            break
        else:
            raise FileNotFoundError(
                "feedbug shared library not found. Run: uv sync && uv run main.py"
            )

plugin_manager.load_library(str(plugin_path))
print(f"Loaded plugin: {plugin_path}", file=sys.stderr)


def build_pipeline():
    """CPU-only pipeline with a GPU consumer to trigger pinned CPU outputs."""
    @dali.pipeline_def(batch_size=4, num_threads=2, device_id=None)
    def pipeline():
        ids = fn.feed_bug(name="Reader")
        # A GPU conversion forces executor2 to mark the CPU output as pinned.
        # Without this, the device-ordered AccessOrder never leaks into tl_data_,
        # and the AccessOrder::wait() bug is not triggered.
        gpu_ids = ids.gpu()
        return gpu_ids

    pipe = pipeline()
    pipe.build()
    return pipe


def main():
    pipe = build_pipeline()

    # First feed_input + run: works
    batch1 = np.array([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=np.uint64)
    pipe.feed_input("Reader", batch1)
    results1 = pipe.run()
    print("First feed_input + run: OK", file=sys.stderr)

    # Second feed_input: crashes with cudaErrorInsufficientDriver (35) on no-driver
    # systems, or with cudaErrorInvalidResourceHandle (400) on GPU systems.
    batch2 = np.array([[9, 10], [11, 12], [13, 14], [15, 16]], dtype=np.uint64)
    try:
        pipe.feed_input("Reader", batch2)  # ← crash here
        results2 = pipe.run()
        print("Second feed_input + run: OK (bug not triggered)", file=sys.stderr)
    except Exception as e:
        # Re-raise with context for the bug report
        raise RuntimeError(
            f"BUG REPRODUCED: Second feed_input crashed.\n"
            f"This error is caused by DALI's AccessOrder::wait() "
            f"when cudaGetDevice() is called in the host-order branch.\n\n"
            f"Original error: {e}"
        ) from e


if __name__ == "__main__":
    main()
