"""Hello GPU: add two arrays on the OpenCL device and check against NumPy."""
from pathlib import Path

import numpy as np
import pyopencl as cl

KERNEL_PATH = Path(__file__).resolve().parent.parent / "kernels" / "vector_add.cl"


def main(n: int = 1 << 20) -> None:
    ctx = cl.create_some_context(interactive=False)
    queue = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
    device = ctx.devices[0]
    print(f"Device: {device.name} ({device.platform.name})")

    program = cl.Program(ctx, KERNEL_PATH.read_text()).build()

    a = np.random.rand(n).astype(np.float32)
    b = np.random.rand(n).astype(np.float32)
    c = np.empty_like(a)

    mf = cl.mem_flags
    a_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a)
    b_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=b)
    c_buf = cl.Buffer(ctx, mf.WRITE_ONLY, c.nbytes)

    event = program.vector_add(queue, (n,), None, a_buf, b_buf, c_buf, np.int32(n))
    event.wait()
    cl.enqueue_copy(queue, c, c_buf).wait()

    kernel_ms = (event.profile.end - event.profile.start) * 1e-6
    max_err = float(np.max(np.abs(c - (a + b))))
    print(f"n = {n}, kernel time = {kernel_ms:.3f} ms, max abs error = {max_err:.2e}")
    assert max_err == 0.0, "GPU result does not match NumPy"
    print("Hello GPU: OK")


if __name__ == "__main__":
    main()
