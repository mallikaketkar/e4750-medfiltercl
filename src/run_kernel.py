"""Shared PyOpenCL runner: build a .cl file, run a filter kernel on a batch, time every step.

Kernel convention (every filter in kernels/ follows it):

    __kernel void name(__global const float* in, __global float* out,
                       <extra buffers...>, <scalars...>, int W, int H)

with a 3D NDRange (x, y, slice): work-item (x, y, k) writes pixel (x, y) of slice k, at
index (k * H + y) * W + x. The global size is rounded up to a multiple of the work-group
size, so kernels must return early when x >= W or y >= H. Extra buffers (e.g. filter
weights) may be declared __global or __constant in the kernel; the host side is the same.

Times come from OpenCL profiling events, in milliseconds:
    h2d_ms     host -> device copies (image + extra buffers)
    kernel_ms  sum of all kernel launches
    d2h_ms     device -> host copy of the result
    total_ms   h2d + kernel + d2h

Example:
    runner = KernelRunner()
    out, t = runner.run("kernels/gauss_naive.cl", "gauss_naive", batch,
                        buffers=[weights], scalars=[np.int32(R)], local_size=(16, 16))

For multi-pass filters (separable row + column), use upload / launch / download so the
intermediate image stays on the GPU; see run_two_pass.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyopencl as cl

REPO = Path(__file__).resolve().parent.parent
MF = cl.mem_flags


@dataclass
class Timing:
    h2d_ms: float = 0.0
    kernel_ms: float = 0.0
    d2h_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return self.h2d_ms + self.kernel_ms + self.d2h_ms

    def as_dict(self) -> dict[str, float]:
        return {"h2d_ms": self.h2d_ms, "kernel_ms": self.kernel_ms,
                "d2h_ms": self.d2h_ms, "total_ms": self.total_ms}


def event_ms(event: cl.Event) -> float:
    """Device time of a finished event, in milliseconds."""
    event.wait()
    return (event.profile.end - event.profile.start) * 1e-6


def round_up(n: int, multiple: int) -> int:
    return ((n + multiple - 1) // multiple) * multiple


def as_batch(image: np.ndarray) -> np.ndarray:
    """Accept (H, W) or (N, H, W); return a C-contiguous float32 (N, H, W) array."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim == 2:
        image = image[None]
    if image.ndim != 3:
        raise ValueError(f"expected (H, W) or (N, H, W), got shape {image.shape}")
    return np.ascontiguousarray(image)


@dataclass
class KernelRunner:
    """One OpenCL context + profiling queue on the first GPU, with a program cache."""

    device_type: int = cl.device_type.GPU
    ctx: cl.Context = field(init=False)
    queue: cl.CommandQueue = field(init=False)
    device: cl.Device = field(init=False)
    _programs: dict = field(init=False, default_factory=dict)
    _kernels: dict = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        devices = [d for p in cl.get_platforms() for d in p.get_devices(device_type=self.device_type)]
        if not devices:
            raise RuntimeError("no OpenCL GPU found; check `clinfo -l`")
        self.device = devices[0]
        self.ctx = cl.Context([self.device])
        self.queue = cl.CommandQueue(self.ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)

    # ---- building ---------------------------------------------------------------------

    def program(self, path: str | Path, options: tuple[str, ...] = ()) -> cl.Program:
        """Build a .cl file (path relative to the repo or absolute), cached per options.

        options are compiler flags, e.g. ("-cl-fast-relaxed-math",) or ("-DUSE_NATIVE_EXP",).
        The cache key includes the file's modification time, so edits are rebuilt.
        """
        path = Path(path)
        if not path.is_absolute():
            path = REPO / path
        key = (str(path), tuple(options), path.stat().st_mtime_ns)
        if key not in self._programs:
            self._programs[key] = cl.Program(self.ctx, path.read_text()).build(options=list(options))
        return self._programs[key]

    def kernel(self, path: str | Path, name: str, options: tuple[str, ...] = ()) -> cl.Kernel:
        """Kernel object, cached alongside its program (re-creating one per run is slow)."""
        prg = self.program(path, options)
        key = (id(prg), name)
        if key not in self._kernels:
            self._kernels[key] = cl.Kernel(prg, name)
        return self._kernels[key]

    # ---- work sizes -------------------------------------------------------------------

    def check_local_size(self, kernel: cl.Kernel, local_size) -> None:
        """Raise ValueError if a work-group size is not valid for this kernel on this device.

        The work-group sweep catches this to skip invalid sizes.
        """
        if local_size is None:
            return
        dims = tuple(local_size) + (1,) * (3 - len(local_size))
        limit = kernel.get_work_group_info(cl.kernel_work_group_info.WORK_GROUP_SIZE, self.device)
        total = int(np.prod(dims))
        if total > limit:
            raise ValueError(f"work-group {dims} has {total} work-items; this kernel allows {limit}")
        for d, (n, m) in enumerate(zip(dims, self.device.max_work_item_sizes)):
            if n > m:
                raise ValueError(f"work-group dim {d} = {n} exceeds the device limit {m}")

    @staticmethod
    def sizes(shape: tuple[int, int, int], local_size):
        """Global and local NDRange for a (N, H, W) batch and a 2D work-group (lx, ly)."""
        n, h, w = shape
        if local_size is None:
            return (w, h, n), None
        lx, ly = local_size[0], local_size[1]
        return (round_up(w, lx), round_up(h, ly), n), (lx, ly, 1)

    # ---- low level: keep data on the GPU between passes ------------------------------

    def upload(self, array: np.ndarray, timing: Timing) -> cl.Buffer:
        array = np.ascontiguousarray(array)
        buf = cl.Buffer(self.ctx, MF.READ_ONLY, array.nbytes)
        timing.h2d_ms += event_ms(cl.enqueue_copy(self.queue, buf, array, is_blocking=False))
        return buf

    def empty(self, nbytes: int) -> cl.Buffer:
        return cl.Buffer(self.ctx, MF.READ_WRITE, nbytes)

    def launch(self, kernel: cl.Kernel, shape, local_size, args, timing: Timing) -> None:
        """Run one kernel over a (N, H, W) batch; args are passed after (in, out) order as given."""
        self.check_local_size(kernel, local_size)
        global_size, local = self.sizes(shape, local_size)
        event = kernel(self.queue, global_size, local, *args)
        timing.kernel_ms += event_ms(event)

    def download(self, buf: cl.Buffer, shape, timing: Timing) -> np.ndarray:
        out = np.empty(shape, dtype=np.float32)
        timing.d2h_ms += event_ms(cl.enqueue_copy(self.queue, out, buf, is_blocking=False))
        return out

    # ---- high level ------------------------------------------------------------------

    def run(self, path, name, image, buffers=(), scalars=(), local_size=None, options=()):
        """Run a single-pass filter on an image or batch. Returns (output, Timing).

        buffers: extra numpy arrays copied to the GPU (e.g. weights), in kernel order.
        scalars: numpy scalars after the buffers (e.g. np.int32(R), np.float32(sigma)).
        W and H are appended automatically.
        """
        batch = as_batch(image)
        n, h, w = batch.shape
        timing = Timing()
        kernel = self.kernel(path, name, options)
        d_in = self.upload(batch, timing)
        d_extra = [self.upload(np.asarray(b, dtype=np.float32), timing) for b in buffers]
        d_out = self.empty(batch.nbytes)
        self.launch(kernel, batch.shape, local_size,
                    [d_in, d_out, *d_extra, *scalars, np.int32(w), np.int32(h)], timing)
        out = self.download(d_out, batch.shape, timing)
        return (out[0] if np.ndim(image) == 2 else out), timing

    def run_two_pass(self, path, first, second, image, buffers=(), scalars=(),
                     local_size=None, options=()):
        """Run two kernels back to back (e.g. separable row then column pass).

        Both kernels use the standard convention; the first writes an intermediate buffer
        that stays on the GPU and becomes the second's input. Returns (output, Timing).
        """
        batch = as_batch(image)
        n, h, w = batch.shape
        timing = Timing()
        k1, k2 = self.kernel(path, first, options), self.kernel(path, second, options)
        d_in = self.upload(batch, timing)
        d_extra = [self.upload(np.asarray(b, dtype=np.float32), timing) for b in buffers]
        d_tmp, d_out = self.empty(batch.nbytes), self.empty(batch.nbytes)
        tail = [*d_extra, *scalars, np.int32(w), np.int32(h)]
        self.launch(k1, batch.shape, local_size, [d_in, d_tmp, *tail], timing)
        self.launch(k2, batch.shape, local_size, [d_tmp, d_out, *tail], timing)
        out = self.download(d_out, batch.shape, timing)
        return (out[0] if np.ndim(image) == 2 else out), timing


if __name__ == "__main__":
    # Smoke test: copy kernel on a synthetic batch, checks the round trip and the timing.
    import sys

    sys.path.insert(0, str(REPO / "src"))
    from synthetic import make_batch

    runner = KernelRunner()
    print(f"Device: {runner.device.name}")
    batch = make_batch(8, 400)
    out, t = runner.run("kernels/copy.cl", "copy", batch, local_size=(16, 16))
    err = float(np.max(np.abs(out - batch)))
    print(f"copy {batch.shape}: max abs error {err:.1e}, "
          + ", ".join(f"{k} {v:.3f}" for k, v in t.as_dict().items()))
    assert err == 0.0
    print("run_kernel: OK")
