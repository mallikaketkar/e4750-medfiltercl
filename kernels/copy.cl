// Identity filter: smoke test for src/run_kernel.py (standard kernel convention).
__kernel void copy(__global const float* in, __global float* out, int W, int H) {
    int x = get_global_id(0), y = get_global_id(1), k = get_global_id(2);
    if (x >= W || y >= H) return;
    size_t i = ((size_t)k * H + y) * W + x;
    out[i] = in[i];
}
