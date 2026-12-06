// Constant-memory Gaussian: same as gauss_naive.cl, but the weights live in __constant memory.
//
// Every work-item reads the same (2R+1)^2 weights in the same order, the access pattern
// constant memory is built for: one cached read is broadcast to the whole warp. The image
// is still read from global memory, so any speedup over naive comes from the weights alone.
// The 15 x 15 filter is 225 floats (900 B), far below the T4's 64 KiB of constant memory.
//
// The host call is identical to the naive kernel: the weights are passed as an ordinary
// buffer, and declaring them __constant here is the only change.
__kernel void gauss_const(__global const float* in,
                          __global float* out,
                          __constant float* w,  // (2R+1) x (2R+1), row-major; constant memory
                          const int R,
                          const int W,
                          const int H) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    const int k = get_global_id(2);
    if (x >= W || y >= H) return;  // global size is rounded up to the work-group size

    const size_t slice = (size_t)k * W * H;
    const int side = 2 * R + 1;
    float sum = 0.0f;
    for (int dy = -R; dy <= R; dy++) {
        const int yy = clamp(y + dy, 0, H - 1);  // repeat the edge row outside the image
        for (int dx = -R; dx <= R; dx++) {
            const int xx = clamp(x + dx, 0, W - 1);
            sum += in[slice + yy * W + xx] * w[(dy + R) * side + (dx + R)];
        }
    }
    out[slice + y * W + x] = sum;
}
