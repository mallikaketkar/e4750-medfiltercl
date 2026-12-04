// Naive 2D Gaussian: one work-item per output pixel, weights read from global memory.
//
// Baseline for every optimized variant. Each work-item reads its full (2R+1)^2 window
// straight from global memory, so neighbouring work-items re-read the same pixels; the
// constant, tiled and separable variants remove that redundancy in different ways.
//
// Layout: a batch of N slices, each W x H, stored slice after slice; work-item (x, y, k)
// writes pixel (x, y) of slice k. Borders clamp to the nearest edge pixel, which matches
// scipy.ndimage.convolve(..., mode="nearest").
//
// Arguments follow the src/run_kernel.py convention: in, out, extra buffers, scalars, W, H.
__kernel void gauss_naive(__global const float* in,
                          __global float* out,
                          __global const float* w,   // (2R+1) x (2R+1), row-major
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
        const int yy = clamp(y + dy, 0, H - 1);
        for (int dx = -R; dx <= R; dx++) {
            const int xx = clamp(x + dx, 0, W - 1);
            sum += in[slice + yy * W + xx] * w[(dy + R) * side + (dx + R)];
        }
    }
    out[slice + y * W + x] = sum;
}
