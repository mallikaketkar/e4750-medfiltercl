// Naive Sobel edge detection: one work-item per output pixel, weights read from global memory.
//
// Baseline for the Sobel variants, built like gauss_naive.cl: each work-item reads its 3x3
// window straight from global memory, and the two 3x3 Sobel weight arrays (gx, gy) are
// ordinary __global buffers. Output is the gradient magnitude sqrt(gx^2 + gy^2).
//
// Layout: a batch of N slices, each W x H, stored slice after slice; work-item (x, y, k)
// writes pixel (x, y) of slice k. Borders clamp to the nearest edge pixel, which matches
// scipy.ndimage.sobel(..., mode="nearest") in src/cpu_baselines.py.
//
// Arguments follow the src/run_kernel.py convention: in, out, extra buffers, scalars, W, H.
__kernel void sobel_naive(__global const float* in,
                          __global float* out,
                          __global const float* wx,  // 3 x 3, row-major [dy][dx]
                          __global const float* wy,  // 3 x 3, row-major [dy][dx]
                          const int W,
                          const int H) {
    // Which pixel this work-item computes: column x, row y, slice k.
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    const int k = get_global_id(2);
    if (x >= W || y >= H) return;  // global size is rounded up to the work-group size

    const size_t slice = (size_t)k * W * H;  // index of the first pixel of slice k
    float gx = 0.0f, gy = 0.0f;              // running sums for the two gradients

    // Visit the 3x3 neighbourhood: offsets dy, dx in {-1, 0, 1}.
    for (int dy = -1; dy <= 1; dy++) {
        const int yy = clamp(y + dy, 0, H - 1);  // stay inside the image (repeat edge row)
        for (int dx = -1; dx <= 1; dx++) {
            const int xx = clamp(x + dx, 0, W - 1);  // stay inside the image (repeat edge col)
            const float p = in[slice + yy * W + xx];  // neighbour pixel, from global memory
            const int i = (dy + 1) * 3 + (dx + 1);    // matching position in the 3x3 weights
            gx += p * wx[i];  // weights are also read from global memory here
            gy += p * wy[i];
        }
    }
    // Edge strength: length of the gradient vector (gx, gy).
    out[slice + y * W + x] = sqrt(gx * gx + gy * gy);
}
