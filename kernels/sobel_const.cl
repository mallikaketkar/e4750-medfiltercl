// Constant-memory Sobel: same as sobel_naive.cl, but the weights live in __constant memory.
//
// Every work-item reads the same 18 weights in the same order, which is the access pattern
// constant memory is built for (one cached read broadcast to the whole wavefront/warp).
// The image is still read from global memory, so any speedup over naive comes from the
// weights alone. For a 3x3 filter that may be small; that is itself a result to report.
//
// The host side is identical to the naive kernel: the weights are passed as ordinary
// buffers, and declaring them __constant here is the only change.
__kernel void sobel_const(__global const float* in,
                          __global float* out,
                          __constant float* wx,  // 3 x 3, row-major [dy][dx]; constant memory
                          __constant float* wy,  // 3 x 3, row-major [dy][dx]; constant memory
                          const int W,
                          const int H) {
    // Which pixel this work-item computes: column x, row y, slice k.
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    const int k = get_global_id(2);
    if (x >= W || y >= H) return;  // skip the padding work-items past the image edge

    const size_t slice = (size_t)k * W * H;  // index of the first pixel of slice k
    float gx = 0.0f, gy = 0.0f;              // running sums for the two gradients

    // Visit the 3x3 neighbourhood, exactly as in the naive kernel.
    for (int dy = -1; dy <= 1; dy++) {
        const int yy = clamp(y + dy, 0, H - 1);  // clamp to the image (repeat edge row)
        for (int dx = -1; dx <= 1; dx++) {
            const int xx = clamp(x + dx, 0, W - 1);  // clamp to the image (repeat edge col)
            const float p = in[slice + yy * W + xx];  // neighbour pixel, still from global
            const int i = (dy + 1) * 3 + (dx + 1);    // matching position in the 3x3 weights
            gx += p * wx[i];  // the only difference from naive: these reads hit the
            gy += p * wy[i];  // cached constant memory instead of global memory
        }
    }
    // Edge strength: length of the gradient vector (gx, gy).
    out[slice + y * W + x] = sqrt(gx * gx + gy * gy);
}
