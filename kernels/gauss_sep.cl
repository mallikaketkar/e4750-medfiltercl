// Separable Gaussian: a row pass, then a column pass, each with the 1D weights.
//
// The 2D Gaussian is the outer product of a 1D Gaussian with itself (weights.gaussian_2d),
// so blurring every row and then every column gives the same result as the 2D filter. Each
// pixel then costs 2 * (2R+1) multiply-adds instead of (2R+1)^2: 30 instead of 225 for a
// 15 x 15 filter. The cost is a second launch and an intermediate image, which stays on the
// GPU (KernelRunner.run_two_pass), so nothing extra crosses the PCIe bus.
//
// Clamping x and y separately is the same as clamping the 2D window, so the borders match
// scipy.ndimage.convolve(..., mode="nearest") with the 2D weights.
// Weights are in __constant memory (2R + 1 floats), as in gauss_const.

// Pass 1: blur along x (each row).
__kernel void gauss_sep_row(__global const float* in,
                            __global float* out,
                            __constant float* w,  // 2R + 1 weights
                            const int R,
                            const int W,
                            const int H) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    const int k = get_global_id(2);
    if (x >= W || y >= H) return;

    const size_t row = (size_t)k * W * H + (size_t)y * W;  // first pixel of this row
    float sum = 0.0f;
    for (int d = -R; d <= R; d++) {
        sum += in[row + clamp(x + d, 0, W - 1)] * w[d + R];
    }
    out[row + x] = sum;
}

// Pass 2: blur along y (each column) of pass 1's output.
__kernel void gauss_sep_col(__global const float* in,
                            __global float* out,
                            __constant float* w,  // 2R + 1 weights
                            const int R,
                            const int W,
                            const int H) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    const int k = get_global_id(2);
    if (x >= W || y >= H) return;

    const size_t slice = (size_t)k * W * H;
    float sum = 0.0f;
    for (int d = -R; d <= R; d++) {
        sum += in[slice + (size_t)clamp(y + d, 0, H - 1) * W + x] * w[d + R];
    }
    out[slice + (size_t)y * W + x] = sum;
}
