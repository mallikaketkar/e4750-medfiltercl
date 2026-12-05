// Bilateral filter: edge-preserving denoising, built three ways for the precision test.
//
// For each pixel p and each neighbour q in the (2R+1) x (2R+1) window:
//     w = exp(-(dx^2 + dy^2) / (2 sigma_s^2) - (I_q - I_p)^2 / (2 sigma_r^2))
//     out_p = sum(w * I_q) / sum(w)
// The first term is the usual Gaussian falloff with distance; the second gives little
// weight to neighbours with a very different intensity, so edges are not blurred across.
// Because the weights depend on the pixel values, the filter is NOT separable, and it costs
// one exponential per neighbour: (2R+1)^2 per pixel. That is what native_exp targets.
//
// The two factors are combined into a single exp (exp(a) * exp(b) = exp(a + b)) so there
// is exactly one exponential per neighbour in every build.
//
// Build options (passed through KernelRunner.run(..., options=...)):
//     (none)                   exp()        full precision, the reference build
//     -DUSE_NATIVE_EXP         native_exp() hardware approximation, accuracy is
//                                           implementation-defined
//     -cl-fast-relaxed-math    exp()        lets the compiler relax all float maths
//
// Borders clamp to the nearest edge pixel, matching cpu_baselines.bilateral.
// Arguments follow the src/run_kernel.py convention: in, out, scalars, W, H.

// Pick the exponential at compile time: the host adds -DUSE_NATIVE_EXP to get native_exp,
// so the same source file gives both builds and nothing else differs between them.
#ifdef USE_NATIVE_EXP
#define EXP native_exp
#else
#define EXP exp
#endif

__kernel void bilateral(__global const float* in,
                        __global float* out,
                        const int R,           // filter radius: window is (2R+1) x (2R+1)
                        const float sigma_s,   // spatial sigma, in pixels
                        const float sigma_r,   // range sigma, in intensity units (0-1 scale)
                        const int W,
                        const int H) {
    // Which pixel this work-item computes: column x, row y, slice k.
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    const int k = get_global_id(2);
    if (x >= W || y >= H) return;  // skip the padding work-items past the image edge

    const size_t slice = (size_t)k * W * H;  // index of the first pixel of slice k
    // Precompute 1 / (2 sigma^2) once, so the inner loop only multiplies.
    const float inv_s = 1.0f / (2.0f * sigma_s * sigma_s);
    const float inv_r = 1.0f / (2.0f * sigma_r * sigma_r);
    const float c = in[slice + y * W + x];  // intensity of the centre pixel p

    float num = 0.0f;  // sum of w * I_q
    float den = 0.0f;  // sum of w (to normalize the weights)
    for (int dy = -R; dy <= R; dy++) {
        const int yy = clamp(y + dy, 0, H - 1);  // clamp to the image (repeat edge row)
        for (int dx = -R; dx <= R; dx++) {
            const int xx = clamp(x + dx, 0, W - 1);  // clamp to the image (repeat edge col)
            const float q = in[slice + yy * W + xx];  // neighbour intensity I_q
            const float d = q - c;                    // intensity difference I_q - I_p
            // One exponential per neighbour: spatial term + range term in a single exp.
            const float w = EXP(-(float)(dx * dx + dy * dy) * inv_s - d * d * inv_r);
            num += w * q;
            den += w;
        }
    }
    // Normalized weighted average. den is never 0: the centre pixel itself (dx = dy = 0,
    // d = 0) always contributes w = exp(0) = 1.
    out[slice + y * W + x] = num / den;
}
