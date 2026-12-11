// Tiled bilateral filter: each work-group loads its tile plus an R-pixel halo into local
// memory once, then every work-item filters its pixel from local memory.
//
// Same maths as bilateral.cl (one exp per neighbour, clamped borders, same three builds via
// -DUSE_NATIVE_EXP / -cl-fast-relaxed-math), so the speedup over bilateral.cl is the effect
// of tiling alone. The bilateral filter reads (2R+1)^2 neighbours per pixel, like the
// Gaussian, so neighbouring work-items read heavily overlapping windows from global memory:
// up to 225 reads of each input pixel for a 15 x 15 filter. With tiling each input pixel is
// read from global memory about once per work-group (plus the halo).
//
// Unlike the Gaussian, the bilateral also spends a lot of time on the exponentials, which
// tiling does not change, so the gain may be smaller than for the tiled Gaussian.
//
// The tile is a __local argument sized by the host, so any work-group size and radius work
// without recompiling: (LX + 2R) * (LY + 2R) floats, see filters.sobel_tile_bytes(). The
// work-group size must therefore be given explicitly.
//
// Work-items outside the image (from the rounded-up global size) must still help load the
// tile and reach the barrier, so the out-of-range check comes AFTER the barrier.

// Pick the exponential at compile time, exactly as in bilateral.cl.
#ifdef USE_NATIVE_EXP
#define EXP native_exp
#else
#define EXP exp
#endif

__kernel void bilateral_tiled(__global const float* in,
                              __global float* out,
                              __local float* tile,   // (LX + 2R) * (LY + 2R) floats
                              const int R,           // filter radius: window is (2R+1)^2
                              const float sigma_s,   // spatial sigma in pixels
                              const float sigma_r,   // range sigma in intensity units (0-1)
                              const int W,
                              const int H) {
    // position of this work-item inside its work-group and the work-group's size
    const int lx = get_local_id(0), ly = get_local_id(1);
    const int LX = get_local_size(0), LY = get_local_size(1);
    const int TW = LX + 2 * R, TH = LY + 2 * R;   // tile size including the halo
    // image coordinates of the tile's top-left pixel: the group's first pixel minus the
    // R-pixel halo on the left and top
    const int x0 = get_group_id(0) * LX - R;
    const int y0 = get_group_id(1) * LY - R;
    const int k = get_global_id(2);               // slice number
    const size_t slice = (size_t)k * W * H;      // index of the first pixel of slice k

    // step 1 - cooperative load. the tile has more pixels than the group has work-items
    // so work-item (lx, ly) copies tile pixels (lx, ly), (lx + LX, ly), (lx, ly + LY), ... until the tile is full
    // clamped coordinates make the halo at the image border repeat the edge pixel as in bilateral.cl.
    for (int ty = ly; ty < TH; ty += LY) {
        const int yy = clamp(y0 + ty, 0, H - 1);
        for (int tx = lx; tx < TW; tx += LX) {
            const int xx = clamp(x0 + tx, 0, W - 1);
            tile[ty * TW + tx] = in[slice + yy * W + xx];
        }
    }

    // step 2 - wait until every work-item has finished loading 
    // so no one reads a tile pixel that has not been written yet
    barrier(CLK_LOCAL_MEM_FENCE);

    // step 3 - padding work-items past the image edge stop here after the barrier
    const int x = get_global_id(0), y = get_global_id(1);
    if (x >= W || y >= H) return;

    // step 4 - filter from local memory
    // this pixel is at tile (lx + R, ly + R)
    const float inv_s = 1.0f / (2.0f * sigma_s * sigma_s);  // 1 / (2 sigma_s^2)
    const float inv_r = 1.0f / (2.0f * sigma_r * sigma_r);  // 1 / (2 sigma_r^2)
    const float c = tile[(ly + R) * TW + (lx + R)];         // center pixel intensity I_p

    float num = 0.0f;  // sum of w * I_q
    float den = 0.0f;  // sum of w
    for (int dy = -R; dy <= R; dy++) {
        const int row = (ly + R + dy) * TW;  // start of this neighbour row in the tile
        for (int dx = -R; dx <= R; dx++) {
            const float q = tile[row + (lx + R + dx)];  // neighbour I_q fast local read
            const float d = q - c;                       // intensity difference
            // 1 exponential per neighbour: spatial term + range term in a single exp
            const float w = EXP(-(float)(dx * dx + dy * dy) * inv_s - d * d * inv_r);
            num += w * q;
            den += w;
        }
    }
    // normalized weighted average
    // den >= 1 because the center pixel has w = exp(0) = 1
    out[slice + y * W + x] = num / den;
}
