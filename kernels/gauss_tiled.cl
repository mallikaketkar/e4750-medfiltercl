// Tiled Gaussian: each work-group loads its tile plus an R-pixel halo into local memory once.
//
// A work-group of LX x LY work-items needs an (LX + 2R) x (LY + 2R) block of input. The
// work-items copy that block cooperatively from global into __local memory, wait at a
// barrier, then each computes its pixel from local memory. Without tiling each input pixel
// is read up to (2R+1)^2 times from global memory (225 times for a 15 x 15 filter); with
// it, about once per work-group plus the halo. Weights stay in __constant memory, as in
// gauss_const, so the speedup over gauss_const is the effect of tiling alone.
//
// The tile is a __local argument sized by the host, so any work-group size and radius work
// without recompiling: (LX + 2R) * (LY + 2R) floats, see filters.tile_bytes(). The
// work-group size must therefore be given explicitly.
//
// Work-items outside the image (from the rounded-up global size) must still help load the
// tile and reach the barrier, so the out-of-range check comes AFTER the barrier.
__kernel void gauss_tiled(__global const float* in,
                          __global float* out,
                          __constant float* w,  // (2R+1) x (2R+1), row-major
                          __local float* tile,  // (LX + 2R) * (LY + 2R) floats
                          const int R,
                          const int W,
                          const int H) {
    const int lx = get_local_id(0), ly = get_local_id(1);
    const int LX = get_local_size(0), LY = get_local_size(1);
    const int TW = LX + 2 * R, TH = LY + 2 * R;       // tile size including the halo
    const int x0 = get_group_id(0) * LX - R;          // image x of tile column 0
    const int y0 = get_group_id(1) * LY - R;          // image y of tile row 0
    const int k = get_global_id(2);
    const size_t slice = (size_t)k * W * H;

    // Step 1 - cooperative load: work-item (lx, ly) copies tile pixels (lx, ly),
    // (lx + LX, ly), (lx, ly + LY), ... until the tile is full. Clamped coordinates make
    // the halo at the image border repeat the edge pixel, as in the other kernels.
    for (int ty = ly; ty < TH; ty += LY) {
        const int yy = clamp(y0 + ty, 0, H - 1);
        for (int tx = lx; tx < TW; tx += LX) {
            const int xx = clamp(x0 + tx, 0, W - 1);
            tile[ty * TW + tx] = in[slice + yy * W + xx];
        }
    }

    // Step 2 - wait until the whole tile is loaded.
    barrier(CLK_LOCAL_MEM_FENCE);

    // Step 3 - padding work-items past the image edge stop here (after the barrier).
    const int x = get_global_id(0), y = get_global_id(1);
    if (x >= W || y >= H) return;

    // Step 4 - this pixel sits at tile (lx + R, ly + R), so its window starts at (lx, ly).
    const int side = 2 * R + 1;
    float sum = 0.0f;
    for (int j = 0; j < side; j++) {
        for (int i = 0; i < side; i++) {
            sum += tile[(ly + j) * TW + (lx + i)] * w[j * side + i];
        }
    }
    out[slice + y * W + x] = sum;
}
