// Tiled Sobel: each work-group loads its tile plus a 1-pixel halo into local memory once.
//
// A work-group of LX x LY work-items needs an (LX + 2) x (LY + 2) block of input (the halo
// is the radius R = 1 border). The work-items copy that block cooperatively from global
// into __local memory, wait at a barrier, then each computes its pixel from local memory.
// Without tiling, each input pixel is read up to 9 times from global memory; with it, about
// once per work-group (plus the halo). Weights stay in __constant memory, as in sobel_const.
//
// The tile is a __local argument sized by the host, so any work-group size works without
// recompiling: (LX + 2) * (LY + 2) floats, see filters.sobel_tile_bytes(). The work-group
// size must therefore be given explicitly (local_size=None is not allowed).
//
// Work-items outside the image (from the rounded-up global size) must still take part in
// the load and reach the barrier, so the out-of-range check comes AFTER the barrier.
// Returning before a barrier that other work-items reach is undefined behaviour.
__kernel void sobel_tiled(__global const float* in,
                          __global float* out,
                          __constant float* wx,  // 3 x 3, row-major [dy][dx]
                          __constant float* wy,  // 3 x 3, row-major [dy][dx]
                          __local float* tile,   // (LX + 2) * (LY + 2) floats
                          const int W,
                          const int H) {
    // Position of this work-item inside its work-group, and the work-group's size.
    const int lx = get_local_id(0), ly = get_local_id(1);
    const int LX = get_local_size(0), LY = get_local_size(1);
    const int TW = LX + 2, TH = LY + 2;              // tile size including the halo
    // Image coordinates of the tile's top-left pixel: the group's first pixel, minus the
    // 1-pixel halo on the left and top.
    const int x0 = get_group_id(0) * LX - 1;         // image x of tile column 0
    const int y0 = get_group_id(1) * LY - 1;         // image y of tile row 0
    const int k = get_global_id(2);                  // slice number
    const size_t slice = (size_t)k * W * H;         // index of the first pixel of slice k

    // Step 1 - cooperative load. The tile has more pixels than the group has work-items,
    // so work-item (lx, ly) copies tile pixels (lx, ly), (lx + LX, ly), (lx, ly + LY), ...
    // until the whole tile is filled. Coordinates are clamped so the halo at the image
    // border repeats the edge pixel, as in the other kernels.
    for (int ty = ly; ty < TH; ty += LY) {
        const int yy = clamp(y0 + ty, 0, H - 1);
        for (int tx = lx; tx < TW; tx += LX) {
            const int xx = clamp(x0 + tx, 0, W - 1);
            tile[ty * TW + tx] = in[slice + yy * W + xx];
        }
    }

    // Step 2 - wait until every work-item in the group has finished loading, so no one
    // reads a tile pixel that has not been written yet.
    barrier(CLK_LOCAL_MEM_FENCE);

    // Step 3 - padding work-items past the image edge stop here (after the barrier).
    const int x = get_global_id(0), y = get_global_id(1);
    if (x >= W || y >= H) return;

    // Step 4 - compute the 3x3 Sobel sums from local memory. This pixel sits at tile
    // position (lx + 1, ly + 1), so its 3x3 window starts at tile (lx, ly).
    float gx = 0.0f, gy = 0.0f;
    for (int j = 0; j < 3; j++) {         // window row
        for (int i = 0; i < 3; i++) {     // window column
            const float p = tile[(ly + j) * TW + (lx + i)];  // fast local-memory read
            gx += p * wx[j * 3 + i];
            gy += p * wy[j * 3 + i];
        }
    }
    // Edge strength: length of the gradient vector (gx, gy).
    out[slice + y * W + x] = sqrt(gx * gx + gy * gy);
}
