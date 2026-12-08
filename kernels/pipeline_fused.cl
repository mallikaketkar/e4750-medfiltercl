// Fused pipeline: Gaussian blur then Sobel edge strength in ONE kernel launch.
//
// The unfused pipeline runs two (or, with the separable Gaussian, three) kernels and keeps
// the blurred image in a global-memory buffer between them: the Gaussian writes every
// blurred pixel to global memory and the Sobel reads each one back up to 9 times. Fusing
// removes that round trip and the extra launches. Each work-group:
//
//   1. loads its input tile into local memory: the LX x LY block plus a halo of R + 1
//      pixels (R for the Gaussian window, +1 for the Sobel window around it),
//   2. blurs the (LX + 2) x (LY + 2) block the Sobel needs into a second local tile,
//   3. runs the 3 x 3 Sobel from that blurred tile and writes only the edge map.
//
// The blurred halo pixels (the ring outside the LX x LY block) are computed by more than
// one work-group: that duplicated work is the price of fusion, and it grows with R.
//
// Borders: the unfused Sobel reads the blurred image at clamped coordinates, so a blurred
// tile pixel outside the image must equal the blurred value AT THE CLAMPED coordinate,
// not a blur of clamped inputs at the outside position. Step 2 clamps the coordinate first
// for exactly that reason, and the result then matches the unfused pipeline and
// cpu.sobel(cpu.gaussian(x, R)) within float rounding.
//
// Local memory is passed in by the host (sizes in pipeline.fused_tile_bytes):
//   in_tile:   (LX + 2R + 2) * (LY + 2R + 2) floats
//   blur_tile: (LX + 2) * (LY + 2) floats
// As in the other tiled kernels, out-of-range work-items return only after the barriers.
__kernel void pipeline_fused(__global const float* in,
                             __global float* out,
                             __constant float* w,    // (2R+1) x (2R+1) Gaussian, row-major
                             __constant float* wx,   // 3 x 3 Sobel x, row-major [dy][dx]
                             __constant float* wy,   // 3 x 3 Sobel y, row-major [dy][dx]
                             __local float* in_tile,
                             __local float* blur_tile,
                             const int R,
                             const int W,
                             const int H) {
    const int lx = get_local_id(0), ly = get_local_id(1);
    const int LX = get_local_size(0), LY = get_local_size(1);
    const int k = get_global_id(2);
    const size_t slice = (size_t)k * W * H;

    // Blurred tile: image coords bx0 .. bx0 + BW - 1 (the block plus a 1-pixel halo).
    const int BW = LX + 2, BH = LY + 2;
    const int bx0 = get_group_id(0) * LX - 1;
    const int by0 = get_group_id(1) * LY - 1;
    // Input tile: the blurred tile plus R more on every side.
    const int IW = BW + 2 * R, IH = BH + 2 * R;
    const int ix0 = bx0 - R, iy0 = by0 - R;

    // Step 1 - cooperative load of the input tile (clamped at the image border).
    for (int ty = ly; ty < IH; ty += LY) {
        const int yy = clamp(iy0 + ty, 0, H - 1);
        for (int tx = lx; tx < IW; tx += LX) {
            const int xx = clamp(ix0 + tx, 0, W - 1);
            in_tile[ty * IW + tx] = in[slice + yy * W + xx];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Step 2 - blur every pixel of the blurred tile from local memory. The coordinate is
    // clamped first (see Borders above); its window then lies inside the input tile.
    const int side = 2 * R + 1;
    for (int ty = ly; ty < BH; ty += LY) {
        const int cy = clamp(by0 + ty, 0, H - 1);
        for (int tx = lx; tx < BW; tx += LX) {
            const int cx = clamp(bx0 + tx, 0, W - 1);
            float sum = 0.0f;
            for (int j = 0; j < side; j++) {
                const int row = (cy - R + j - iy0) * IW;
                for (int i = 0; i < side; i++) {
                    sum += in_tile[row + (cx - R + i - ix0)] * w[j * side + i];
                }
            }
            blur_tile[ty * BW + tx] = sum;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Step 3 - Sobel from the blurred tile. Padding work-items stop here, after both barriers.
    const int x = get_global_id(0), y = get_global_id(1);
    if (x >= W || y >= H) return;
    float gx = 0.0f, gy = 0.0f;
    for (int j = 0; j < 3; j++) {
        for (int i = 0; i < 3; i++) {
            const float p = blur_tile[(ly + j) * BW + (lx + i)];
            gx += p * wx[j * 3 + i];
            gy += p * wy[j * 3 + i];
        }
    }
    out[slice + y * W + x] = sqrt(gx * gx + gy * gy);
}
