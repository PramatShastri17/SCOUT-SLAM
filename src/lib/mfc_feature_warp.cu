#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <vector>

// Forward rotation by quaternion (qx, qy, qz, qw), matching actSO3 in mfc_warping.cu
static __device__ __forceinline__ void warp_actSO3(const float *q, const float *X, float *Y) {
    float uv[3];
    uv[0] = 2.0f * (q[1] * X[2] - q[2] * X[1]);
    uv[1] = 2.0f * (q[2] * X[0] - q[0] * X[2]);
    uv[2] = 2.0f * (q[0] * X[1] - q[1] * X[0]);

    Y[0] = X[0] + q[3] * uv[0] + (q[1] * uv[2] - q[2] * uv[1]);
    Y[1] = X[1] + q[3] * uv[1] + (q[2] * uv[0] - q[0] * uv[2]);
    Y[2] = X[2] + q[3] * uv[2] + (q[0] * uv[1] - q[1] * uv[0]);
}

// Rigid transformation: Y = R(q) * X + t
static __device__ __forceinline__ void warp_actSE3(const float *t, const float *q, const float *X, float *Y) {
    warp_actSO3(q, X, Y);
    Y[0] += t[0];
    Y[1] += t[1];
    Y[2] += t[2];
}

// CUDA Kernel that fuses Bilinear Interpolation, Cosine Similarity, and SCE Thresholding
template <typename scalar_t>
__global__ void sce_feature_warp_kernel(
    const torch::PackedTensorAccessor32<scalar_t,4,torch::RestrictPtrTraits> feats_ii,
    const torch::PackedTensorAccessor32<scalar_t,4,torch::RestrictPtrTraits> feats_jj,
    const torch::PackedTensorAccessor32<float,4,torch::RestrictPtrTraits> grid,
    const torch::PackedTensorAccessor32<bool,3,torch::RestrictPtrTraits> geom_valid,
    torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> sce_f)
{
    // Global pixel coordinates
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    int h = blockIdx.y * blockDim.y + threadIdx.y;
    int e = blockIdx.z * blockDim.z + threadIdx.z;

    int E = sce_f.size(0);
    int H = sce_f.size(1);
    int W = sce_f.size(2);
    int C = feats_ii.size(1); // 384 channels for DINO

    // Bounds check
    if (e >= E || h >= H || w >= W) return;

    // Geometric validity gate (if point is invalid geometrically, SCE = 0)
    if (!geom_valid[e][h][w]) {
        sce_f[e][h][w] = 0.0f;
        return;
    }

    // Read normalized grid coordinates [-1, 1]
    float nx = grid[e][h][w][0];
    float ny = grid[e][h][w][1];

    // Denormalize to pixel coordinates [0, W-1] (Matches align_corners=True)
    float px = (nx + 1.0f) * (W - 1.0f) * 0.5f;
    float py = (ny + 1.0f) * (H - 1.0f) * 0.5f;

    // Bilinear interpolation corners
    int x0 = (int)floorf(px);
    int y0 = (int)floorf(py);
    int x1 = x0 + 1;
    int y1 = y0 + 1;

    // Bilinear interpolation weights
    float dx = px - (float)x0;
    float dy = py - (float)y0;
    float wx0y0 = (1.0f - dx) * (1.0f - dy);
    float wx1y0 = dx * (1.0f - dy);
    float wx0y1 = (1.0f - dx) * dy;
    float wx1y1 = dx * dy;

    // Boundary checks (padding_mode='zeros')
    bool p00_valid = (x0 >= 0 && x0 < W && y0 >= 0 && y0 < H);
    bool p10_valid = (x1 >= 0 && x1 < W && y0 >= 0 && y0 < H);
    bool p01_valid = (x0 >= 0 && x0 < W && y1 >= 0 && y1 < H);
    bool p11_valid = (x1 >= 0 && x1 < W && y1 >= 0 && y1 < H);

    float dot_product = 0.0f;
    float norm_ii = 0.0f;
    float norm_jj = 0.0f;

    // Loop over the 384 channels (compute normalized cosine similarity on the fly)
    for (int c = 0; c < C; ++c) {
        float val_jj = 0.0f;
        if (p00_valid) val_jj += wx0y0 * static_cast<float>(feats_jj[e][c][y0][x0]);
        if (p10_valid) val_jj += wx1y0 * static_cast<float>(feats_jj[e][c][y0][x1]);
        if (p01_valid) val_jj += wx0y1 * static_cast<float>(feats_jj[e][c][y1][x0]);
        if (p11_valid) val_jj += wx1y1 * static_cast<float>(feats_jj[e][c][y1][x1]);

        float val_ii = static_cast<float>(feats_ii[e][c][h][w]);

        dot_product += val_ii * val_jj;
        norm_ii += val_ii * val_ii;
        norm_jj += val_jj * val_jj;
    }

    float denom = sqrtf(norm_ii * norm_jj);
    dot_product = (denom > 1e-6f) ? (dot_product / denom) : 0.0f;

    // Post-processing constraints matching Python exactly
    if (dot_product < 0.0f) dot_product = 0.0f;
    if (dot_product > 1.0f) dot_product = 1.0f;

    // Hard threshold (zero out low-confidence matches)
    if (dot_product < 0.50f) dot_product = 0.0f;

    // Calculate final Semantic Consistency Error (SCE)
    sce_f[e][h][w] = 1.0f - dot_product;
}

// C++ Binding function
torch::Tensor sce_feature_warp_cuda(
    torch::Tensor feats_ii,
    torch::Tensor feats_jj,
    torch::Tensor grid,
    torch::Tensor geom_valid)
{
    feats_ii = feats_ii.contiguous();
    if (feats_jj.scalar_type() != feats_ii.scalar_type()) {
        feats_jj = feats_jj.to(feats_ii.scalar_type());
    }
    feats_jj = feats_jj.contiguous();
    grid = grid.to(feats_ii.device(), torch::kFloat32).contiguous();
    geom_valid = geom_valid.to(feats_ii.device(), torch::kBool).contiguous();

    int E = grid.size(0);
    int H = grid.size(1);
    int W = grid.size(2);

    auto sce_f = torch::zeros({E, H, W}, grid.options());
    if (E == 0 || H == 0 || W == 0) {
        return sce_f;
    }

    dim3 blocks((W + 15) / 16, (H + 15) / 16, E);
    dim3 threads(16, 16, 1);

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(feats_ii.scalar_type(), "sce_feature_warp_cuda", ([&] {
        sce_feature_warp_kernel<scalar_t><<<blocks, threads>>>(
            feats_ii.packed_accessor32<scalar_t,4,torch::RestrictPtrTraits>(),
            feats_jj.packed_accessor32<scalar_t,4,torch::RestrictPtrTraits>(),
            grid.packed_accessor32<float,4,torch::RestrictPtrTraits>(),
            geom_valid.packed_accessor32<bool,3,torch::RestrictPtrTraits>(),
            sce_f.packed_accessor32<float,3,torch::RestrictPtrTraits>()
        );
    }));

    return sce_f;
}

// Fully fused indexed SCE kernel: indexes shared keyframe bank [N_kf, C, H_s, W_s] directly via (ii, jj)
// without expanding [E, C, H_s, W_s] in VRAM.
template <typename scalar_t>
__global__ void sce_indexed_warp_kernel(
    const torch::PackedTensorAccessor32<scalar_t,4,torch::RestrictPtrTraits> feats,
    const torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> disps,
    const torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> Gij,
    const torch::PackedTensorAccessor32<float,1,torch::RestrictPtrTraits> intr,
    const torch::PackedTensorAccessor32<int64_t,1,torch::RestrictPtrTraits> ii,
    const torch::PackedTensorAccessor32<int64_t,1,torch::RestrictPtrTraits> jj,
    torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> sce_f,
    torch::PackedTensorAccessor32<bool,3,torch::RestrictPtrTraits> geom_valid)
{
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    int h = blockIdx.y * blockDim.y + threadIdx.y;
    int e = blockIdx.z * blockDim.z + threadIdx.z;

    int E = sce_f.size(0);
    int H = sce_f.size(1);
    int W = sce_f.size(2);
    if (e >= E || h >= H || w >= W) return;

    int N_kf = feats.size(0);
    int C = feats.size(1);

    int64_t src_idx = ii[e];
    int64_t tgt_idx = jj[e];
    if (src_idx < 0 || src_idx >= N_kf || tgt_idx < 0 || tgt_idx >= N_kf) {
        sce_f[e][h][w] = 0.0f;
        geom_valid[e][h][w] = false;
        return;
    }

    float d_inv = disps[src_idx][h][w];
    if (!(d_inv > 1e-5f)) {
        sce_f[e][h][w] = 0.0f;
        geom_valid[e][h][w] = false;
        return;
    }

    float fx = intr[0];
    float fy = intr[1];
    float cx = intr[2];
    float cy = intr[3];

    // 1. Lift source pixel (w, h) to 3D in source camera frame
    float z = 1.0f / d_inv;
    float X0[3];
    X0[0] = ((float)w - cx) / fx * z;
    X0[1] = ((float)h - cy) / fy * z;
    X0[2] = z;

    // 2. Transform by Gij[e] (tx, ty, tz, qx, qy, qz, qw): X1 = R(q) * X0 + t
    float t[3] = { Gij[e][0], Gij[e][1], Gij[e][2] };
    float q[4] = { Gij[e][3], Gij[e][4], Gij[e][5], Gij[e][6] };
    float X1[3];
    warp_actSE3(t, q, X0, X1);

    // 3. Check target depth floor >= 0.25m
    if (X1[2] < 0.25f) {
        sce_f[e][h][w] = 0.0f;
        geom_valid[e][h][w] = false;
        return;
    }

    // 4. Project into target frame and check image bounds [0, W-1] x [0, H-1]
    float inv_z1 = 1.0f / X1[2];
    float u1 = (X1[0] * inv_z1) * fx + cx;
    float v1 = (X1[1] * inv_z1) * fy + cy;

    if (!(u1 >= 0.0f && u1 <= (float)(W - 1) && v1 >= 0.0f && v1 <= (float)(H - 1))) {
        sce_f[e][h][w] = 0.0f;
        geom_valid[e][h][w] = false;
        return;
    }

    // 5. Bilinearly sample feats[jj[e]] at (u1, v1) and dot with feats[ii[e]][:, h, w]
    int x0 = (int)floorf(u1);
    int y0 = (int)floorf(v1);
    int x1 = x0 + 1;
    int y1 = y0 + 1;

    float dx = u1 - (float)x0;
    float dy = v1 - (float)y0;
    float wx0y0 = (1.0f - dx) * (1.0f - dy);
    float wx1y0 = dx * (1.0f - dy);
    float wx0y1 = (1.0f - dx) * dy;
    float wx1y1 = dx * dy;

    bool p00_valid = (x0 >= 0 && x0 < W && y0 >= 0 && y0 < H);
    bool p10_valid = (x1 >= 0 && x1 < W && y0 >= 0 && y0 < H);
    bool p01_valid = (x0 >= 0 && x0 < W && y1 >= 0 && y1 < H);
    bool p11_valid = (x1 >= 0 && x1 < W && y1 >= 0 && y1 < H);

    // Asymmetric 3D occlusion gate: if source point projects >20% behind target's local foreground surface,
    // it is occluded in tgt_idx (e.g. static wall behind a moving actor) and should not penalize source.
    if (src_idx != tgt_idx) {
        float d_tgt_max = 0.0f;
        if (p00_valid) d_tgt_max = fmaxf(d_tgt_max, disps[tgt_idx][y0][x0]);
        if (p10_valid) d_tgt_max = fmaxf(d_tgt_max, disps[tgt_idx][y0][x1]);
        if (p01_valid) d_tgt_max = fmaxf(d_tgt_max, disps[tgt_idx][y1][x0]);
        if (p11_valid) d_tgt_max = fmaxf(d_tgt_max, disps[tgt_idx][y1][x1]);
        if (d_tgt_max > 1e-5f && X1[2] > (1.20f / d_tgt_max)) {
            sce_f[e][h][w] = 0.0f;
            geom_valid[e][h][w] = false;
            return;
        }
    }

    float dot_product = 0.0f;
    float norm_ii = 0.0f;
    float norm_jj = 0.0f;
    for (int c = 0; c < C; ++c) {
        float val_jj = 0.0f;
        if (p00_valid) val_jj += wx0y0 * static_cast<float>(feats[tgt_idx][c][y0][x0]);
        if (p10_valid) val_jj += wx1y0 * static_cast<float>(feats[tgt_idx][c][y0][x1]);
        if (p01_valid) val_jj += wx0y1 * static_cast<float>(feats[tgt_idx][c][y1][x0]);
        if (p11_valid) val_jj += wx1y1 * static_cast<float>(feats[tgt_idx][c][y1][x1]);

        float val_ii = static_cast<float>(feats[src_idx][c][h][w]);
        dot_product += val_ii * val_jj;
        norm_ii += val_ii * val_ii;
        norm_jj += val_jj * val_jj;
    }

    float denom = sqrtf(norm_ii * norm_jj);
    dot_product = (denom > 1e-6f) ? (dot_product / denom) : 0.0f;

    if (dot_product < 0.0f) dot_product = 0.0f;
    if (dot_product > 1.0f) dot_product = 1.0f;
    if (dot_product < 0.50f) dot_product = 0.0f;

    sce_f[e][h][w] = 1.0f - dot_product;
    geom_valid[e][h][w] = true;
}

std::vector<torch::Tensor> sce_indexed_warp_cuda(
    torch::Tensor feats,
    torch::Tensor disps,
    torch::Tensor Gij,
    torch::Tensor intr,
    torch::Tensor ii,
    torch::Tensor jj)
{
    TORCH_CHECK(feats.is_cuda(), "feats must be a CUDA tensor");
    TORCH_CHECK(feats.dim() == 4, "feats must have shape [N_kf, C, H_s, W_s]");
    TORCH_CHECK(disps.dim() == 3, "disps must have shape [N_kf, H_s, W_s]");

    auto dev = feats.device();
    feats = feats.contiguous();
    disps = disps.to(dev, torch::kFloat32).contiguous();
    ii = ii.to(dev, torch::kInt64).reshape({-1}).contiguous();
    jj = jj.to(dev, torch::kInt64).reshape({-1}).contiguous();

    int E = ii.size(0);
    int H = feats.size(2);
    int W = feats.size(3);
    TORCH_CHECK(jj.size(0) == E, "ii and jj must have the same length");
    TORCH_CHECK(disps.size(1) == H && disps.size(2) == W, "disps spatial shape must match feats");

    Gij = Gij.to(dev, torch::kFloat32).reshape({E, 7}).contiguous();
    intr = intr.to(dev, torch::kFloat32).reshape({4}).contiguous();

    auto float_opts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    auto bool_opts = torch::TensorOptions().dtype(torch::kBool).device(dev);
    auto sce_f = torch::zeros({E, H, W}, float_opts);
    auto geom_valid = torch::zeros({E, H, W}, bool_opts);

    if (E == 0 || H == 0 || W == 0) {
        return {sce_f, geom_valid};
    }

    dim3 blocks((W + 15) / 16, (H + 15) / 16, E);
    dim3 threads(16, 16, 1);

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(feats.scalar_type(), "sce_indexed_warp_cuda", ([&] {
        sce_indexed_warp_kernel<scalar_t><<<blocks, threads>>>(
            feats.packed_accessor32<scalar_t,4,torch::RestrictPtrTraits>(),
            disps.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
            Gij.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
            intr.packed_accessor32<float,1,torch::RestrictPtrTraits>(),
            ii.packed_accessor32<int64_t,1,torch::RestrictPtrTraits>(),
            jj.packed_accessor32<int64_t,1,torch::RestrictPtrTraits>(),
            sce_f.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
            geom_valid.packed_accessor32<bool,3,torch::RestrictPtrTraits>()
        );
    }));

    return {sce_f, geom_valid};
}

// Forward declaration for the function defined in mfc_warping.cu
std::vector<torch::Tensor> sce_warp_cuda(
    torch::Tensor depth,
    torch::Tensor Gij,
    torch::Tensor intr_src,
    torch::Tensor intr_tgt);

__global__ void sce_feature_warp_full_res_kernel(
    const torch::PackedTensorAccessor32<float,4,torch::RestrictPtrTraits> feats_ii,
    const torch::PackedTensorAccessor32<float,4,torch::RestrictPtrTraits> feats_jj,
    const torch::PackedTensorAccessor32<float,4,torch::RestrictPtrTraits> x1_b, // [E, H_full, W_full, 3]
    const torch::PackedTensorAccessor32<bool,3,torch::RestrictPtrTraits> valid_mask, // [E, H_full, W_full]
    torch::PackedTensorAccessor32<bool,3,torch::RestrictPtrTraits> matching_mask) // [E, H_full, W_full]
{
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    int h = blockIdx.y * blockDim.y + threadIdx.y;
    int e = blockIdx.z * blockDim.z + threadIdx.z;

    int H_full = x1_b.size(1);
    int W_full = x1_b.size(2);
    int C = feats_ii.size(1);
    int H_feat = feats_ii.size(2);
    int W_feat = feats_ii.size(3);

    if (h >= H_full || w >= W_full || e >= x1_b.size(0)) return;

    if (!valid_mask[e][h][w]) {
        matching_mask[e][h][w] = false;
        return;
    }

    // PyTorch F.interpolate(align_corners=False) exact scaling math
    float scale_w = (float)W_full / (float)W_feat;
    float scale_h = (float)H_full / (float)H_feat;

    // Coordinates in the TARGET image (j), scaled down to feature resolution
    float px = (x1_b[e][h][w][0] + 0.5f) / scale_w - 0.5f;
    float py = (x1_b[e][h][w][1] + 0.5f) / scale_h - 0.5f;

    // Coordinates in the SOURCE image (i), scaled down
    float ix = ((float)w + 0.5f) / scale_w - 0.5f;
    float iy = ((float)h + 0.5f) / scale_h - 0.5f;

    // --- Interpolation for feats_jj (at px, py) ---
    int x0_j = (int)floorf(px);
    int y0_j = (int)floorf(py);
    int x1_j = x0_j + 1;
    int y1_j = y0_j + 1;

    float dx_j = px - (float)x0_j;
    float dy_j = py - (float)y0_j;
    float wx0y0_j = (1.0f - dx_j) * (1.0f - dy_j);
    float wx1y0_j = dx_j * (1.0f - dy_j);
    float wx0y1_j = (1.0f - dx_j) * dy_j;
    float wx1y1_j = dx_j * dy_j;

    bool p00_j_valid = (x0_j >= 0 && x0_j < W_feat && y0_j >= 0 && y0_j < H_feat);
    bool p10_j_valid = (x1_j >= 0 && x1_j < W_feat && y0_j >= 0 && y0_j < H_feat);
    bool p01_j_valid = (x0_j >= 0 && x0_j < W_feat && y1_j >= 0 && y1_j < H_feat);
    bool p11_j_valid = (x1_j >= 0 && x1_j < W_feat && y1_j >= 0 && y1_j < H_feat);

    // --- Interpolation for feats_ii (at ix, iy) ---
    int x0_i = (int)floorf(ix);
    int y0_i = (int)floorf(iy);
    int x1_i = x0_i + 1;
    int y1_i = y0_i + 1;

    float dx_i = ix - (float)x0_i;
    float dy_i = iy - (float)y0_i;
    float wx0y0_i = (1.0f - dx_i) * (1.0f - dy_i);
    float wx1y0_i = dx_i * (1.0f - dy_i);
    float wx0y1_i = (1.0f - dx_i) * dy_i;
    float wx1y1_i = dx_i * dy_i;

    bool p00_i_valid = (x0_i >= 0 && x0_i < W_feat && y0_i >= 0 && y0_i < H_feat);
    bool p10_i_valid = (x1_i >= 0 && x1_i < W_feat && y0_i >= 0 && y0_i < H_feat);
    bool p01_i_valid = (x0_i >= 0 && x0_i < W_feat && y1_i >= 0 && y1_i < H_feat);
    bool p11_i_valid = (x1_i >= 0 && x1_i < W_feat && y1_i >= 0 && y1_i < H_feat);

    float dot_product = 0.0f;

    for (int c = 0; c < C; ++c) {
        float val_jj = 0.0f;
        if (p00_j_valid) val_jj += wx0y0_j * feats_jj[e][c][y0_j][x0_j];
        if (p10_j_valid) val_jj += wx1y0_j * feats_jj[e][c][y0_j][x1_j];
        if (p01_j_valid) val_jj += wx0y1_j * feats_jj[e][c][y1_j][x0_j];
        if (p11_j_valid) val_jj += wx1y1_j * feats_jj[e][c][y1_j][x1_j];

        float val_ii = 0.0f;
        if (p00_i_valid) val_ii += wx0y0_i * feats_ii[e][c][y0_i][x0_i];
        if (p10_i_valid) val_ii += wx1y0_i * feats_ii[e][c][y0_i][x1_i];
        if (p01_i_valid) val_ii += wx0y1_i * feats_ii[e][c][y1_i][x0_i];
        if (p11_i_valid) val_ii += wx1y1_i * feats_ii[e][c][y1_i][x1_i];

        dot_product += val_ii * val_jj;
    }

    matching_mask[e][h][w] = (dot_product > 0.90f);
}

torch::Tensor sce_feature_warp_full_res_cuda(
    torch::Tensor feats_ii,
    torch::Tensor feats_jj,
    torch::Tensor x1_b,
    torch::Tensor valid_mask)
{
    // Preserve stride-0 broadcast views (e.g. .expand(E, -1, -1, -1)) when each slice is contiguous
    if (!(feats_ii.size(0) > 0 && feats_ii.stride(0) == 0 && feats_ii[0].is_contiguous())) {
        feats_ii = feats_ii.contiguous();
    }
    if (!(feats_jj.size(0) > 0 && feats_jj.stride(0) == 0 && feats_jj[0].is_contiguous())) {
        feats_jj = feats_jj.contiguous();
    }
    x1_b = x1_b.contiguous();
    valid_mask = valid_mask.contiguous();

    int E = x1_b.size(0);
    int H = x1_b.size(1);
    int W = x1_b.size(2);

    auto matching_mask = torch::zeros({E, H, W}, valid_mask.options());
    if (E == 0 || H == 0 || W == 0) {
        return matching_mask;
    }

    dim3 blocks((W + 15) / 16, (H + 15) / 16, E);
    dim3 threads(16, 16, 1);

    sce_feature_warp_full_res_kernel<<<blocks, threads>>>(
        feats_ii.packed_accessor32<float,4,torch::RestrictPtrTraits>(),
        feats_jj.packed_accessor32<float,4,torch::RestrictPtrTraits>(),
        x1_b.packed_accessor32<float,4,torch::RestrictPtrTraits>(),
        valid_mask.packed_accessor32<bool,3,torch::RestrictPtrTraits>(),
        matching_mask.packed_accessor32<bool,3,torch::RestrictPtrTraits>()
    );

    return matching_mask;
}

// Bind to Python via PyBind11
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sce_feature_warp", &sce_feature_warp_cuda, "Fused SCE Feature Warping and Dot Product (CUDA)");
    m.def("sce_feature_warp_full_res", &sce_feature_warp_full_res_cuda, "Fused Full-Resolution SCE Mask (CUDA)");
    m.def("sce_warp", &sce_warp_cuda, "SCE Coordinate Warping (CUDA)");
    m.def("sce_indexed_warp", &sce_indexed_warp_cuda, "Fused Indexed SCE Warping and Dot Product (CUDA)");
}
