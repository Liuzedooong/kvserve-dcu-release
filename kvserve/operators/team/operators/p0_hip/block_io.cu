// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPException.h>

using at::Tensor;
using BF = at::BFloat16;

namespace {
template<bool Scatter>
__global__ void block_io(BF* cache, BF* canonical, const int64_t* indices,
                         const int64_t* order, int64_t rows, int64_t pages,
                         int64_t heads, int64_t tokens, int64_t sb, int64_t sh, int64_t st) {
    const int64_t row = blockIdx.x * 2LL + threadIdx.x / 128;
    if (row >= rows) return;
    const int lane = threadIdx.x % 128;
    const int64_t head = order[row % heads];
    const int64_t page = indices[row / heads / tokens];
    if (page < 0 || page >= pages || head < 0 || head >= heads) __builtin_trap();
    const int64_t offset = page * sb + head * sh + (row / heads % tokens) * st + lane;
    if (Scatter) cache[offset] = canonical[row * 128 + lane];
    else canonical[row * 128 + lane] = cache[offset];
}

template<bool Scatter>
void launch_io(Tensor cache, Tensor indices, Tensor order, Tensor canonical) {
    TORCH_CHECK(cache.is_cuda() && cache.device() == canonical.device() &&
                cache.device() == indices.device() && cache.device() == order.device(),
                "expected tensors on one GPU");
    TORCH_CHECK(cache.dim() == 4 && canonical.dim() == 4 && cache.size(3) == 128 &&
                canonical.size(3) == 128 && canonical.size(2) == cache.size(1) &&
                canonical.size(1) == cache.size(2) && cache.stride(3) == 1 &&
                canonical.is_contiguous(), "expected [P,H,T,128] and contiguous [B,T,H,128]");
    TORCH_CHECK(cache.scalar_type() == at::kBFloat16 && canonical.scalar_type() == at::kBFloat16,
                "expected BF16 data");
    TORCH_CHECK(indices.dim() == 1 && indices.size(0) == canonical.size(0) &&
                order.dim() == 1 && order.size(0) == cache.size(1) &&
                indices.is_contiguous() && order.is_contiguous(), "invalid index vectors");
    auto idx = indices.data_ptr<int64_t>();
    auto perm = order.data_ptr<int64_t>();
    const int64_t rows = canonical.numel() / 128;
    if (!rows) return;
    c10::DeviceGuard guard(cache.device());
    block_io<Scatter><<<(rows + 1) / 2, 256, 0, at::hip::getCurrentHIPStream()>>>(
        cache.data_ptr<BF>(), canonical.data_ptr<BF>(), idx, perm, rows, cache.size(0),
        cache.size(1), cache.size(2), cache.stride(0), cache.stride(1), cache.stride(2));
    C10_HIP_CHECK(hipGetLastError());
}
}  // namespace

void kvserve_gather_out(Tensor cache, Tensor indices, Tensor order, Tensor canonical) {
    launch_io<false>(cache, indices, order, canonical);
}

void kvserve_scatter_(Tensor cache, Tensor indices, Tensor order, Tensor canonical) {
    launch_io<true>(cache, indices, order, canonical);
}
