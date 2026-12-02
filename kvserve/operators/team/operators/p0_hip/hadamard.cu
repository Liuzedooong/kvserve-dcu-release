// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPException.h>

using at::Tensor;
using BF = at::BFloat16;

namespace {
template<bool Inverse>
__global__ void hadamard(const BF* x, const BF* signs, BF* out, int64_t rows, int64_t heads) {
    const int64_t row = blockIdx.x * 8LL + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    const int64_t base = row * 128 + lane;
    const BF* sign = signs + (row % heads) * 128 + lane;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float a = float(x[base + i * 32]);
        if (!Inverse) a *= float(sign[i * 32]);
        #pragma unroll
        for (int step = 1; step < 32; step *= 2) {
            float b = __shfl_xor(a, step, 32);
            a = float(BF((lane & step) ? b - a : a + b));
        }
        v[i] = a;
    }
    #pragma unroll
    for (int i = 0; i < 4; i += 2) {
        float a = v[i], b = v[i + 1];
        v[i] = float(BF(a + b));
        v[i + 1] = float(BF(a - b));
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float last = i < 2 ? v[i] + v[i + 2] : v[i - 2] - v[i];
        BF normalized(float(BF(last)) * 0.08838834764831845f);
        out[base + i * 32] = Inverse ? BF(float(normalized) * float(sign[i * 32])) : normalized;
    }
}

template<bool Inverse>
void transform(Tensor x, Tensor signs, Tensor out) {
    TORCH_CHECK(x.is_cuda() && x.device() == signs.device() && x.device() == out.device() &&
                x.is_contiguous() && signs.is_contiguous() && out.is_contiguous() &&
                x.dim() == 4 && x.size(3) == 128 && x.sizes() == out.sizes() &&
                signs.sizes() == at::IntArrayRef({1, 1, x.size(2), 128}),
                "expected contiguous [B,T,H,128] and signs [1,1,H,128] on one GPU");
    auto input = x.data_ptr<BF>(), sign = signs.data_ptr<BF>(), output = out.data_ptr<BF>();
    const int64_t rows = x.numel() / 128;
    if (!rows) return;
    c10::DeviceGuard guard(x.device());
    hadamard<Inverse><<<(rows + 7) / 8, 256, 0, at::hip::getCurrentHIPStream()>>>(
        input, sign, output, rows, x.size(2));
    C10_HIP_CHECK(hipGetLastError());
}
}  // namespace

void kvserve_signed_hadamard_out(Tensor x, Tensor signs, Tensor out) {
    transform<false>(x, signs, out);
}

void kvserve_inverse_signed_hadamard_out(Tensor x, Tensor signs, Tensor out) {
    transform<true>(x, signs, out);
}
