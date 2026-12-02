// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <torch/extension.h>

namespace py = pybind11;

void kvserve_gather_out(at::Tensor cache, at::Tensor indices, at::Tensor order, at::Tensor canonical);

void kvserve_scatter_(at::Tensor cache, at::Tensor indices, at::Tensor order, at::Tensor canonical);

void kvserve_signed_hadamard_out(at::Tensor x, at::Tensor signs, at::Tensor out);

void kvserve_inverse_signed_hadamard_out(at::Tensor x, at::Tensor signs, at::Tensor out);

void mixhq_quantize_out(at::Tensor x, at::Tensor q, at::Tensor minimum, at::Tensor scale, at::Tensor maximum, at::Tensor work, bool channel, int64_t levels);

void mixhq_dequantize_out(at::Tensor q, at::Tensor minimum, at::Tensor scale, bool channel, at::Tensor out);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("kvserve_gather_out", &kvserve_gather_out,
        py::arg("cache"), py::arg("indices"), py::arg("order"), py::arg("canonical"),
        R"doc(Gather cache[indices[b],order[h],t,d] into canonical[b,t,h,d].
Supply BF16 cache [P,H,T,128] with unit last stride and contiguous BF16 output
[B,T,H,128]. indices[B] and order[H] are contiguous int64 vectors containing
valid pages and a head permutation.
Use disjoint buffers on one GPU. The kernel uses its current stream.)doc");
  m.def("kvserve_scatter_", &kvserve_scatter_,
        py::arg("cache"), py::arg("indices"), py::arg("order"), py::arg("canonical"),
        R"doc(Write canonical[b,t,h,d] into cache[indices[b],order[h],t,d] in place.
Supply contiguous BF16 input [B,T,H,128] and BF16 cache [P,H,T,128] with unit
last stride. The contiguous int64 vectors indices[B] and order[H] must contain
unique valid destination pages and a head permutation, respectively.
Use disjoint buffers on one GPU. The kernel uses its current stream.)doc");
  m.def("kvserve_signed_hadamard_out", &kvserve_signed_hadamard_out,
        py::arg("x"), py::arg("signs"), py::arg("out"),
        R"doc(Multiply x by signs, then apply normalized FWHT.
Use contiguous BF16 x and preallocated out [B,T,H,128] and signs [1,1,H,128]
containing +1 or -1. Each butterfly stage rounds to BF16 before normalization.
Use disjoint buffers on one GPU. The kernel uses its current stream.)doc");
  m.def("kvserve_inverse_signed_hadamard_out", &kvserve_inverse_signed_hadamard_out,
        py::arg("x"), py::arg("signs"), py::arg("out"),
        R"doc(Apply normalized FWHT to x, then multiply by signs.
Use contiguous BF16 x and preallocated out [B,T,H,128] and signs [1,1,H,128]
containing +1 or -1. Each butterfly stage rounds to BF16 before normalization.
Use disjoint buffers on one GPU. The kernel uses its current stream.)doc");
  m.def("mixhq_quantize_out", &mixhq_quantize_out,
        py::arg("x"), py::arg("q"), py::arg("minimum"), py::arg("scale"),
        py::arg("maximum"), py::arg("work"), py::arg("channel"), py::arg("levels"),
        R"doc(Quantize one finite BF16 [B,T,Hs,128] section using the old MixHQ rule.
Write uint8 codes to q and overwrite x with BF16 integer codes. Supply 1 to 1024
token rows and 2 to 256 levels. x and q have the same shape, dense heads and
channels, and uniform token strides. Preserve the producer's token grouping.
For channel=True, reduce over B*T rows with Hs*128 metadata entries. Otherwise
reduce each row with B*T active entries. minimum and scale have equal capacity.
Their unused token tail is cleared. maximum and work receive the active maxima
and scales. All metadata is contiguous BF16. Intermediate spans and ratios must
be finite.
Use disjoint buffers on one GPU. The kernel uses its current stream.)doc");
  m.def("mixhq_dequantize_out", &mixhq_dequantize_out,
        py::arg("q"), py::arg("minimum"), py::arg("scale"), py::arg("channel"),
        py::arg("out"),
        R"doc(Decode uint8 q [B,T,Hs,128] into a preallocated BF16 output of the same shape.
Round the product of the code and scale to BF16 before adding minimum. q and out
have dense heads and channels and uniform token strides. For channel=True, supply
Hs*128 minima and scales. Otherwise supply at least B*T entries in token order.
Both metadata buffers are contiguous BF16 with equal capacity. B*T must be positive.
Use disjoint buffers on one GPU. The kernel uses its current stream.)doc");
}
