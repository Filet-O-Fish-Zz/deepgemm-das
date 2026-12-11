// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include "paged_mqa_logits/paged_mqa_logits_fp4_impl.hpp"

namespace deepgemm {
using PagedFp4Fp8x8 = int __attribute__((ext_vector_type(2)));
struct PagedFp4Fp8 {
    using Fragment = PagedFp4Fp8x8;
    static constexpr int Steps = 4;
    static constexpr int ConvertSteps = 1;
    __device__ static int lo(unsigned x) {
        return ::min(::min(x & 255, (x >> 8) & 255), ::min((x >> 16) & 255, x >> 24));
    }

    __device__ static int hi(unsigned x) {
        return ::max(::max(x & 255, (x >> 8) & 255), ::max((x >> 16) & 255, x >> 24));
    }

    __device__ static int pivot(unsigned x) {
        return ::min(hi(x), lo(x) + 5);
    }

    // Fold each head's positive Q exponent into its weight once. The K
    // exponent is common to the head reduction and is restored only once.
    // Bound weights so this rearrangement cannot overflow its intermediates.
    __device__ static bool normal_weight(float w) {
        const float magnitude = fabsf(w);
        return magnitude == 0.f || (magnitude >= 0x1p-48f && magnitude <= 0x1p48f);
    }

    __device__ static float prepare_weight(float w, int q) {
        return ldexpf(w, q - 127);
    }

    __device__ static float finish(float value, int k) {
        return ldexpf(value, k - 127);
    }

    __device__ static bool normal(unsigned x) {
        return lo(x) >= 96 && hi(x) <= 160 && hi(x) - lo(x) <= 11;
    }

    __device__ static Fragment convert(PagedFp4Uint4 bits, int step, int e, int pivot) {
        const int delta = pivot - e;
        const unsigned word = bits[step];
        const unsigned hi = 0x4c484440u - unsigned(delta) * 0x08080808u;
        const unsigned lo = 0x3c383000u - unsigned(delta) * 0x08080800u;
        const unsigned even = __builtin_amdgcn_perm(hi, lo, word & 0x07070707u) | ((word & 0x08080808u) << 4);
        const unsigned odd = __builtin_amdgcn_perm(hi, lo, (word >> 4) & 0x07070707u) | (word & 0x80808080u);
        return {int(__builtin_amdgcn_perm(odd, even, 0x05010400u)), int(__builtin_amdgcn_perm(odd, even, 0x07030602u))};
    }

    __device__ static void convert_block(PagedFp4Uint4 bits, int step, int exp, int pivot, Fragment* out) {
        out[0] = convert(bits, step, exp, pivot);
    }

    __device__ static PagedFp4Float4 mma(Fragment k, Fragment q, PagedFp4Float4 c) {
        return __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(k, q, c, false, false);
    }
};
} // namespace deepgemm
