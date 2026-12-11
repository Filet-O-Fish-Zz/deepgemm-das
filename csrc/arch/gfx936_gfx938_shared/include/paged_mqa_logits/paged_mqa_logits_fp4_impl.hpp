// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#pragma once
#include "paged_mqa_logits/paged_mqa_logits.h"
#include "paged_mqa_logits/cta_schedule.h"

namespace deepgemm {
using PagedFp4Float4 = float __attribute__((ext_vector_type(4)));
using PagedFp4Bf16x4 = short __attribute__((ext_vector_type(4)));
using PagedFp4Uint4 = unsigned __attribute__((ext_vector_type(4)));

struct PagedFp4Bf16 {
    using Fragment = PagedFp4Bf16x4;
    static constexpr int Steps = 8;
    __device__ static int pivot(unsigned) {
        return 127;
    }

    __device__ static bool normal_weight(float) {
        return true;
    }

    __device__ static float prepare_weight(float value, int) {
        return value;
    }

    __device__ static float finish(float value, int) {
        return value;
    }

    __device__ static bool normal(unsigned x) {
        const unsigned low = x & 0x7f7f7f7fu;
        const unsigned below = ~((low + 0x20202020u) | x);
        const unsigned above = (low + 0x5f5f5f5fu) & x;
        return ((below | above) & 0x80808080u) == 0;
    }

    __device__ static Fragment convert(PagedFp4Uint4 bits, int step, int e, int) {
        const unsigned word = bits[step / 2] >> ((step & 1) * 16);
        // Magnitudes 0,.5,1,1.5,2,3,4,6 form two byte tables. The exponent's
        // parity determines the low bytes; adjacent exponent pairs share the
        // high byte. Four nibbles are expanded with byte-permute instructions.
        const unsigned low0 = unsigned((e - 1) & 1) * 0x00008000u + unsigned(e & 1) * 0x80800000u + 0x40000000u;
        const unsigned low1 = unsigned((e + 1) & 1) * 0x00008080u + unsigned((e + 2) & 1) * 0x80800000u + 0x40004000u;
        const unsigned high0 = unsigned((e - 1) >> 1) * 0x00000100u + unsigned(e >> 1) * 0x01010000u;
        const unsigned high1 = unsigned((e + 1) >> 1) * 0x00000101u + unsigned((e + 2) >> 1) * 0x01010000u;
        const unsigned code = __builtin_amdgcn_perm(word >> 4, word, 0x05010400u);
        const unsigned index = code & 0x07070707u;
        const unsigned low = __builtin_amdgcn_perm(low1, low0, index);
        const unsigned high = __builtin_amdgcn_perm(high1, high0, index) | ((code & 0x08080808u) << 4);
        const unsigned packed[2] = {
            __builtin_amdgcn_perm(high, low, 0x05010400u), __builtin_amdgcn_perm(high, low, 0x07030602u)};
        return __builtin_bit_cast(Fragment, packed);
    }

    __device__ static PagedFp4Float4 mma(Fragment k, Fragment q, PagedFp4Float4 c) {
#if defined(__gfx936__)
        return __builtin_amdgcn_mmac_f32_16x16x16bf16(k, q, c);
#elif defined(__gfx938__)
        return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(k, q, c, false, false);
#else
        return c;
#endif
    }
};

// gfx936 uses exact FP16 expansion in its normal range. Wider MX scales
// retain the BF16/precise fallback below.
struct PagedFp4Fp16 : PagedFp4Bf16 {
    static constexpr int ConvertSteps = 2;
    using Fragment = __fp16 __attribute__((ext_vector_type(4)));
    __device__ static bool normal(unsigned x) {
        const unsigned low = x & 0x7f7f7f7fu;
        const unsigned below = ~((low + 0x0e0e0e0eu) | x);
        const unsigned above = (low + 0x73737373u) & x;
        return ((below | above) & 0x80808080u) == 0;
    }

    __device__ static Fragment convert(PagedFp4Uint4 bits, int step, int e, int) {
        const unsigned word = bits[step / 2] >> ((step & 1) * 16);
        const unsigned low =
            unsigned((e - 113) * 4) * 0x00000100u + unsigned((e - 112) * 4) * 0x01010000u + 0x02000000u;
        const unsigned high =
            unsigned((e - 111) * 4) * 0x00000101u + unsigned((e - 110) * 4) * 0x01010000u + 0x02000200u;
        const unsigned code = __builtin_amdgcn_perm(word >> 4, word, 0x05010400u);
        const unsigned bytes = __builtin_amdgcn_perm(high, low, code & 0x07070707u) | ((code & 0x08080808u) << 4);
        const unsigned packed[2] = {
            __builtin_amdgcn_perm(bytes, 0, 0x05000400u), __builtin_amdgcn_perm(bytes, 0, 0x07000600u)};
        return __builtin_bit_cast(Fragment, packed);
    }

    __device__ static void convert_block(PagedFp4Uint4 bits, int step, int e, int, Fragment* out) {
        const unsigned word = bits[step / 2];
        const unsigned low =
            unsigned((e - 113) * 4) * 0x00000100u + unsigned((e - 112) * 4) * 0x01010000u + 0x02000000u;
        const unsigned high =
            unsigned((e - 111) * 4) * 0x00000101u + unsigned((e - 110) * 4) * 0x01010000u + 0x02000200u;
        const unsigned even = __builtin_amdgcn_perm(high, low, word & 0x07070707u) | ((word & 0x08080808u) << 4);
        const unsigned odd = __builtin_amdgcn_perm(high, low, (word >> 4) & 0x07070707u) | (word & 0x80808080u);
        const unsigned first[2] = {
            __builtin_amdgcn_perm(odd, even, 0x040c000cu), __builtin_amdgcn_perm(odd, even, 0x050c010cu)};
        const unsigned second[2] = {
            __builtin_amdgcn_perm(odd, even, 0x060c020cu), __builtin_amdgcn_perm(odd, even, 0x070c030cu)};
        out[0] = __builtin_bit_cast(Fragment, first);
        out[1] = __builtin_bit_cast(Fragment, second);
    }

    __device__ static PagedFp4Float4 mma(Fragment k, Fragment q, PagedFp4Float4 c) {
#if defined(__gfx936__)
        return __builtin_amdgcn_mmac_f32_16x16x16f16(k, q, c);
#elif defined(__gfx938__)
        return __builtin_hcu_mmac_f32_16x16x16_f16_lit_lts(k, q, c, false, false);
#else
        return c;
#endif
    }
};

template <int Block = 0>
__device__ inline const uint8_t* paged_fp4_token(const PagedMqaFp4Args& a, int row, int t, int& offset) {
    const int shift = Block ? (Block == 64 ? 6 : 3) : a.table_shift;
    const int page = a.table[int64_t(row) * a.table_stride + (t >> shift)];
    offset = t & ((1 << shift) - 1);
    return a.kv + int64_t(page) * a.kv_stride;
}

// Match LightOp's finite BF16 conversion range, including subnormals. Invalid
// MX scale 255 and FP4 values overflowing BF16 convert to zero in this API.
__device__ inline double paged_fp4_exact(unsigned code, unsigned scale) {
    const unsigned m = code & 7;
    if (m == 0 || scale == 255)
        return 0;
    const unsigned base = 0x3f00 + ((m >= 2 ? m : 0) << 6);
    if (int(base >> 7) + int(scale) - 127 >= 255)
        return 0;
    const double raw = m == 1 ? 0.5 : m < 4 ? m * 0.5 : m < 6 ? m - 2.0 : 2.0 * m - 8.0;
    return ldexp((code & 8) ? -raw : raw, int(scale) - 127);
}
template <int HT>
struct PagedFp4Fallback {
    PagedFp4Uint4 qbits[HT];
    int qexp[HT], loaded_row = -1;
    float weights[HT][4];
    bool normal_q = false;
    __device__ __forceinline__ void score(PagedMqaFp4Args a, int row, int start) {
        const int lane = threadIdx.x & 63, pos = lane & 15, group = lane >> 4;
        const int length = ::min(a.width, a.lens[row]), t = start + pos;
        if (loaded_row != row) {
            loaded_row = row;
            normal_q = true;
#pragma unroll
            for (int h = 0; h < HT; ++h) {
                const int head = h * 16 + pos;
                const unsigned sf = a.sf[int64_t(row) * a.heads + head];
                normal_q &= PagedFp4Bf16::normal(sf);
                qexp[h] = (sf >> (group * 8)) & 255;
                qbits[h] =
                    *reinterpret_cast<const PagedFp4Uint4*>(a.q + (int64_t(row) * a.heads + head) * 64 + group * 16);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    weights[h][j] = a.weights[int64_t(row) * a.weight_stride + h * 16 + j * 4 + group];
            }
            normal_q = __all(normal_q);
        }
        int offset = 0;
        const uint8_t* page = t < length ? paged_fp4_token(a, row, t, offset) : a.kv;
        const unsigned ks = t < length ? *reinterpret_cast<const unsigned*>(page + ((1 << a.table_shift) * 64) + offset * 4) : 0x7f7f7f7f;
        if (normal_q && __all(PagedFp4Bf16::normal(ks))) {
            auto bits = t < length ? *reinterpret_cast<const PagedFp4Uint4*>(page + offset * 64 + group * 16)
                                   : PagedFp4Uint4{0, 0, 0, 0};
            PagedFp4Float4 dot[HT];
#pragma unroll
            for (int h = 0; h < HT; ++h) {
                dot[h] = {0, 0, 0, 0};
            }
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                asm volatile("" : "+v"(bits) : "v"(dot[0]));
                const auto k = PagedFp4Bf16::convert(bits, s, (ks >> (group * 8)) & 255, 127);
#pragma unroll
                for (int h = 0; h < HT; ++h) {
                    asm volatile("" : "+v"(qbits[h]) : "v"(dot[h]));
                    const auto q = PagedFp4Bf16::convert(qbits[h], s, qexp[h], 127);
                    dot[h] = PagedFp4Bf16::mma(k, q, dot[h]);
                }
            }
            float value = 0;
#pragma unroll
            for (int h = 0; h < HT; ++h) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    value = fmaf(fmaxf(dot[h][j], 0.f), weights[h][j], value);
                }
            }
            value += __shfl_xor(value, 16, 64);
            value += __shfl_xor(value, 32, 64);
            if (group == 0 && t < length)
                a.output[int64_t(row) * a.output_stride + t] = value;
            return;
        }
        if (t >= length)
            return;
        const uint8_t* kp = page + offset * 64;
        double sum = 0;
        for (int h = group; h < a.heads; h += 4) {
            const uint8_t* qp = a.q + (int64_t(row) * a.heads + h) * 64;
            const unsigned qs = a.sf[int64_t(row) * a.heads + h];
            double dot = 0;
            for (int d = 0; d < 128; ++d) {
                const unsigned qv = (qp[d / 2] >> ((d & 1) * 4)) & 15;
                const unsigned kv = (kp[d / 2] >> ((d & 1) * 4)) & 15;
                dot += paged_fp4_exact(qv, (qs >> ((d / 32) * 8)) & 255) *
                       paged_fp4_exact(kv, (ks >> ((d / 32) * 8)) & 255);
            }
            sum += fmax(dot, 0.) * double(a.weights[int64_t(row) * a.weight_stride + h]);
        }
        sum += __shfl_xor(sum, 16, 64);
        sum += __shfl_xor(sum, 32, 64);
        if (group == 0)
            a.output[int64_t(row) * a.output_stride + t] = float(sum);
    }
};

// FP16's expanded Q uses more registers. Defer its exceptional tiles until
// those fragments are dead; the FP8 sequence can replay after each split.
template <class Math>
constexpr bool paged_fp4_defer_fallback = std::is_same_v<Math, PagedFp4Fp16>;

// The converted Q fragments live only while scoring regular tiles. A wave
// can remember up to 64 exceptional (row, tile) pairs in this window.
// Small grids retain packed Q rather than expanded fragments. This bounds
// live registers while handling both normal and exceptional values in one launch.
template <class Math, int HT, int TableBlock>
struct PagedFp4Direct {
    PagedFp4Uint4 qbits[HT];
    int qexp[HT], qpivot[HT], loaded_row = -1;
    float weights[HT][4];
    bool normal_q = false;
    __device__ __forceinline__ void load(PagedMqaFp4Args a, int row) {
        const int lane = threadIdx.x & 63, pos = lane & 15, group = lane >> 4;
        if (loaded_row != row) {
            loaded_row = row;
            normal_q = true;
#pragma unroll
            for (int h = 0; h < HT; ++h) {
                const int head = h * 16 + pos;
                const unsigned sf = a.sf[int64_t(row) * a.heads + head];
                normal_q &= Math::normal(sf);
                qexp[h] = (sf >> (group * 8)) & 255;
                qpivot[h] = Math::pivot(sf);
                qbits[h] =
                    *reinterpret_cast<const PagedFp4Uint4*>(a.q + (int64_t(row) * a.heads + head) * 64 + group * 16);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float w = a.weights[int64_t(row) * a.weight_stride + h * 16 + j * 4 + group];
                    normal_q &= Math::normal_weight(w);
                    weights[h][j] = Math::prepare_weight(w, __shfl(qpivot[h], j * 4 + group, 64));
                }
            }
            normal_q = __all(normal_q);
        }
    }

    __device__ __forceinline__ void score(PagedMqaFp4Args a, int row, int start) {
        const int lane = threadIdx.x & 63, pos = lane & 15, group = lane >> 4;
        const int length = ::min(a.width, a.lens[row]), t = start + pos;
        load(a, row);
        int offset = 0;
        const uint8_t* page = t < length ? paged_fp4_token<TableBlock>(a, row, t, offset) : a.kv;
        const unsigned sf = t < length ? *reinterpret_cast<const unsigned*>(page + TableBlock * 64 + offset * 4) : 0x7f7f7f7f;
        if (normal_q && __all(Math::normal(sf))) {
            const int pivot = Math::pivot(sf), exp = (sf >> (group * 8)) & 255;
            auto bits = t < length ? *reinterpret_cast<const PagedFp4Uint4*>(page + offset * 64 + group * 16)
                                   : PagedFp4Uint4{0, 0, 0, 0};
            PagedFp4Float4 dot[HT];
#pragma unroll
            for (int h = 0; h < HT; ++h) {
                dot[h] = {0, 0, 0, 0};
            }
#pragma unroll
            for (int step = 0; step < Math::Steps; step += Math::ConvertSteps) {
                asm volatile("" : "+v"(bits) : "v"(dot[0]));
                typename Math::Fragment k[Math::ConvertSteps];
                Math::convert_block(bits, step, exp, pivot, k);
#pragma unroll
                for (int h = 0; h < HT; ++h) {
                    asm volatile("" : "+v"(qbits[h]) : "v"(dot[h]));
                    typename Math::Fragment q[Math::ConvertSteps];
                    Math::convert_block(qbits[h], step, qexp[h], qpivot[h], q);
#pragma unroll
                    for (int j = 0; j < Math::ConvertSteps; ++j) {
                        dot[h] = Math::mma(k[j], q[j], dot[h]);
                    }
                }
            }
            float value = 0;
#pragma unroll
            for (int h = 0; h < HT; ++h) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    value = fmaf(fmaxf(dot[h][j], 0.f), weights[h][j], value);
                }
            }
            value += __shfl_xor(value, 16, 64);
            value += __shfl_xor(value, 32, 64);
            if (group == 0 && t < length) {
                a.output[int64_t(row) * a.output_stride + t] = Math::finish(value, pivot);
            }
        } else {
            PagedFp4Fallback<HT> fallback;
            fallback.score(a, row, start);
        }
    }
};

// A bounded direct grid consumes the same device request descriptors as the
// persistent kernel. Packed Q limits registers and the established scorer
// completes normal and exceptional arithmetic in this one launch.
template <class Math, int HT, int TableBlock>
__device__ __forceinline__ void paged_mqa_fp4_direct_compute(PagedMqaFp4Args a) {
    constexpr int Split = 64;
    const int first = blockIdx.y;
    const int count = a.request_plan ? uint64_t(a.request_plan[4 + a.rows + first]) >> 32 : 1;
    if (!count) {
        return;
    }
    const int lane = threadIdx.x & 63, pos = lane & 15, group = lane >> 4;
    const int start = int(blockIdx.x) * Split + int(threadIdx.x >> 6) * (Split / 4);
    int length[2] = {::min(a.width, a.lens[first]), count == 2 ? ::min(a.width, a.lens[first + 1]) : 0};
    const int reach = ::max(length[0], length[1]), leader = length[1] > length[0];
    if (start >= reach) {
        return;
    }
    PagedFp4Direct<Math, HT, TableBlock> scorer[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (i < count && start < length[i]) {
            scorer[i].load(a, first + i);
        }
    }
    const int t = start + pos;
    bool same = true;
    if (count == 2 && t < ::min(length[0], length[1])) {
        constexpr int shift = TableBlock == 64 ? 6 : 3;
        same = a.table[int64_t(first) * a.table_stride + (t >> shift)] ==
               a.table[int64_t(first + 1) * a.table_stride + (t >> shift)];
    }
    if (!__all(same)) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (i < count && start < length[i]) {
                scorer[i].score(a, first + i, start);
            }
        }
        return;
    }
    int offset = 0;
    const uint8_t* page = t < reach ? paged_fp4_token<TableBlock>(a, first + leader, t, offset) : a.kv;
    const unsigned sf = t < reach ? *reinterpret_cast<const unsigned*>(page + TableBlock * 64 + offset * 4) : 0x7f7f7f7f;
    const bool normal_k = __all(Math::normal(sf));
    bool fast[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        fast[i] = i < count && start < length[i] && scorer[i].normal_q && normal_k;
    }
    if (fast[0] || fast[1]) {
        const int pivot = Math::pivot(sf), exp = (sf >> (group * 8)) & 255;
        auto bits = t < reach ? *reinterpret_cast<const PagedFp4Uint4*>(page + offset * 64 + group * 16)
                              : PagedFp4Uint4{0, 0, 0, 0};
        PagedFp4Float4 dot[2][HT];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int h = 0; h < HT; ++h) {
                dot[i][h] = {0, 0, 0, 0};
            }
        }
#pragma unroll
        for (int step = 0; step < Math::Steps; step += Math::ConvertSteps) {
            asm volatile("" : "+v"(bits) : "v"(dot[0][0]), "v"(dot[1][0]));
            typename Math::Fragment k[Math::ConvertSteps];
            Math::convert_block(bits, step, exp, pivot, k);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                if (!fast[i]) {
                    continue;
                }
#pragma unroll
                for (int h = 0; h < HT; ++h) {
                    typename Math::Fragment q[Math::ConvertSteps];
                    Math::convert_block(scorer[i].qbits[h], step, scorer[i].qexp[h], scorer[i].qpivot[h], q);
#pragma unroll
                    for (int j = 0; j < Math::ConvertSteps; ++j) {
                        dot[i][h] = Math::mma(k[j], q[j], dot[i][h]);
                    }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (!fast[i]) {
                continue;
            }
            float value = 0;
#pragma unroll
            for (int h = 0; h < HT; ++h) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    value = fmaf(fmaxf(dot[i][h][j], 0.f), scorer[i].weights[h][j], value);
                }
            }
            value += __shfl_xor(value, 16, 64);
            value += __shfl_xor(value, 32, 64);
            if (!group && t < length[i]) {
                a.output[int64_t(first + i) * a.output_stride + t] = Math::finish(value, pivot);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (i < count && start < length[i] && !fast[i]) {
            PagedFp4Fallback<HT> fallback;
            fallback.score(a, first + i, start);
        }
    }
}

template <bool SameTable, class Math, int HT, int TableBlock>
__device__ __forceinline__ uint64_t paged_mqa_fp4_score_window(PagedMqaFp4Args a, int first, int count, int split0, int split1) {
    constexpr int Rows = 2;
    const int lane = threadIdx.x & 63, pos = lane & 15, group = lane >> 4, wave = threadIdx.x >> 6;
    int length[Rows], reach = 0;
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
        length[i] = i < count ? ::min(a.width, a.lens[first + i]) : 0;
        reach = ::max(reach, length[i]);
    }
    if (int64_t(split0) * 256 >= reach) {
        return 0;
    }
    uint64_t pending = 0;
    const int leader = length[1] > length[0];
    typename Math::Fragment q[Rows][HT][Math::Steps];
    float weight[Rows][HT][4];
    bool normal[Rows];
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
        normal[i] = false;
        if (split0 * 256 >= length[i]) {
            continue;
        }
        normal[i] = true;
#pragma unroll
        for (int h = 0; h < HT; ++h) {
            const int head = h * 16 + pos;
            const unsigned sf = a.sf[int64_t(first + i) * a.heads + head];
            normal[i] &= Math::normal(sf);
            const int pivot = Math::pivot(sf), exp = (sf >> (group * 8)) & 255;
            const auto bits = *reinterpret_cast<const PagedFp4Uint4*>(
                a.q + (int64_t(first + i) * a.heads + head) * 64 + group * 16);
#pragma unroll
            for (int step = 0; step < Math::Steps; ++step) {
                q[i][h][step] = Math::convert(bits, step, exp, pivot);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w = a.weights[int64_t(first + i) * a.weight_stride + h * 16 + j * 4 + group];
                normal[i] &= Math::normal_weight(w);
                weight[i][h][j] = Math::prepare_weight(w, __shfl(pivot, j * 4 + group, 64));
            }
        }
        normal[i] = __all(normal[i]);
    }
    for (int split = split0; split < ::min(split1, (reach + 255) / 256); ++split) {
        PagedFp4Uint4 payload[4];
        unsigned scales[4];
        bool shared[4] = {true, true, true, true};
#pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            const int t = split * 256 + wave * 64 + tile * 16 + pos;
            payload[tile] = {0, 0, 0, 0};
            scales[tile] = 0x7f7f7f7f;
            if (t < reach) {
                int offset;
                const uint8_t* page = paged_fp4_token<TableBlock>(a, first + leader, t, offset);
                if constexpr (!SameTable) {
#pragma unroll
                    for (int i = 0; i < Rows; ++i) {
                        if (t < length[i]) {
                            constexpr int shift = TableBlock == 64 ? 6 : 3;
                            const int column = t >> shift;
                            shared[tile] &= a.table[int64_t(first + i) * a.table_stride + column] ==
                                            a.table[int64_t(first + leader) * a.table_stride + column];
                        }
                    }
                }
                scales[tile] = *reinterpret_cast<const unsigned*>(page + TableBlock * 64 + offset * 4);
                payload[tile] = *reinterpret_cast<const PagedFp4Uint4*>(page + offset * 64 + group * 16);
            }
        }
#pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            const int start = split * 256 + wave * 64 + tile * 16, t = start + pos;
            if (start >= reach) {
                break;
            }
            const bool reuse = SameTable || __all(shared[tile]);
            if (!reuse) {
                // Different per-query tables need distinct K operands,
                // but normal scales still use the normal arithmetic.
#pragma unroll
                for (int i = 0; i < Rows; ++i) {
                    if (start >= length[i]) {
                        continue;
                    }
                    PagedFp4Uint4 row_bits{0, 0, 0, 0};
                    unsigned row_sf = 0x7f7f7f7fu;
                    if (i == leader) {
                        row_bits = payload[tile];
                        row_sf = scales[tile];
                    } else if (t < length[i]) {
                        int offset;
                        const auto page = paged_fp4_token<TableBlock>(a, first + i, t, offset);
                        row_sf = *reinterpret_cast<const unsigned*>(page + TableBlock * 64 + offset * 4);
                        row_bits = *reinterpret_cast<const PagedFp4Uint4*>(page + offset * 64 + group * 16);
                    }
                    const bool fast = normal[i] && __all(t >= length[i] || Math::normal(row_sf));
                    if (!fast) {
                        pending |= uint64_t(1) << ((split - split0) * 8 + i * 4 + tile);
                        continue;
                    }
                    const int row_pivot = Math::pivot(row_sf), row_exp = (row_sf >> (group * 8)) & 255;
                    PagedFp4Float4 dots[HT];
#pragma unroll
                    for (int h = 0; h < HT; ++h) {
                        dots[h] = {0, 0, 0, 0};
                    }
#pragma unroll
                    for (int step = 0; step < Math::Steps; step += Math::ConvertSteps) {
                        asm volatile("" : "+v"(row_bits) : "v"(dots[0]));
                        typename Math::Fragment k[Math::ConvertSteps];
                        Math::convert_block(row_bits, step, row_exp, row_pivot, k);
#pragma unroll
                        for (int j = 0; j < Math::ConvertSteps; ++j) {
#pragma unroll
                            for (int h = 0; h < HT; ++h) {
                                dots[h] = Math::mma(k[j], q[i][h][step + j], dots[h]);
                            }
                        }
                    }
                    float sum = 0.f;
#pragma unroll
                    for (int h = 0; h < HT; ++h) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            sum = fmaf(fmaxf(dots[h][j], 0.f), weight[i][h][j], sum);
                        }
                    }
                    sum += __shfl_xor(sum, 16, 64);
                    sum += __shfl_xor(sum, 32, 64);
                    if (!group && t < length[i]) {
                        a.output[int64_t(first + i) * a.output_stride + t] = Math::finish(sum, row_pivot);
                    }
                }
                continue;
            }
            const unsigned sf = scales[tile];
            const int pivot = Math::pivot(sf), exp = (sf >> (group * 8)) & 255;
            bool fast[Rows], any_fast = false;
#pragma unroll
            for (int i = 0; i < Rows; ++i) {
                fast[i] = reuse && start < length[i] && normal[i] && __all(t >= length[i] || Math::normal(sf));
                any_fast |= fast[i];
                if (!fast[i] && start < length[i]) {
                    pending |= uint64_t(1) << ((split - split0) * 8 + i * 4 + tile);
                }
            }
            if (!any_fast) {
                continue;
            }
            auto bits = payload[tile];
            PagedFp4Float4 dots[Rows][HT];
#pragma unroll
            for (int i = 0; i < Rows; ++i) {
#pragma unroll
                for (int h = 0; h < HT; ++h) {
                    dots[i][h] = {0, 0, 0, 0};
                }
            }
#pragma unroll
            for (int step = 0; step < Math::Steps; step += Math::ConvertSteps) {
                asm volatile("" : "+v"(bits) : "v"(dots[0][0]));
                typename Math::Fragment k[Math::ConvertSteps];
                Math::convert_block(bits, step, exp, pivot, k);
#pragma unroll
                for (int i = 0; i < Rows; ++i) {
                    if (!fast[i]) {
                        continue;
                    }
#pragma unroll
                    for (int j = 0; j < Math::ConvertSteps; ++j) {
#pragma unroll
                        for (int h = 0; h < HT; ++h) {
                            dots[i][h] = Math::mma(k[j], q[i][h][step + j], dots[i][h]);
                        }
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < Rows; ++i) {
                if (!fast[i]) {
                    continue;
                }
                float sum = 0;
#pragma unroll
                for (int h = 0; h < HT; ++h) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        sum = fmaf(fmaxf(dots[i][h][j], 0.f), weight[i][h][j], sum);
                    }
                }
                sum += __shfl_xor(sum, 16, 64);
                sum += __shfl_xor(sum, 32, 64);
                if (group == 0 && t < length[i]) {
                    a.output[int64_t(first + i) * a.output_stride + t] = Math::finish(sum, pivot);
                }
            }
        }
    }
    return pending;
}

template <int HT>
__device__ __forceinline__ void paged_mqa_fp4_replay_fallback(
    PagedMqaFp4Args a, uint64_t pending, int first, int window, int wave) {
    PagedFp4Fallback<HT> fallback;
    while (pending) {
        const int work = __builtin_ctzll(pending);
        pending &= pending - 1;
        const int row = first + (work / 4) % 2;
        const int start = (window + work / 8) * 256 + wave * 64 + (work % 4) * 16;
        fallback.score(a, row, start);
    }
}

// The FP16 path needs a separate register allocation for the cold fallback.
template <int HT>
__device__ __noinline__ void paged_mqa_fp4_replay_fallback_fp16(
    PagedMqaFp4Args a, uint64_t pending, int first, int window, int wave) {
    paged_mqa_fp4_replay_fallback<HT>(a, pending, first, window, wave);
}

template <class Math, int HT, int TableBlock>
__device__ __forceinline__ void paged_mqa_fp4_persistent_compute(PagedMqaFp4Args a) {
    const int64_t* boundaries = a.request_plan + 4 + 3 * a.rows;
    for (int64_t task = blockIdx.x; task < a.schedule_ctas; task += gridDim.x) {
        const int begin_route = uint64_t(boundaries[task]) >> 32;
        if (begin_route >= a.rows) {
            break;
        }
        const int end_route = uint64_t(boundaries[task + 1]) >> 32;
        const int begin_split = uint32_t(boundaries[task]), end_split = uint32_t(boundaries[task + 1]);
        for (int first = begin_route; first <= end_route && first < a.rows; ++first) {
            const uint64_t descriptor = a.request_plan[4 + a.rows + first];
            const int count = descriptor >> 32;
            if (!count) {
                continue;
            }
            const int split0 = first == begin_route ? begin_split : 0;
            const int split1 = first == end_route ? end_split :
                (::min(int(uint32_t(descriptor)), a.width) + 255) / 256;
            bool same_table = true;
            if (count == 2) {
                constexpr int shift = TableBlock == 64 ? 6 : 3;
                const int joint = ::min(a.width, ::min(a.lens[first], a.lens[first + 1]));
                const int64_t limit = int64_t(split1) * 256;
                const int64_t last = ((joint < limit ? int64_t(joint) : limit) + TableBlock - 1) >> shift;
                const int64_t begin = (int64_t(split0) * 256) >> shift;
                for (int64_t column = begin + threadIdx.x; column < last; column += 256) {
                    same_table &= a.table[int64_t(first) * a.table_stride + column] ==
                                  a.table[int64_t(first + 1) * a.table_stride + column];
                }
                same_table = __syncthreads_and(same_table);
            }
            const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
            constexpr int SplitsPerWindow = 8;
            const int last_split = ::min(split1, (a.width + 255) / 256);
            for (int window = split0; window < last_split; window += SplitsPerWindow) {
                const int end = ::min(window + SplitsPerWindow, last_split);
                uint64_t pending = same_table
                    ? paged_mqa_fp4_score_window<true, Math, HT, TableBlock>(a, first, count, window, end)
                    : paged_mqa_fp4_score_window<false, Math, HT, TableBlock>(a, first, count, window, end);
                if constexpr (paged_fp4_defer_fallback<Math>) {
                    if (pending) {
                        paged_mqa_fp4_replay_fallback_fp16<HT>(a, pending, first, window, wave);
                    }
                } else {
                    paged_mqa_fp4_replay_fallback<HT>(a, pending, first, window, wave);
                }
            }
        }
    }
}

} // namespace deepgemm
