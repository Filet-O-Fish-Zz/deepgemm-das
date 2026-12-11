// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#include "paged_mqa_logits_fp4_fp8.hpp"
namespace deepgemm {
template <int HT, int TableBlock>
__global__ __launch_bounds__(256) void paged_mqa_fp4_fp8_persistent_kv_reuse_kernel(PagedMqaFp4Args a) {
    paged_mqa_fp4_persistent_compute<PagedFp4Fp8, HT, TableBlock>(a);
}

template <int HT, int TableBlock>
__global__ __launch_bounds__(256) void paged_mqa_fp4_fp8_direct_kv_reuse_kernel(PagedMqaFp4Args a) {
    paged_mqa_fp4_direct_compute<PagedFp4Fp8, HT, TableBlock>(a);
}

template <int HT, int TableBlock>
static void launch_fp4_fp8(PagedMqaFp4Args a, hipStream_t stream) {
    if (a.direct) {
        const dim3 grid((a.width + 63) / 64, a.rows);
        paged_mqa_fp4_fp8_direct_kv_reuse_kernel<HT, TableBlock><<<grid, 256, 0, stream>>>(a);
        return;
    }
    paged_mqa_fp4_fp8_persistent_kv_reuse_kernel<HT, TableBlock><<<a.schedule_ctas, 256, 0, stream>>>(a);
}

void launch_paged_mqa_fp4_fp8(PagedMqaFp4Args a, hipStream_t stream) {
    if (a.table_shift == 3) {
        if (a.heads == 16) {
            launch_fp4_fp8<1, 8>(a, stream);
        } else if (a.heads == 32) {
            launch_fp4_fp8<2, 8>(a, stream);
        } else {
            launch_fp4_fp8<4, 8>(a, stream);
        }
    } else {
        if (a.heads == 16) {
            launch_fp4_fp8<1, 64>(a, stream);
        } else if (a.heads == 32) {
            launch_fp4_fp8<2, 64>(a, stream);
        } else {
            launch_fp4_fp8<4, 64>(a, stream);
        }
    }
}
} // namespace deepgemm
