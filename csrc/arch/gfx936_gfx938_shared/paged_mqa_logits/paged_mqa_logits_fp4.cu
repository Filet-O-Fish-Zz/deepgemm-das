// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#include "paged_mqa_logits/paged_mqa_logits_fp4_impl.hpp"
namespace deepgemm {
#if defined(DEEPGEMM_ENABLE_GFX936)
template <int HT, int TableBlock>
__global__ __launch_bounds__(256) void paged_mqa_fp4_fp16_persistent_kv_reuse_kernel(PagedMqaFp4Args a) {
    paged_mqa_fp4_persistent_compute<PagedFp4Fp16, HT, TableBlock>(a);
}

template <int HT, int TableBlock>
__global__ __launch_bounds__(256) void paged_mqa_fp4_fp16_direct_kv_reuse_kernel(PagedMqaFp4Args a) {
    paged_mqa_fp4_direct_compute<PagedFp4Fp16, HT, TableBlock>(a);
}

template <int HT, int TableBlock>
static void launch_fp4_fp16(PagedMqaFp4Args a, hipStream_t stream) {
    if (a.direct) {
        const dim3 grid((a.width + 63) / 64, a.rows);
        paged_mqa_fp4_fp16_direct_kv_reuse_kernel<HT, TableBlock><<<grid, 256, 0, stream>>>(a);
        return;
    }
    paged_mqa_fp4_fp16_persistent_kv_reuse_kernel<HT, TableBlock><<<a.schedule_ctas, 256, 0, stream>>>(a);
}

void launch_paged_mqa_fp4_fp16(PagedMqaFp4Args a, hipStream_t stream) {
    if (a.table_shift == 3) {
        if (a.heads == 16) {
            launch_fp4_fp16<1, 8>(a, stream);
        } else if (a.heads == 32) {
            launch_fp4_fp16<2, 8>(a, stream);
        } else {
            launch_fp4_fp16<4, 8>(a, stream);
        }
    } else {
        if (a.heads == 16) {
            launch_fp4_fp16<1, 64>(a, stream);
        } else if (a.heads == 32) {
            launch_fp4_fp16<2, 64>(a, stream);
        } else {
            launch_fp4_fp16<4, 64>(a, stream);
        }
    }
}
#endif

// A request is a maximal adjacent run of IDs. QSpan=2 is only the first
// compute strategy; the run boundary remains explicit for every original row.
// Fixed launch/size, including empty contexts, permit capture and replay.
__global__ void paged_mqa_fp4_metadata_single_wave_kernel(const int* lens, const int* ids,
                                                           int64_t* plan, int rows, int ctas) {
    __shared__ uint64_t prefix[64];
    __shared__ int span_rows[64];
    const int tid = threadIdx.x, lane = tid & 63;
    if (tid < 64) {
        const bool start = lane < rows && (!ids || !lane || ids[lane] != ids[lane - 1]);
        int begin = start ? lane : 0;
#pragma unroll
        for (int delta = 1; delta < 64; delta <<= 1) {
            const int other = __shfl_up(begin, delta, 64);
            if (lane >= delta) {
                begin = ::max(begin, other);
            }
        }
        const bool span = lane < rows && (lane - begin) % 2 == 0;
        const int count = span ? (ids && lane + 1 < rows && ids[lane + 1] == ids[lane] ? 2 : 1) : 0;
        int reach = span ? ::max(lens[lane], 0) : 0;
        if (count == 2) {
            reach = ::max(reach, lens[lane + 1]);
        }
        uint64_t cost = (uint64_t(reach) + 255) / 256 * count;
#pragma unroll
        for (int delta = 1; delta < 64; delta <<= 1) {
            const uint64_t other = __shfl_up(cost, delta, 64);
            if (lane >= delta) {
                cost += other;
            }
        }
        if (lane < rows) {
            prefix[lane] = cost;
            span_rows[lane] = count;
            plan[4 + lane] = begin;
            plan[4 + rows + lane] = (uint64_t(count) << 32) | uint32_t(reach);
            plan[4 + 2 * rows + lane] = cost;
        }
        const int requests = __popcll(__ballot(start)), spans = __popcll(__ballot(span));
        if (!lane) {
            plan[0] = 3;
            plan[1] = requests;
            plan[2] = spans;
        }
    }
    __syncthreads();
    const uint64_t total = prefix[rows - 1];
    if (!tid) {
        plan[3] = total;
    }
    // The existing v3 layout remains complete, including boundaries used by
    // long-context consumers. Search the tiny LDS prefix, not global memory.
    for (int cta = tid; cta <= ctas; cta += 256) {
        const uint64_t target = total * cta / ctas;
        int lo = 0, hi = rows;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (prefix[mid] <= target) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        const uint64_t before = lo ? prefix[lo - 1] : 0;
        const int count = lo < rows ? span_rows[lo] : 1;
        plan[4 + 3 * rows + cta] = (uint64_t(lo) << 32) | ((target - before) / count);
    }
}

__global__ void paged_mqa_fp4_metadata_kernel(const int* lens, const int* ids,
                                                       int64_t* plan, int rows, int ctas) {
    __shared__ int run_wave[4], carry_run, request_count, span_count;
    __shared__ uint64_t cost_wave[4], carry_cost;
    __shared__ int count_wave[4], spans_wave[4];
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    if (!tid) {
        carry_run = 0;
        carry_cost = 0;
        request_count = 0;
        span_count = 0;
    }
    __syncthreads();
    for (int base = 0; base < rows; base += 256) {
        const int row = base + tid;
        const bool start = row < rows && (!ids || row == 0 || ids[row] != ids[row - 1]);
        int begin = start ? row : carry_run;
#pragma unroll
        for (int delta = 1; delta < 64; delta <<= 1) {
            const int other = __shfl_up(begin, delta, 64);
            if (lane >= delta) {
                begin = ::max(begin, other);
            }
        }
        if (lane == 63) {
            run_wave[wave] = begin;
        }
        const int starts = __popcll(__ballot(start));
        if (!lane) {
            count_wave[wave] = starts;
        }
        __syncthreads();
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < wave) {
                begin = ::max(begin, run_wave[w]);
            }
        }
        const bool span = row < rows && (row - begin) % 2 == 0;
        int count = 0, reach = 0;
        if (row < rows) {
            plan[4 + row] = begin;
            if (span) {
                count = ids && row + 1 < rows && ids[row + 1] == ids[row] ? 2 : 1;
                reach = ::max(lens[row], 0);
                if (count == 2) {
                    reach = ::max(reach, lens[row + 1]);
                }
            }
            plan[4 + rows + row] = (uint64_t(count) << 32) | uint32_t(reach);
        }
        const int spans = __popcll(__ballot(span));
        if (!lane) {
            spans_wave[wave] = spans;
        }
        uint64_t cost = (uint64_t(reach) + 255) / 256 * count;
#pragma unroll
        for (int delta = 1; delta < 64; delta <<= 1) {
            const uint64_t other = __shfl_up(cost, delta, 64);
            if (lane >= delta) {
                cost += other;
            }
        }
        if (lane == 63) {
            cost_wave[wave] = cost;
        }
        __syncthreads();
        cost += carry_cost;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < wave) {
                cost += cost_wave[w];
            }
        }
        if (row < rows) {
            plan[4 + 2 * rows + row] = cost;
        }
        __syncthreads();
        if (!tid) {
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                carry_run = ::max(carry_run, run_wave[w]);
                carry_cost += cost_wave[w];
                request_count += count_wave[w];
                span_count += spans_wave[w];
            }
        }
        __syncthreads();
    }
    if (!tid) {
        plan[0] = 3;
        plan[1] = request_count;
        plan[2] = span_count;
        plan[3] = carry_cost;
    }
    for (int cta = tid; cta <= ctas; cta += 256) {
        const uint64_t target = carry_cost * cta / ctas;
        int lo = 0, hi = rows;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (uint64_t(plan[4 + 2 * rows + mid]) <= target) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        const uint64_t before = lo ? plan[4 + 2 * rows + lo - 1] : 0;
        const int count = lo < rows ? uint64_t(plan[4 + rows + lo]) >> 32 : 1;
        plan[4 + 3 * rows + cta] = (uint64_t(lo) << 32) | ((target - before) / count);
    }
}

void launch_paged_mqa_fp4_metadata(const int* lens, const int* indices, int64_t* plan,
                                          int rows, int ctas, hipStream_t stream) {
    if (rows <= 64) {
        paged_mqa_fp4_metadata_single_wave_kernel<<<1, 256, 0, stream>>>(lens, indices, plan, rows, ctas);
    } else {
        paged_mqa_fp4_metadata_kernel<<<1, 256, 0, stream>>>(lens, indices, plan, rows, ctas);
    }
}
} // namespace deepgemm
