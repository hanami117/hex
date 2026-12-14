// arch/cohere_v2/metal_engine.mm - Dedicated fused Metal inference engine for
// Cohere Transcribe 2 on Apple Silicon.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <simd/simd.h>

#include "metal_engine.h"
#include "ane_encoder.h"
#include "encoder.h"
#include "weights.h"
#include "ggml-metal.h"
#include "transcribe-env.h"
#include "transcribe-log.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <mutex>
#include <string>
#include <vector>

namespace transcribe::cohere_v2 {

namespace {

constexpr const char * kMetalTag = "cohere_v2_metal";

struct DecodeStateHost {
    int32_t cur_token;
    int32_t pos;
    int32_t done;
    int32_t eos_id;
    int32_t cap;
    int32_t n_out;
    int32_t truncated;
    int32_t pad;
    int32_t out_tokens[32];
};

struct BatchDecodeStateHost {
    int32_t  active_ids[32];
    int32_t  cur_token[32];
    int32_t  pos[32];
    int32_t  done[32];
    int32_t  truncated[32];
    int32_t  n_out[32];
    int32_t  tv[32];
    uint32_t ckv_off_half[32]; // base offset in half elements for each stream's cross-KV
    int32_t  n_active;
    int32_t  eos_id;
    int32_t  cap;
    int32_t  pad;
    int32_t  out_tokens[32][16];
};

static const char * kCohereV2MetalSourcePart1 = R"METAL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant float LOG2E       = 1.4426950408889634f;
constant float NEG_INF     = -1e30f;
constant float NEG_INF_THR = -1e29f;

struct block_q8_0 {
    half d;
    int8_t qs[32];
};

struct block_q4_0 {
    half d;
    uint8_t qs[16];
};

struct DecodeState {
    int cur_token;
    int pos;
    int done;
    int eos_id;
    int cap;
    int n_out;
    int truncated;
    int pad;
    int out_tokens[32];
};

inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

// Fast exact inverse frequency: theta^(-2*i / hd) = exp2(-log2(theta) * (2*i / hd))
inline float rope_inv_freq(float log2_theta, uint i, uint hd) {
    return exp2(-log2_theta * (float(2 * i) / float(hd)));
}

// ============================================================================
// 0. Load-time lossless Q8_0 -> 16-byte-aligned Split-Q8_0 repack kernel
// ============================================================================

kernel void unpack_q8_0_to_split(
    device const block_q8_0 * src      [[buffer(0)]],
    device       int8_t     * dst_qs   [[buffer(1)]],
    device       half       * dst_ds   [[buffer(2)]],
    constant     uint       & n_blocks [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const uint blk_id = gid >> 2;
    const uint q      = gid & 3;
    if (blk_id >= n_blocks) return;
    device const block_q8_0 * blk = src + blk_id;
    if (q == 0) {
        dst_ds[blk_id] = blk->d;
    }
    device const int8_t * s = blk->qs + q * 8;
    device char4 * out4 = (device char4 *)(dst_qs + blk_id * 32 + q * 8);
    out4[0] = char4(s[0], s[1], s[2], s[3]);
    out4[1] = char4(s[4], s[5], s[6], s[7]);
}

// ============================================================================
// 1. Pre-encode subsampling kernels (half activations, F16 precomputed pw weights)
// ============================================================================

struct Conv0Args {
    uint T_mel;
    uint n_mels;
    uint T1;
    uint F1;
    uint T1_valid;
    uint OC;
};

kernel void conv0_3x3_s2_silu(
    device const float * mel_in   [[buffer(0)]],
    device const float4 * w       [[buffer(1)]],
    device const float4 * b       [[buffer(2)]],
    device       half4 * out      [[buffer(3)]],
    constant Conv0Args & args     [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    // The model loader requires channel counts divisible by 64. One
    // thread can process four adjacent channels with the same mel input.
    const uint channels = args.OC / 4;
    const uint oc = gid.x;
    const uint f  = gid.y;
    const uint t  = gid.z;
    if (oc >= channels || f >= args.F1 || t >= args.T1) return;

    const uint out_idx = (t * args.F1 + f) * channels + oc;
    if (t >= args.T1_valid) {
        out[out_idx] = half4(0.0f);
        return;
    }

    const int t0 = int(t) * 2 - 1;
    const int f0 = int(f) * 2 - 1;
    float4 acc = b[oc];
    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
        int it = t0 + kh;
        if (it >= 0 && it < int(args.T_mel)) {
            #pragma unroll
            for (int kw = 0; kw < 3; ++kw) {
                int ifreq = f0 + kw;
                if (ifreq >= 0 && ifreq < int(args.n_mels)) {
                    acc += mel_in[uint(ifreq) * args.T_mel + uint(it)] * w[(kh * 3 + kw) * channels + oc];
                }
            }
        }
    }
    out[out_idx] = half4(acc / (1.0f + exp(-acc)));
}

struct DwConvArgs {
    uint T_in;
    uint F_in;
    uint T_out;
    uint F_out;
    uint T_valid;
    uint C;
};

kernel void dw_conv3x3_s2_mask(
    device const half4 * x        [[buffer(0)]],
    device const float4 * w       [[buffer(1)]],
    device const float4 * b       [[buffer(2)]],
    device       half4 * out      [[buffer(3)]],
    constant DwConvArgs & args    [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    const uint channels = args.C / 4;
    const uint c = gid.x;
    const uint f = gid.y;
    const uint t = gid.z;
    if (c >= channels || f >= args.F_out || t >= args.T_out) return;

    const uint out_idx = (t * args.F_out + f) * channels + c;
    if (t >= args.T_valid) {
        out[out_idx] = half4(0.0f);
        return;
    }

    const int t0 = int(t) * 2 - 1;
    const int f0 = int(f) * 2 - 1;
    float4 acc = b[c];
    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
        int it = t0 + kh;
        if (it >= 0 && it < int(args.T_in)) {
            #pragma unroll
            for (int kw = 0; kw < 3; ++kw) {
                int ifreq = f0 + kw;
                if (ifreq >= 0 && ifreq < int(args.F_in)) {
                    acc += float4(x[(uint(it) * args.F_in + uint(ifreq)) * channels + c]) * w[(kh * 3 + kw) * channels + c];
                }
            }
        }
    }
    out[out_idx] = half4(acc);
}

struct Pw1x1Args {
    uint M;
    uint T;
    uint F;
    uint T_valid;
    uint C;
    uint flatten_cf;
};

// Precomputed F16 pointwise 1x1 weights -> vectorized half4 loads (4x faster memory!)
kernel void pw1x1_f16_silu(
    device const half  * src0 [[buffer(0)]],
    device const half  * src1 [[buffer(1)]],
    device const float * bias [[buffer(2)]],
    device       half  * dst  [[buffer(3)]],
    constant Pw1x1Args & args [[buffer(4)]],
    threadgroup  half  * shmem [[threadgroup(0)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    constexpr int NR0 = 64;
    constexpr int NR1 = 32;
    constexpr int NK  = 32;
    constexpr int NL0 = 2;
    constexpr int NL1 = 4;

    const uint M = args.M, N = args.C, K = args.C;
    const int r0 = tgpig.y * NR0;
    const int r1 = tgpig.x * NR1;

    threadgroup half * sa = shmem;
    threadgroup half * sb = shmem + NR0 * NK;

    const short nr0 = (int(N) - r0 < NR0) ? (int(N) - r0) : NR0;
    const short nr1 = (int(M) - r1 < NR1) ? (int(M) - r1) : NR1;
    const short lr0 = (short(tiitg / NL0) < nr0) ? short(tiitg / NL0) : (nr0 - 1);
    const short lr1 = (short(tiitg / NL1) < nr1) ? short(tiitg / NL1) : (nr1 - 1);
    const short il0 = tiitg % NL0;
    const short iy  = 8 * (tiitg % NL1);

    device const half * x = src0 + (r0 + lr0) * K + il0 * 16;
    device const half * y = src1 + (r1 + lr1) * K + iy;

    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const short sx_a0 = 2 * il0;
    const short sy_a  = (tiitg / NL0) / 8;
    const short lx_a  = (tiitg / NL0) % 8;
    const short sx_b  = tiitg % NL1;
    const short sy_b  = (tiitg / NL1) / 8;
    const short ly_b  = (tiitg / NL1) % 8;
    const short ib_b  = 4 * sx_b + sy_b;

    for (uint k0 = 0; k0 < K; k0 += NK) {
        half4 a0 = *(device const half4 *)(x + 0);
        half4 a1 = *(device const half4 *)(x + 4);
        half4 a2 = *(device const half4 *)(x + 8);
        half4 a3 = *(device const half4 *)(x + 12);
        x += NK;

        half4 b0 = *(device const half4 *)(y + 0);
        half4 b1 = *(device const half4 *)(y + 4);
        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const short ib0 = 8 * sx_a0 + sy_a;
        const short ib1 = 8 * (sx_a0 + 1) + sy_a;
        *(sa + 64 * ib0 + 8 * 0 + lx_a) = a0.x; *(sa + 64 * ib0 + 8 * 1 + lx_a) = a0.y;
        *(sa + 64 * ib0 + 8 * 2 + lx_a) = a0.z; *(sa + 64 * ib0 + 8 * 3 + lx_a) = a0.w;
        *(sa + 64 * ib0 + 8 * 4 + lx_a) = a1.x; *(sa + 64 * ib0 + 8 * 5 + lx_a) = a1.y;
        *(sa + 64 * ib0 + 8 * 6 + lx_a) = a1.z; *(sa + 64 * ib0 + 8 * 7 + lx_a) = a1.w;
        *(sa + 64 * ib1 + 8 * 0 + lx_a) = a2.x; *(sa + 64 * ib1 + 8 * 1 + lx_a) = a2.y;
        *(sa + 64 * ib1 + 8 * 2 + lx_a) = a2.z; *(sa + 64 * ib1 + 8 * 3 + lx_a) = a2.w;
        *(sa + 64 * ib1 + 8 * 4 + lx_a) = a3.x; *(sa + 64 * ib1 + 8 * 5 + lx_a) = a3.y;
        *(sa + 64 * ib1 + 8 * 6 + lx_a) = a3.z; *(sa + 64 * ib1 + 8 * 7 + lx_a) = a3.w;

        *(threadgroup half4 *)(sb + 64 * ib_b + 8 * ly_b + 0) = b0;
        *(threadgroup half4 *)(sb + 64 * ib_b + 8 * ly_b + 4) = b1;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half * lsma = sa + 4 * 64 * (sgitg & 1);
        threadgroup const half * lsmb = sb + 2 * 64 * (sgitg >> 1);
        #pragma unroll
        for (short ik = 0; ik < 4; ++ik) {
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (short i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (short i = 0; i < 2; ++i) simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (short i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3], mc[i]);
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * st = (threadgroup float *)shmem + sgitg * 64;
    const uint tiisg = tiitg & 31;
    for (short i = 0; i < 8; ++i) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(mc[i], st, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint bm = r1 + (sgitg >> 1) * 16 + (i >> 2) * 8;
        const uint bn = r0 + (sgitg & 1) * 32 + (i & 3) * 8;
        for (uint e = tiisg; e < 64; e += 32) {
            uint rm = bm + (e >> 3);
            uint cn = bn + (e & 7);
            if (rm < M && cn < N) {
                uint t = rm / args.F;
                uint f = rm % args.F;
                float v = (t < args.T_valid) ? silu_f32(st[e] + bias[cn]) : 0.0f;
                if (args.flatten_cf != 0) {
                    dst[t * (args.C * args.F) + cn * args.F + f] = half(v);
                } else {
                    dst[rm * N + cn] = half(v);
                }
            }
        }
    }
}

// ============================================================================
// 2. High-throughput Split-Q8_0 (16B-aligned char4!) & Q4_0 GEMM kernels
// ============================================================================

struct GemmArgs {
    uint M;
    uint N;
    uint K;
    uint has_bias;
    uint add_res;
    float scale;
};

// 2a. Split-Q8_0 GEMM NR0=64, NR1=32, NK=32 (M > 28)
template<typename OutT>
inline void gemm_split_q8_0_impl(
    device const int8_t * src_qs,
    device const half   * src_ds,
    device const half   * src1,
    device const float  * bias,
    device       OutT   * dst,
    constant GemmArgs   & args,
    threadgroup  half   * shmem,
    uint3  tgpig,
    ushort tiitg,
    ushort sgitg)
{
    constexpr int NR0 = 64;
    constexpr int NR1 = 32;
    constexpr int NK  = 32;
    constexpr int NL0 = 2;
    constexpr int NL1 = 4;

    const uint M = args.M, N = args.N, K = args.K;
    const uint nb = K >> 5;
    const int r0 = tgpig.y * NR0;
    const int r1 = tgpig.x * NR1;

    threadgroup half * sa = shmem;
    threadgroup half * sb = shmem + NR0 * NK;

    const short nr0 = (int(N) - r0 < NR0) ? (int(N) - r0) : NR0;
    const short nr1 = (int(M) - r1 < NR1) ? (int(M) - r1) : NR1;
    const short lr0 = (short(tiitg / NL0) < nr0) ? short(tiitg / NL0) : (nr0 - 1);
    const short lr1 = (short(tiitg / NL1) < nr1) ? short(tiitg / NL1) : (nr1 - 1);
    const short il0 = tiitg % NL0;
    const short iy  = 8 * (tiitg % NL1);

    device const int8_t * x_qs = src_qs + (r0 + lr0) * K + il0 * 16;
    device const half   * x_ds = src_ds + (r0 + lr0) * nb;
    device const half   * y    = src1   + (r1 + lr1) * K + iy;

    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const short sx_a0 = 2 * il0;
    const short sy_a  = (tiitg / NL0) / 8;
    const short lx_a  = (tiitg / NL0) % 8;
    const short ib_a0 = 8 * sx_a0 + sy_a;
    const short ib_a1 = 8 * (sx_a0 + 1) + sy_a;

    const short sx_b  = tiitg % NL1;
    const short sy_b  = (tiitg / NL1) / 8;
    const short ly_b  = (tiitg / NL1) % 8;
    const short ib_b  = 4 * sx_b + sy_b;

    for (uint kb = 0; kb < nb; ++kb) {
        half d = x_ds[kb];
        device const char4 * q4 = (device const char4 *)(x_qs + kb * 32);
        half4 a0 = half4(q4[0]) * d;
        half4 a1 = half4(q4[1]) * d;
        half4 a2 = half4(q4[2]) * d;
        half4 a3 = half4(q4[3]) * d;

        half4 b0 = *(device const half4 *)(y + 0);
        half4 b1 = *(device const half4 *)(y + 4);
        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        *(sa + 64 * ib_a0 + 8 * 0 + lx_a) = a0.x; *(sa + 64 * ib_a0 + 8 * 1 + lx_a) = a0.y;
        *(sa + 64 * ib_a0 + 8 * 2 + lx_a) = a0.z; *(sa + 64 * ib_a0 + 8 * 3 + lx_a) = a0.w;
        *(sa + 64 * ib_a0 + 8 * 4 + lx_a) = a1.x; *(sa + 64 * ib_a0 + 8 * 5 + lx_a) = a1.y;
        *(sa + 64 * ib_a0 + 8 * 6 + lx_a) = a1.z; *(sa + 64 * ib_a0 + 8 * 7 + lx_a) = a1.w;
        *(sa + 64 * ib_a1 + 8 * 0 + lx_a) = a2.x; *(sa + 64 * ib_a1 + 8 * 1 + lx_a) = a2.y;
        *(sa + 64 * ib_a1 + 8 * 2 + lx_a) = a2.z; *(sa + 64 * ib_a1 + 8 * 3 + lx_a) = a2.w;
        *(sa + 64 * ib_a1 + 8 * 4 + lx_a) = a3.x; *(sa + 64 * ib_a1 + 8 * 5 + lx_a) = a3.y;
        *(sa + 64 * ib_a1 + 8 * 6 + lx_a) = a3.z; *(sa + 64 * ib_a1 + 8 * 7 + lx_a) = a3.w;

        *(threadgroup half4 *)(sb + 64 * ib_b + 8 * ly_b + 0) = b0;
        *(threadgroup half4 *)(sb + 64 * ib_b + 8 * ly_b + 4) = b1;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half * lsma = sa + 4 * 64 * (sgitg & 1);
        threadgroup const half * lsmb = sb + 2 * 64 * (sgitg >> 1);

        #pragma unroll
        for (short ik = 0; ik < 4; ++ik) {
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (short i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (short i = 0; i < 2; ++i) simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (short i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3], mc[i]);
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * st = (threadgroup float *)shmem + sgitg * 64;
    const uint tiisg = tiitg & 31;
    for (short i = 0; i < 8; ++i) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(mc[i], st, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint bm = r1 + (sgitg >> 1) * 16 + (i >> 2) * 8;
        const uint bn = r0 + (sgitg & 1) * 32 + (i & 3) * 8;
        for (uint e = tiisg; e < 64; e += 32) {
            uint rm = bm + (e >> 3);
            uint cn = bn + (e & 7);
            if (rm < M && cn < N) {
                float v = st[e];
                if (args.has_bias) v += bias[cn];
                v *= args.scale;
                if (args.add_res) {
                    dst[rm * N + cn] = OutT(float(dst[rm * N + cn]) + v);
                } else {
                    dst[rm * N + cn] = OutT(v);
                }
            }
        }
    }
}

// 2b2. Split-Q8_0 NR0=32, NR1=16 (64 threads, 2 SGs): doubles TG count on N=1024/1536 decoder projections!
template<typename OutT>
inline void gemm_split_q8_0_nr32_m16_impl(
    device const int8_t * src_qs,
    device const half   * src_ds,
    device const half   * src1,
    device const float  * bias,
    device       OutT   * dst,
    constant GemmArgs   & args,
    threadgroup  half   * shmem,
    uint3  tgpig,
    ushort tiitg,
    ushort sgitg)
{
    constexpr int NR0 = 32;
    constexpr int NR1 = 16;
    constexpr int NK  = 32;

    const uint M = args.M, N = args.N, K = args.K;
    const uint nb = K >> 5;
    const int r0 = tgpig.y * NR0;
    const int r1 = tgpig.x * NR1;

    threadgroup half * sa = shmem;
    threadgroup half * sb = shmem + NR0 * NK;

    const short nr0 = (int(N) - r0 < NR0) ? (int(N) - r0) : NR0;
    const short nr1 = (int(M) - r1 < NR1) ? (int(M) - r1) : NR1;
    const short lr0_raw = short(tiitg >> 1);
    const short lr0 = (lr0_raw < nr0) ? lr0_raw : (nr0 - 1);
    const short il0 = tiitg & 1;

    const short lr1_raw = short(tiitg >> 2);
    const short lr1 = (lr1_raw < nr1) ? lr1_raw : (nr1 - 1);
    const short ik_t = tiitg & 3;
    const short iy   = 8 * ik_t;

    device const int8_t * x_qs = src_qs + (r0 + lr0) * K + il0 * 16;
    device const half   * x_ds = src_ds + (r0 + lr0) * nb;
    device const half   * y    = src1   + (r1 + lr1) * K + iy;

    simdgroup_half8x8  ma[2];
    simdgroup_half8x8  mb[2];
    simdgroup_float8x8 mc[4];
    for (short i = 0; i < 4; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const short sx_a0 = 2 * il0;
    const short sy_a  = lr0_raw >> 3;
    const short lx_a  = lr0_raw & 7;
    const short ib_a0 = 4 * sx_a0 + sy_a;
    const short ib_a1 = 4 * (sx_a0 + 1) + sy_a;

    const short sy_b = lr1_raw >> 3;
    const short ly_b = lr1_raw & 7;
    const short ib_b = 2 * ik_t + sy_b;

    for (uint kb = 0; kb < nb; ++kb) {
        half d = x_ds[kb];
        device const char4 * q4 = (device const char4 *)(x_qs + kb * 32);
        half4 a0 = half4(q4[0]) * d;
        half4 a1 = half4(q4[1]) * d;
        half4 a2 = half4(q4[2]) * d;
        half4 a3 = half4(q4[3]) * d;

        half4 b0 = *(device const half4 *)(y);
        half4 b1 = *(device const half4 *)(y + 4);
        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        *(sa + 64 * ib_a0 + 8 * 0 + lx_a) = a0.x; *(sa + 64 * ib_a0 + 8 * 1 + lx_a) = a0.y;
        *(sa + 64 * ib_a0 + 8 * 2 + lx_a) = a0.z; *(sa + 64 * ib_a0 + 8 * 3 + lx_a) = a0.w;
        *(sa + 64 * ib_a0 + 8 * 4 + lx_a) = a1.x; *(sa + 64 * ib_a0 + 8 * 5 + lx_a) = a1.y;
        *(sa + 64 * ib_a0 + 8 * 6 + lx_a) = a1.z; *(sa + 64 * ib_a0 + 8 * 7 + lx_a) = a1.w;
        *(sa + 64 * ib_a1 + 8 * 0 + lx_a) = a2.x; *(sa + 64 * ib_a1 + 8 * 1 + lx_a) = a2.y;
        *(sa + 64 * ib_a1 + 8 * 2 + lx_a) = a2.z; *(sa + 64 * ib_a1 + 8 * 3 + lx_a) = a2.w;
        *(sa + 64 * ib_a1 + 8 * 4 + lx_a) = a3.x; *(sa + 64 * ib_a1 + 8 * 5 + lx_a) = a3.y;
        *(sa + 64 * ib_a1 + 8 * 6 + lx_a) = a3.z; *(sa + 64 * ib_a1 + 8 * 7 + lx_a) = a3.w;

        *(threadgroup half4 *)(sb + 64 * ib_b + 8 * ly_b + 0) = b0;
        *(threadgroup half4 *)(sb + 64 * ib_b + 8 * ly_b + 4) = b1;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half * lsma = sa + 2 * 64 * sgitg;
        threadgroup const half * lsmb = sb;

        #pragma unroll
        for (short ik = 0; ik < 4; ++ik) {
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_load(ma[0], lsma + 0,  8, 0, false);
            simdgroup_load(ma[1], lsma + 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_load(mb[0], lsmb + 0,  8, 0, false);
            simdgroup_load(mb[1], lsmb + 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_multiply_accumulate(mc[0], mb[0], ma[0], mc[0]);
            simdgroup_multiply_accumulate(mc[1], mb[0], ma[1], mc[1]);
            simdgroup_multiply_accumulate(mc[2], mb[1], ma[0], mc[2]);
            simdgroup_multiply_accumulate(mc[3], mb[1], ma[1], mc[3]);
            lsma += 4 * 64;
            lsmb += 2 * 64;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * st = (threadgroup float *)shmem + sgitg * 64;
    const uint tiisg = tiitg & 31;
    for (short i = 0; i < 4; ++i) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(mc[i], st, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint bm = r1 + (i >> 1) * 8;
        const uint bn = r0 + sgitg * 16 + (i & 1) * 8;
        for (uint e = tiisg; e < 64; e += 32) {
            uint rm = bm + (e >> 3);
            uint cn = bn + (e & 7);
            if (rm < M && cn < N) {
                float v = st[e];
                if (args.has_bias) v += bias[cn];
                v *= args.scale;
                if (args.add_res) dst[rm * N + cn] = OutT(float(dst[rm * N + cn]) + v);
                else              dst[rm * N + cn] = OutT(v);
            }
        }
    }
}

// 2b3. Split-Q8_0 NR0=32, NR1=24 (64 threads, 2 SGs): eliminates the M=17..24 32x64 tile cliff!
template<typename OutT>
inline void gemm_split_q8_0_nr32_m24_impl(
    device const int8_t * src_qs,
    device const half   * src_ds,
    device const half   * src1,
    device const float  * bias,
    device       OutT   * dst,
    constant GemmArgs   & args,
    threadgroup  half   * shmem,
    uint3  tgpig,
    ushort tiitg,
    ushort sgitg)
{
    constexpr int NR0 = 32;
    constexpr int NR1 = 24;
    constexpr int NK  = 32;

    const uint M = args.M, N = args.N, K = args.K;
    const uint nb = K >> 5;
    const int r0 = tgpig.y * NR0;
    const int r1 = tgpig.x * NR1;

    threadgroup half * sa = shmem;
    threadgroup half * sb = shmem + NR0 * NK;

    const short nr0 = (int(N) - r0 < NR0) ? (int(N) - r0) : NR0;
    const short nr1 = (int(M) - r1 < NR1) ? (int(M) - r1) : NR1;
    const short lr0_raw = short(tiitg >> 1);
    const short lr0 = (lr0_raw < nr0) ? lr0_raw : (nr0 - 1);
    const short il0 = tiitg & 1;

    const short lr1_raw = short(tiitg >> 2);
    const short lr1     = (lr1_raw < nr1) ? lr1_raw : (nr1 - 1);
    const short lr1_hi_raw = short(16 + (tiitg >> 2));
    const short lr1_hi  = (lr1_hi_raw < nr1) ? lr1_hi_raw : (nr1 - 1);
    const short ik_t    = tiitg & 3;
    const short iy      = 8 * ik_t;

    device const int8_t * x_qs = src_qs + (r0 + lr0) * K + il0 * 16;
    device const half   * x_ds = src_ds + (r0 + lr0) * nb;
    device const half   * y0   = src1   + (r1 + lr1) * K + iy;
    device const half   * y2   = src1   + (r1 + lr1_hi) * K + iy;

    simdgroup_half8x8  ma[2];
    simdgroup_half8x8  mb[3];
    simdgroup_float8x8 mc[6];
    for (short i = 0; i < 6; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const short sx_a0 = 2 * il0;
    const short sy_a  = lr0_raw >> 3;
    const short lx_a  = lr0_raw & 7;
    const short ib_a0 = 4 * sx_a0 + sy_a;
    const short ib_a1 = 4 * (sx_a0 + 1) + sy_a;

    const short sy_b0 = lr1_raw >> 3;
    const short ly_b0 = lr1_raw & 7;
    const short ib_b0 = 3 * ik_t + sy_b0;
    const short ly_b2 = short(tiitg >> 2);
    const short ib_b2 = 3 * ik_t + 2;

    for (uint kb = 0; kb < nb; ++kb) {
        half d = x_ds[kb];
        device const char4 * q4 = (device const char4 *)(x_qs + kb * 32);
        half4 a0 = half4(q4[0]) * d;
        half4 a1 = half4(q4[1]) * d;
        half4 a2 = half4(q4[2]) * d;
        half4 a3 = half4(q4[3]) * d;

        half4 b0 = *(device const half4 *)(y0);
        half4 b1 = *(device const half4 *)(y0 + 4);
        y0 += NK;
        half4 b2 = half4(0), b3 = half4(0);
        if (tiitg < 32) {
            b2 = *(device const half4 *)(y2);
            b3 = *(device const half4 *)(y2 + 4);
            y2 += NK;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        *(sa + 64 * ib_a0 + 8 * 0 + lx_a) = a0.x; *(sa + 64 * ib_a0 + 8 * 1 + lx_a) = a0.y;
        *(sa + 64 * ib_a0 + 8 * 2 + lx_a) = a0.z; *(sa + 64 * ib_a0 + 8 * 3 + lx_a) = a0.w;
        *(sa + 64 * ib_a0 + 8 * 4 + lx_a) = a1.x; *(sa + 64 * ib_a0 + 8 * 5 + lx_a) = a1.y;
        *(sa + 64 * ib_a0 + 8 * 6 + lx_a) = a1.z; *(sa + 64 * ib_a0 + 8 * 7 + lx_a) = a1.w;
        *(sa + 64 * ib_a1 + 8 * 0 + lx_a) = a2.x; *(sa + 64 * ib_a1 + 8 * 1 + lx_a) = a2.y;
        *(sa + 64 * ib_a1 + 8 * 2 + lx_a) = a2.z; *(sa + 64 * ib_a1 + 8 * 3 + lx_a) = a2.w;
        *(sa + 64 * ib_a1 + 8 * 4 + lx_a) = a3.x; *(sa + 64 * ib_a1 + 8 * 5 + lx_a) = a3.y;
        *(sa + 64 * ib_a1 + 8 * 6 + lx_a) = a3.z; *(sa + 64 * ib_a1 + 8 * 7 + lx_a) = a3.w;

        *(threadgroup half4 *)(sb + 64 * ib_b0 + 8 * ly_b0 + 0) = b0;
        *(threadgroup half4 *)(sb + 64 * ib_b0 + 8 * ly_b0 + 4) = b1;
        if (tiitg < 32) {
            *(threadgroup half4 *)(sb + 64 * ib_b2 + 8 * ly_b2 + 0) = b2;
            *(threadgroup half4 *)(sb + 64 * ib_b2 + 8 * ly_b2 + 4) = b3;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half * lsma = sa + 2 * 64 * sgitg;
        threadgroup const half * lsmb = sb;

        #pragma unroll
        for (short ik = 0; ik < 4; ++ik) {
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_load(ma[0], lsma + 0,   8, 0, false);
            simdgroup_load(ma[1], lsma + 64,  8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_load(mb[0], lsmb + 0,   8, 0, false);
            simdgroup_load(mb[1], lsmb + 64,  8, 0, false);
            simdgroup_load(mb[2], lsmb + 128, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_multiply_accumulate(mc[0], mb[0], ma[0], mc[0]);
            simdgroup_multiply_accumulate(mc[1], mb[0], ma[1], mc[1]);
            simdgroup_multiply_accumulate(mc[2], mb[1], ma[0], mc[2]);
            simdgroup_multiply_accumulate(mc[3], mb[1], ma[1], mc[3]);
            simdgroup_multiply_accumulate(mc[4], mb[2], ma[0], mc[4]);
            simdgroup_multiply_accumulate(mc[5], mb[2], ma[1], mc[5]);
            lsma += 4 * 64;
            lsmb += 3 * 64;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * st = (threadgroup float *)shmem + sgitg * 64;
    const uint tiisg = tiitg & 31;
    for (short i = 0; i < 6; ++i) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(mc[i], st, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint bm = r1 + (i >> 1) * 8;
        const uint bn = r0 + sgitg * 16 + (i & 1) * 8;
        for (uint e = tiisg; e < 64; e += 32) {
            uint rm = bm + (e >> 3);
            uint cn = bn + (e & 7);
            if (rm < M && cn < N) {
                float v = st[e];
                if (args.has_bias) v += bias[cn];
                v *= args.scale;
                if (args.add_res) dst[rm * N + cn] = OutT(float(dst[rm * N + cn]) + v);
                else              dst[rm * N + cn] = OutT(v);
            }
        }
    }
}

// 2b4. Split-Q8_0 1-SG Zero-Barrier GEMM (32 threads, NR0=8*NT_N, NR1=8*NT_M, NK=32):
//      4x more TGs on N=1024 decoder projections, zero threadgroup_barrier, vectorized half4 shmem,
//      hardware simdgroup_load transpose!
template<typename OutT, int NT_M, int NT_N>
inline void gemm_split_q8_0_sg1_impl(
    device const int8_t * src_qs,
    device const half   * src_ds,
    device const half   * src1,
    device const float  * bias,
    device       OutT   * dst,
    constant GemmArgs   & args,
    threadgroup  half   * shmem,
    uint3  tgpig,
    ushort tiisg)
{
    constexpr int NR0 = 8 * NT_N;
    constexpr int NR1 = 8 * NT_M;
    constexpr int NK  = 32;

    const uint M = args.M, N = args.N, K = args.K;
    const uint nb = K >> 5;
    const int r0 = tgpig.y * NR0;
    const int r1 = tgpig.x * NR1;

    threadgroup half * sa = shmem;
    threadgroup half * sb = shmem + NR0 * NK;

    const short nr0 = (int(N) - r0 < NR0) ? (int(N) - r0) : NR0;
    const short nr1 = (int(M) - r1 < NR1) ? (int(M) - r1) : NR1;
    const short row_l = short(tiisg >> 2); // 0..7
    const short ik_g  = short(tiisg & 3);  // 0..3 -> 8 contiguous elems

    device const int8_t * x_qs[NT_N];
    device const half   * x_ds[NT_N];
    #pragma unroll
    for (int tn = 0; tn < NT_N; ++tn) {
        short lr = short(tn * 8 + row_l);
        if (lr >= nr0) lr = nr0 - 1;
        x_qs[tn] = src_qs + (r0 + lr) * K + ik_g * 8;
        x_ds[tn] = src_ds + (r0 + lr) * nb;
    }

    device const half * y_ptr[NT_M];
    #pragma unroll
    for (int tm = 0; tm < NT_M; ++tm) {
        short lr = short(tm * 8 + row_l);
        if (lr >= nr1) lr = nr1 - 1;
        y_ptr[tm] = src1 + (r1 + lr) * K + ik_g * 8;
    }

    simdgroup_half8x8  ma[NT_N];
    simdgroup_half8x8  mb[NT_M];
    simdgroup_float8x8 mc[NT_M * NT_N];
    #pragma unroll
    for (int i = 0; i < NT_M * NT_N; ++i) {
        mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint kb = 0; kb < nb; ++kb) {
        #pragma unroll
        for (int tn = 0; tn < NT_N; ++tn) {
            half d = x_ds[tn][kb];
            device const char4 * q4 = (device const char4 *)(x_qs[tn] + kb * 32);
            half4 a0 = half4(q4[0]) * d;
            half4 a1 = half4(q4[1]) * d;
            *(threadgroup half4 *)(sa + (tn * 8 + row_l) * NK + ik_g * 8 + 0) = a0;
            *(threadgroup half4 *)(sa + (tn * 8 + row_l) * NK + ik_g * 8 + 4) = a1;
        }
        #pragma unroll
        for (int tm = 0; tm < NT_M; ++tm) {
            device const half * yp = y_ptr[tm] + kb * 32;
            half4 b0 = *(device const half4 *)(yp + 0);
            half4 b1 = *(device const half4 *)(yp + 4);
            *(threadgroup half4 *)(sb + (tm * 8 + row_l) * NK + ik_g * 8 + 0) = b0;
            *(threadgroup half4 *)(sb + (tm * 8 + row_l) * NK + ik_g * 8 + 4) = b1;
        }

        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (short ik = 0; ik < 4; ++ik) {
            #pragma unroll
            for (int tn = 0; tn < NT_N; ++tn) {
                simdgroup_load(ma[tn], sa + (tn * 8) * NK + ik * 8, NK, 0, true);
            }
            #pragma unroll
            for (int tm = 0; tm < NT_M; ++tm) {
                simdgroup_load(mb[tm], sb + (tm * 8) * NK + ik * 8, NK, 0, false);
            }
            #pragma unroll
            for (int tm = 0; tm < NT_M; ++tm) {
                #pragma unroll
                for (int tn = 0; tn < NT_N; ++tn) {
                    simdgroup_multiply_accumulate(mc[tm * NT_N + tn], mb[tm], ma[tn], mc[tm * NT_N + tn]);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * st = (threadgroup float *)shmem;
    for (int tm = 0; tm < NT_M; ++tm) {
        for (int tn = 0; tn < NT_N; ++tn) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(mc[tm * NT_N + tn], st, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint bm = r1 + tm * 8;
            const uint bn = r0 + tn * 8;
            for (uint e = tiisg; e < 64; e += 32) {
                uint rm = bm + (e >> 3);
                uint cn = bn + (e & 7);
                if (rm < M && cn < N) {
                    float v = st[e];
                    if (args.has_bias) v += bias[cn];
                    v *= args.scale;
                    if (args.add_res) dst[rm * N + cn] = OutT(float(dst[rm * N + cn]) + v);
                    else              dst[rm * N + cn] = OutT(v);
                }
            }
        }
    }
}

// 2c. Split-Q8_0 Small-M Batched Multi-Row GEMV (1 <= M <= 8): reads weights ONCE!
// Cuts decoder prefill (M=6) from 2.7ms -> 0.65ms and speculative verify to ~0.65ms!
template<typename OutT>
inline void gemm_split_q8_0_smallm_impl(
    device const int8_t * src_qs,
    device const half   * src_ds,
    device const half   * src1,
    device const float  * bias,
    device       OutT   * dst,
    constant GemmArgs   & args,
    threadgroup  float  * sh,
    uint tgid, uint sgitg, uint tiisg)
{
    constexpr uint NSG = 4;
    constexpr uint NR0 = 2;

    const uint M  = args.M;
    const uint N  = args.N;
    const uint K  = args.K;
    const uint nb = K >> 5;
    const uint r0 = (tgid * NSG + sgitg) * NR0;
    if (r0 >= N) return;

    const uint ix = tiisg >> 2; // 0..7
    const uint il = tiisg & 3;  // 0..3 (8 elems = 2 char4s)
    const bool has1 = (r0 + 1 < N);

    float sumf[4][NR0];
    for (uint m = 0; m < M; ++m) { sumf[m][0] = 0.0f; sumf[m][1] = 0.0f; }

    for (uint ib = ix; ib < nb; ib += 8) {
        const uint k_off = ib * 32 + il * 8;
        float d0 = float(src_ds[(r0 + 0) * nb + ib]);
        device const char4 * q0 = (device const char4 *)(src_qs + (r0 + 0) * K + k_off);
        float4 fq0_0 = float4(q0[0]) * d0;
        float4 fq1_0 = float4(q0[1]) * d0;
        float4 fq0_1 = float4(0), fq1_1 = float4(0);
        if (has1) {
            float d1 = float(src_ds[(r0 + 1) * nb + ib]);
            device const char4 * q1 = (device const char4 *)(src_qs + (r0 + 1) * K + k_off);
            fq0_1 = float4(q1[0]) * d1;
            fq1_1 = float4(q1[1]) * d1;
        }
        for (uint m = 0; m < M; ++m) {
            device const half * xm = src1 + m * K + k_off;
            float4 x0 = float4(*(device const half4 *)(xm + 0));
            float4 x1 = float4(*(device const half4 *)(xm + 4));
            sumf[m][0] += dot(fq0_0, x0) + dot(fq1_0, x1);
            sumf[m][1] += dot(fq0_1, x0) + dot(fq1_1, x1);
        }
    }

    for (uint m = 0; m < M; ++m) {
        float s0 = simd_sum(sumf[m][0]);
        float s1 = simd_sum(sumf[m][1]);
        if (tiisg == 0) {
            float v0 = s0;
            if (args.has_bias) v0 += bias[r0 + 0];
            v0 *= args.scale;
            if (args.add_res) dst[m * N + r0 + 0] = OutT(float(dst[m * N + r0 + 0]) + v0);
            else              dst[m * N + r0 + 0] = OutT(v0);
            if (has1) {
                float v1 = s1;
                if (args.has_bias) v1 += bias[r0 + 1];
                v1 *= args.scale;
                if (args.add_res) dst[m * N + r0 + 1] = OutT(float(dst[m * N + r0 + 1]) + v1);
                else              dst[m * N + r0 + 1] = OutT(v1);
            }
        }
    }
    (void)sh;
}

// 2d. Q4_0 GEMM fallback (preserved for Q4_0 models)
inline void dequant_q4_0_half16(device const block_q4_0 * blk, short il0, thread half tmp[16]) {
    half d = blk->d;
    device const uint8_t * qs = blk->qs;
    if (il0 == 0) {
        #pragma unroll
        for (short i = 0; i < 16; ++i) tmp[i] = half(int(qs[i] & 0x0F) - 8) * d;
    } else {
        #pragma unroll
        for (short i = 0; i < 16; ++i) tmp[i] = half(int(qs[i] >> 4) - 8) * d;
    }
}

template<typename OutT>
inline void gemm_q4_0_impl(
    device const block_q4_0 * src0,
    device const half       * src1,
    device const float      * bias,
    device       OutT       * dst,
    constant GemmArgs       & args,
    threadgroup  half       * shmem,
    uint3 tgpig, ushort tiitg, ushort sgitg)
{
    constexpr int NR0 = 64, NR1 = 32, NK = 32, NL0 = 2, NL1 = 4;
    const uint M = args.M, N = args.N, K = args.K;
    const uint nb = K >> 5;
    const int r0 = tgpig.y * NR0, r1 = tgpig.x * NR1;
    threadgroup half * sa = shmem;
    threadgroup half * sb = shmem + NR0 * NK;

    const short nr0 = (int(N) - r0 < NR0) ? (int(N) - r0) : NR0;
    const short nr1 = (int(M) - r1 < NR1) ? (int(M) - r1) : NR1;
    const short lr0 = (short(tiitg / NL0) < nr0) ? short(tiitg / NL0) : (nr0 - 1);
    const short lr1 = (short(tiitg / NL1) < nr1) ? short(tiitg / NL1) : (nr1 - 1);
    const short il0 = tiitg % NL0;
    const short iy  = 8 * (tiitg % NL1);

    device const block_q4_0 * x = src0 + (r0 + lr0) * nb;
    device const half       * y = src1 + (r1 + lr1) * K + iy;

    simdgroup_half8x8 ma[4], mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const short sx_a0 = 2 * il0, sy_a = (tiitg / NL0) / 8, lx_a = (tiitg / NL0) % 8;
    const short sx_b = tiitg % NL1, sy_b = (tiitg / NL1) / 8, ly_b = (tiitg / NL1) % 8, ib_b = 4 * sx_b + sy_b;

    for (uint kb = 0; kb < nb; ++kb) {
        half tmp[16];
        dequant_q4_0_half16(x + kb, il0, tmp);
        half4 b0 = *(device const half4 *)(y + 0);
        half4 b1 = *(device const half4 *)(y + 4);
        y += NK;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (short i = 0; i < 16; ++i) {
            *(sa + 64 * (8 * (sx_a0 + (i >> 3)) + sy_a) + 8 * (i & 7) + lx_a) = tmp[i];
        }
        *(threadgroup half4 *)(sb + 64 * ib_b + 8 * ly_b + 0) = b0;
        *(threadgroup half4 *)(sb + 64 * ib_b + 8 * ly_b + 4) = b1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half * lsma = sa + 4 * 64 * (sgitg & 1);
        threadgroup const half * lsmb = sb + 2 * 64 * (sgitg >> 1);
        #pragma unroll
        for (short ik = 0; ik < 4; ++ik) {
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (short i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (short i = 0; i < 2; ++i) simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (short i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3], mc[i]);
            lsma += 8 * 64; lsmb += 4 * 64;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * st = (threadgroup float *)shmem + sgitg * 64;
    const uint tiisg = tiitg & 31;
    for (short i = 0; i < 8; ++i) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(mc[i], st, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint bm = r1 + (sgitg >> 1) * 16 + (i >> 2) * 8;
        const uint bn = r0 + (sgitg & 1) * 32 + (i & 3) * 8;
        for (uint e = tiisg; e < 64; e += 32) {
            uint rm = bm + (e >> 3), cn = bn + (e & 7);
            if (rm < M && cn < N) {
                float v = st[e];
                if (args.has_bias) v += bias[cn];
                v *= args.scale;
                if (args.add_res) dst[rm * N + cn] = OutT(float(dst[rm * N + cn]) + v);
                else              dst[rm * N + cn] = OutT(v);
            }
        }
    }
}

kernel void gemm_split_q8_0_to_f16(
    device const int8_t * sqs [[buffer(0)]], device const half * sds [[buffer(1)]],
    device const half * src1 [[buffer(2)]], device const float * bias [[buffer(3)]],
    device half * dst [[buffer(4)]], constant GemmArgs & args [[buffer(5)]],
    threadgroup half * shmem [[threadgroup(0)]],
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]])
{ gemm_split_q8_0_impl<half>(sqs, sds, src1, bias, dst, args, shmem, tgpig, tiitg, sgitg); }

kernel void gemm_split_q8_0_to_f32(
    device const int8_t * sqs [[buffer(0)]], device const half * sds [[buffer(1)]],
    device const half * src1 [[buffer(2)]], device const float * bias [[buffer(3)]],
    device float * dst [[buffer(4)]], constant GemmArgs & args [[buffer(5)]],
    threadgroup half * shmem [[threadgroup(0)]],
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]])
{ gemm_split_q8_0_impl<float>(sqs, sds, src1, bias, dst, args, shmem, tgpig, tiitg, sgitg); }

kernel void gemm_split_q8_0_nr32_m16_to_f16(
    device const int8_t * sqs [[buffer(0)]], device const half * sds [[buffer(1)]],
    device const half * src1 [[buffer(2)]], device const float * bias [[buffer(3)]],
    device half * dst [[buffer(4)]], constant GemmArgs & args [[buffer(5)]],
    threadgroup half * shmem [[threadgroup(0)]],
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]])
{ gemm_split_q8_0_nr32_m16_impl<half>(sqs, sds, src1, bias, dst, args, shmem, tgpig, tiitg, sgitg); }

kernel void gemm_split_q8_0_nr32_m16_to_f32(
    device const int8_t * sqs [[buffer(0)]], device const half * sds [[buffer(1)]],
    device const half * src1 [[buffer(2)]], device const float * bias [[buffer(3)]],
    device float * dst [[buffer(4)]], constant GemmArgs & args [[buffer(5)]],
    threadgroup half * shmem [[threadgroup(0)]],
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]])
{ gemm_split_q8_0_nr32_m16_impl<float>(sqs, sds, src1, bias, dst, args, shmem, tgpig, tiitg, sgitg); }

kernel void gemm_split_q8_0_nr32_m24_to_f16(
    device const int8_t * sqs [[buffer(0)]], device const half * sds [[buffer(1)]],
    device const half * src1 [[buffer(2)]], device const float * bias [[buffer(3)]],
    device half * dst [[buffer(4)]], constant GemmArgs & args [[buffer(5)]],
    threadgroup half * shmem [[threadgroup(0)]],
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]])
{ gemm_split_q8_0_nr32_m24_impl<half>(sqs, sds, src1, bias, dst, args, shmem, tgpig, tiitg, sgitg); }

kernel void gemm_split_q8_0_nr32_m24_to_f32(
    device const int8_t * sqs [[buffer(0)]], device const half * sds [[buffer(1)]],
    device const half * src1 [[buffer(2)]], device const float * bias [[buffer(3)]],
    device float * dst [[buffer(4)]], constant GemmArgs & args [[buffer(5)]],
    threadgroup half * shmem [[threadgroup(0)]],
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]])
{ gemm_split_q8_0_nr32_m24_impl<float>(sqs, sds, src1, bias, dst, args, shmem, tgpig, tiitg, sgitg); }

#define DEF_SQ8_SG1(NAME, OUTT, NTM, NTN) \
kernel void NAME( \
    device const int8_t * sqs [[buffer(0)]], device const half * sds [[buffer(1)]], \
    device const half * src1 [[buffer(2)]], device const float * bias [[buffer(3)]], \
    device OUTT * dst [[buffer(4)]], constant GemmArgs & args [[buffer(5)]], \
    threadgroup half * shmem [[threadgroup(0)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) \
{ gemm_split_q8_0_sg1_impl<OUTT, NTM, NTN>(sqs, sds, src1, bias, dst, args, shmem, tgpig, tiisg); }

DEF_SQ8_SG1(gemm_sq8_sg1_m8_n8_f16,   half,  1, 1)
DEF_SQ8_SG1(gemm_sq8_sg1_m8_n8_f32,   float, 1, 1)
DEF_SQ8_SG1(gemm_sq8_sg1_m8_n16_f16,  half,  1, 2)
DEF_SQ8_SG1(gemm_sq8_sg1_m8_n16_f32,  float, 1, 2)
DEF_SQ8_SG1(gemm_sq8_sg1_m16_n8_f16,  half,  2, 1)
DEF_SQ8_SG1(gemm_sq8_sg1_m16_n8_f32,  float, 2, 1)
DEF_SQ8_SG1(gemm_sq8_sg1_m16_n16_f16, half,  2, 2)
DEF_SQ8_SG1(gemm_sq8_sg1_m16_n16_f32, float, 2, 2)
DEF_SQ8_SG1(gemm_sq8_sg1_m24_n8_f16,  half,  3, 1)
DEF_SQ8_SG1(gemm_sq8_sg1_m24_n8_f32,  float, 3, 1)
DEF_SQ8_SG1(gemm_sq8_sg1_m24_n16_f16, half,  3, 2)
DEF_SQ8_SG1(gemm_sq8_sg1_m24_n16_f32, float, 3, 2)
#undef DEF_SQ8_SG1

kernel void gemm_split_q8_0_smallm_to_f16(
    device const int8_t * sqs [[buffer(0)]], device const half * sds [[buffer(1)]],
    device const half * src1 [[buffer(2)]], device const float * bias [[buffer(3)]],
    device half * dst [[buffer(4)]], constant GemmArgs & args [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]], uint tiisg [[thread_index_in_simdgroup]])
{ threadgroup float sh[32]; gemm_split_q8_0_smallm_impl<half>(sqs, sds, src1, bias, dst, args, sh, tgid, sgitg, tiisg); }

kernel void gemm_split_q8_0_smallm_to_f32(
    device const int8_t * sqs [[buffer(0)]], device const half * sds [[buffer(1)]],
    device const half * src1 [[buffer(2)]], device const float * bias [[buffer(3)]],
    device float * dst [[buffer(4)]], constant GemmArgs & args [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]], uint tiisg [[thread_index_in_simdgroup]])
{ threadgroup float sh[32]; gemm_split_q8_0_smallm_impl<float>(sqs, sds, src1, bias, dst, args, sh, tgid, sgitg, tiisg); }

kernel void gemm_q4_0_to_f16(
    device const block_q4_0 * src0 [[buffer(0)]], device const half * src1 [[buffer(1)]],
    device const float * bias [[buffer(2)]], device half * dst [[buffer(3)]],
    constant GemmArgs & args [[buffer(4)]], threadgroup half * shmem [[threadgroup(0)]],
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]])
{ gemm_q4_0_impl<half>(src0, src1, bias, dst, args, shmem, tgpig, tiitg, sgitg); }

kernel void gemm_q4_0_to_f32(
    device const block_q4_0 * src0 [[buffer(0)]], device const half * src1 [[buffer(1)]],
    device const float * bias [[buffer(2)]], device float * dst [[buffer(3)]],
    constant GemmArgs & args [[buffer(4)]], threadgroup half * shmem [[threadgroup(0)]],
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]])
{ gemm_q4_0_impl<float>(src0, src1, bias, dst, args, shmem, tgpig, tiitg, sgitg); }

// ============================================================================
// 3. Fused Encoder Elementwise, Optimized FlashAttention-96, Cached Conformer Conv
// ============================================================================

struct RmsArgs {
    uint rows;
    uint D;
    float eps;
};

kernel void rmsnorm_f32_to_f16(
    device const float * x   [[buffer(0)]],
    device const float * w   [[buffer(1)]],
    device       half  * out [[buffer(2)]],
    constant RmsArgs   & args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tiitg [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]])
{
    if (tgid >= args.rows) return;
    device const float4 * xr4 = (device const float4 *)(x + tgid * args.D);
    device const float4 * wr4 = (device const float4 *)w;
    device       half4  * yr4 = (device       half4 *)(out + tgid * args.D);
    const uint D4 = args.D >> 2;

    float sum = 0.0f;
    for (uint i = tiitg; i < D4; i += 128) {
        float4 v = xr4[i];
        sum += dot(v, v);
    }
    sum = simd_sum(sum);
    threadgroup float sg_sums[4];
    if (tiisg == 0) sg_sums[sgitg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3]) / float(args.D) + args.eps);
    for (uint i = tiitg; i < D4; i += 128) {
        yr4[i] = half4(xr4[i] * inv * wr4[i]);
    }
}

struct SwigluArgs {
    uint rows;
    uint dff;
};

kernel void swiglu_f16(
    device const half * gu  [[buffer(0)]],
    device       half * out [[buffer(1)]],
    constant SwigluArgs & args [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c4 = gid.x;
    uint r  = gid.y;
    const uint dff4 = args.dff >> 2;
    if (c4 >= dff4 || r >= args.rows) return;
    device const half4 * g4 = (device const half4 *)(gu + r * (2 * args.dff));
    device const half4 * u4 = (device const half4 *)(gu + r * (2 * args.dff) + args.dff);
    float4 g = float4(g4[c4]);
    float4 u = float4(u4[c4]);
    float4 s = (g / (1.0f + exp(-g))) * u;
    ((device half4 *)(out + r * args.dff))[c4] = half4(s);
}

struct EncQkvSplitArgs {
    uint T;
    uint nh;
    uint hd;
    float eps;
    float log2_theta;
};

kernel void enc_qk_norm_rope_split(
    device const half  * qkv    [[buffer(0)]],
    device const float * q_norm [[buffer(1)]],
    device const float * k_norm [[buffer(2)]],
    device       half  * Q_out  [[buffer(3)]],
    device       half  * K_out  [[buffer(4)]],
    device       half  * V_out  [[buffer(5)]],
    constant EncQkvSplitArgs & args [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tiisg [[thread_index_in_simdgroup]])
{
    const uint h  = tgid.x;
    const uint t  = tgid.y;
    const uint nh = args.nh;
    const uint hd = args.hd;
    const uint d  = nh * hd;
    if (h >= nh || t >= args.T) return;

    const uint half_hd = hd >> 1;
    device const half * q_in = qkv + t * (3 * d) + h * hd;
    device const half * k_in = qkv + t * (3 * d) + d + h * hd;
    device const half * v_in = qkv + t * (3 * d) + 2 * d + h * hd;

    device half * q_dst = Q_out + (h * args.T + t) * hd;
    device half * k_dst = K_out + (h * args.T + t) * hd;
    device half * v_dst = V_out + (h * args.T + t) * hd;

    float q_ss = 0.0f, k_ss = 0.0f;
    for (uint i = tiisg; i < hd; i += 32) {
        float qv = float(q_in[i]);
        float kv = float(k_in[i]);
        q_ss += qv * qv;
        k_ss += kv * kv;
        v_dst[i] = v_in[i];
    }
    float q_inv = rsqrt(simd_sum(q_ss) / float(hd) + args.eps);
    float k_inv = rsqrt(simd_sum(k_ss) / float(hd) + args.eps);

    for (uint i = tiisg; i < half_hd; i += 32) {
        float q0 = float(q_in[i]) * q_inv * q_norm[i];
        float q1 = float(q_in[i + half_hd]) * q_inv * q_norm[i + half_hd];
        float k0 = float(k_in[i]) * k_inv * k_norm[i];
        float k1 = float(k_in[i + half_hd]) * k_inv * k_norm[i + half_hd];

        float angle = float(t) * rope_inv_freq(args.log2_theta, i, hd);
        float ca = cos(angle);
        float sa = sin(angle);

        q_dst[i]           = half(q0 * ca - q1 * sa);
        q_dst[i + half_hd] = half(q1 * ca + q0 * sa);
        k_dst[i]           = half(k0 * ca - k1 * sa);
        k_dst[i + half_hd] = half(k1 * ca + k0 * sa);
    }
}

struct EncAttnArgs {
    uint T;
    uint T_valid;
    uint nh;
    uint hd;
    float scale;
};

// OPTIMIZED TILED FlashAttention v2 for hd=96:
// - Single shared KVs buffer (12.6 KB total shmem -> 2x threadgroup occupancy!)
// - Native single-cycle exp2 (pre-scaled by LOG2E)
// - +8 shared-memory stride padding (HD_PAD=104) to eliminate bank conflicts
// - Zero-cost rescale skip when all 8 rows have alpha == 1.0f
// - 4-tile batched rescale & 4-tile batched output store!
kernel void enc_flash_attn_tiled96(
    device const half * Q [[buffer(0)]], // [nh, T, 96]
    device const half * K [[buffer(1)]], // [nh, T, 96]
    device const half * V [[buffer(2)]], // [nh, T, 96]
    device       half * O [[buffer(3)]], // [T, nh * 96]
    constant EncAttnArgs & args [[buffer(4)]],
    uint2  tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]],
    ushort tiisg [[thread_index_in_simdgroup]])
{
    constexpr uint HD     = 96;
    constexpr uint HD_PAD = 104;
    constexpr uint BQ     = 32;
    constexpr uint BK     = 32;

    const uint h   = tgpig.x;
    const uint tq0 = tgpig.y * BQ;
    const uint T   = args.T;
    const uint Tv  = args.T_valid;
    if (h >= args.nh || tq0 >= T) return;

    const uint base = h * T * HD;
    const float scale_log2 = args.scale * LOG2E;

    // 12.6 KB total shared memory -> doubles Apple GPU threadgroup occupancy!
    threadgroup half  KVs[BK * HD_PAD];
    threadgroup float Ss[4 * 256];
    threadgroup half  Ps[4 * 256];

    // Stage Q into KVs once, load into q_frag[12] registers, then reuse KVs for K and V!
    {
        const uint total_v4 = (BQ * HD) / 4; // 768
        for (uint idx = tiitg; idx < total_v4; idx += 128) {
            uint row  = idx / 24;
            uint col4 = idx % 24;
            uint g_row = tq0 + row;
            half4 val = (g_row < T)
                ? half4(float4(((device const half4 *)(Q + base + g_row * HD))[col4]) * scale_log2)
                : half4(0);
            ((threadgroup half4 *)(KVs + row * HD_PAD))[col4] = val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 q_frag[12];
    #pragma unroll
    for (int d = 0; d < 12; ++d) {
        simdgroup_load(q_frag[d], KVs + (sgitg * 8) * HD_PAD + d * 8, HD_PAD);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[12];
    #pragma unroll
    for (int d = 0; d < 12; ++d) {
        acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    threadgroup float m_row[4 * 8];
    threadgroup float l_row[4 * 8];
    threadgroup float rescale_row[4 * 8];
    if (tiisg < 8) {
        m_row[sgitg * 8 + tiisg] = NEG_INF;
        l_row[sgitg * 8 + tiisg] = 0.0f;
    }

    threadgroup float * my_S  = Ss + sgitg * 256;
    threadgroup half  * my_P  = Ps + sgitg * 256;
    threadgroup float * my_m  = m_row + sgitg * 8;
    threadgroup float * my_l  = l_row + sgitg * 8;
    threadgroup float * my_rs = rescale_row + sgitg * 8;

    for (uint tk0 = 0; tk0 < Tv; tk0 += BK) {
        const uint total_v4 = (BK * HD) / 4; // 768
        for (uint idx = tiitg; idx < total_v4; idx += 128) {
            uint row  = idx / 24;
            uint col4 = idx % 24;
            uint g_row = tk0 + row;
            ((threadgroup half4 *)(KVs + row * HD_PAD))[col4] = (g_row < Tv)
                ? ((device const half4 *)(K + base + g_row * HD))[col4] : half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S[8, 32] = Q[8, 96] * K[32, 96]^T
        simdgroup_float8x8 s_mat[4];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            s_mat[b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        #pragma unroll
        for (int d = 0; d < 12; ++d) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                simdgroup_half8x8 kf;
                simdgroup_load(kf, KVs + (b * 8) * HD_PAD + d * 8, HD_PAD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_mat[b], q_frag[d], kf, s_mat[b]);
            }
        }
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            simdgroup_store(s_mat[b], my_S + b * 8, BK);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load V into KVs (overlapped before barrier with online softmax!)
        for (uint idx = tiitg; idx < total_v4; idx += 128) {
            uint row  = idx / 24;
            uint col4 = idx % 24;
            uint g_row = tk0 + row;
            ((threadgroup half4 *)(KVs + row * HD_PAD))[col4] = (g_row < Tv)
                ? ((device const half4 *)(V + base + g_row * HD))[col4] : half4(0);
        }

        // Online softmax with native exp2 + fast skip-rescale detection!
        bool any_rescale = false;
        for (uint r = 0; r < 8; ++r) {
            uint gk = tk0 + tiisg;
            float s = (gk < Tv) ? my_S[r * BK + tiisg] : NEG_INF;
            float r_max = simd_max(s);
            float m_old = my_m[r];
            float m_new = max(m_old, r_max);
            float p = (gk < Tv) ? exp2(s - m_new) : 0.0f;
            float r_sum = simd_sum(p);
            bool  had_old = (m_old > NEG_INF_THR);
            float alpha = had_old ? ((m_new == m_old) ? 1.0f : exp2(m_old - m_new)) : 0.0f;
            if (m_new > m_old && had_old) any_rescale = true;
            my_P[r * BK + tiisg] = half(p);
            if (tiisg == 0) {
                my_m[r] = m_new;
                my_l[r] = my_l[r] * alpha + r_sum;
                my_rs[r] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale acc[0..11] ONLY when at least 1 row updated m_max, 4 tiles per batch!
        if (tk0 > 0 && any_rescale) {
            #pragma unroll
            for (int d0 = 0; d0 < 12; d0 += 4) {
                simdgroup_store(acc[d0 + 0], my_S + 0,   8);
                simdgroup_store(acc[d0 + 1], my_S + 64,  8);
                simdgroup_store(acc[d0 + 2], my_S + 128, 8);
                simdgroup_store(acc[d0 + 3], my_S + 192, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint e = tiisg; e < 256; e += 32) {
                    my_S[e] *= my_rs[(e & 63) >> 3];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_load(acc[d0 + 0], my_S + 0,   8);
                simdgroup_load(acc[d0 + 1], my_S + 64,  8);
                simdgroup_load(acc[d0 + 2], my_S + 128, 8);
                simdgroup_load(acc[d0 + 3], my_S + 192, 8);
            }
        }

        // Accumulate O[8, 96] += P[8, 32] * V[32, 96]
        simdgroup_half8x8 p_frag[4];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            simdgroup_load(p_frag[b], my_P + b * 8, BK);
        }
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            #pragma unroll
            for (int d = 0; d < 12; ++d) {
                simdgroup_half8x8 vf;
                simdgroup_load(vf, KVs + (b * 8) * HD_PAD + d * 8, HD_PAD);
                simdgroup_multiply_accumulate(acc[d], p_frag[b], vf, acc[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Batched 4-tile normalization & output store (3 barriers instead of 12!)
    #pragma unroll
    for (int d0 = 0; d0 < 12; d0 += 4) {
        simdgroup_store(acc[d0 + 0], my_S + 0,   8);
        simdgroup_store(acc[d0 + 1], my_S + 64,  8);
        simdgroup_store(acc[d0 + 2], my_S + 128, 8);
        simdgroup_store(acc[d0 + 3], my_S + 192, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tiisg; e < 256; e += 32) {
            uint td = e >> 6;
            uint le = e & 63;
            uint r  = le >> 3;
            uint c  = le & 7;
            uint tq = tq0 + sgitg * 8 + r;
            if (tq < T) {
                float inv_l = (my_l[r] > 0.0f) ? (1.0f / my_l[r]) : 0.0f;
                O[tq * (args.nh * HD) + h * HD + (d0 + td) * 8 + c] = half(my_S[e] * inv_l);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void enc_flash_attn_generic(
    device const half * Q [[buffer(0)]],
    device const half * K [[buffer(1)]],
    device const half * V [[buffer(2)]],
    device       half * O [[buffer(3)]],
    constant EncAttnArgs & args [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tiisg [[thread_index_in_simdgroup]])
{
    const uint h  = tgid.x;
    const uint tq = tgid.y;
    const uint T  = args.T;
    const uint Tv = args.T_valid;
    const uint hd = args.hd;
    if (h >= args.nh || tq >= T) return;

    const uint base = h * T * hd;
    device const half * q_row = Q + base + tq * hd;
    const float sc2 = args.scale * LOG2E;

    float qv[4] = {0, 0, 0, 0};
    float ov[4] = {0, 0, 0, 0};
    for (uint u = 0; u < 4; ++u) {
        uint idx = tiisg + u * 32;
        if (idx < hd) qv[u] = float(q_row[idx]) * sc2;
    }

    float m_max = NEG_INF;
    float l_sum = 0.0f;
    device const half * k_ptr = K + base;
    device const half * v_ptr = V + base;
    for (uint tk = 0; tk < Tv; ++tk) {
        device const half * kr = k_ptr + tk * hd;
        device const half * vr = v_ptr + tk * hd;
        float dot_p = 0.0f;
        for (uint u = 0; u < 4; ++u) {
            uint idx = tiisg + u * 32;
            if (idx < hd) dot_p += qv[u] * float(kr[idx]);
        }
        float s = simd_sum(dot_p);
        float m_new = max(m_max, s);
        float alpha = (m_max <= NEG_INF_THR) ? 0.0f : exp2(m_max - m_new);
        float p = exp2(s - m_new);
        l_sum = l_sum * alpha + p;
        for (uint u = 0; u < 4; ++u) {
            uint idx = tiisg + u * 32;
            if (idx < hd) ov[u] = ov[u] * alpha + p * float(vr[idx]);
        }
        m_max = m_new;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device half * o_row = O + tq * (args.nh * hd) + h * hd;
    for (uint u = 0; u < 4; ++u) {
        uint idx = tiisg + u * 32;
        if (idx < hd) o_row[idx] = half(ov[u] * inv_l);
    }
}

struct ConfConvArgs {
    uint T;
    uint T_valid;
    uint d;
    uint kc;
};

kernel void conformer_conv_fused(
    device const half  * pw1  [[buffer(0)]],
    device const float * dw_w [[buffer(1)]],
    device const float * dw_b [[buffer(2)]],
    device       half  * out  [[buffer(3)]],
    constant ConfConvArgs & args [[buffer(4)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint2 tid   [[thread_position_in_threadgroup]])
{
    constexpr uint BC = 32;
    constexpr uint BT = 8;
    constexpr int  HALF_K = 4;

    const uint c0 = tgid.x * BC;
    const uint t0 = tgid.y * BT;
    const uint c  = c0 + tid.x;
    const uint d  = args.d;
    const uint T  = args.T;

    threadgroup float tile[(BT + 8) * BC];

    for (uint row = tid.y; row < BT + 8; row += BT) {
        int it = int(t0) + int(row) - HALF_K;
        float g = 0.0f;
        if (c < d && it >= 0 && it < int(args.T_valid)) {
            uint base = uint(it) * (2 * d);
            float a = float(pw1[base + c]);
            float b = float(pw1[base + d + c]);
            g = a / (1.0f + exp(-b));
        }
        tile[row * BC + tid.x] = g;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = t0 + tid.y;
    if (c >= d || t >= T) return;

    device const float * wk = dw_w + c * 9;
    float acc = dw_b[c];
    #pragma unroll
    for (uint k = 0; k < 9; ++k) {
        acc += tile[(tid.y + k) * BC + tid.x] * wk[k];
    }
    out[t * d + c] = half(silu_f32(acc));
}

struct CrossKvArgs {
    uint T_valid;
    uint nh;
    uint hd;
    float eps;
};

kernel void cross_kv_norm_transpose(
    device const half  * k_raw  [[buffer(0)]],
    device const half  * v_raw  [[buffer(1)]],
    device const float * k_norm [[buffer(2)]],
    device       half  * k_dst  [[buffer(3)]],
    device       half  * v_dst  [[buffer(4)]],
    constant CrossKvArgs & args [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tiisg [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint t = tgid.y;
    const uint nh = args.nh;
    const uint hd = args.hd;
    if (h >= nh || t >= args.T_valid) return;

    device const half4  * ki4 = (device const half4 *)(k_raw + t * (nh * hd) + h * hd);
    device const half4  * vi4 = (device const half4 *)(v_raw + t * (nh * hd) + h * hd);
    device const float4 * kn4 = (device const float4 *)k_norm;
    device       half4  * ko4 = (device       half4 *)(k_dst + (h * args.T_valid + t) * hd);
    device       half4  * vo4 = (device       half4 *)(v_dst + (h * args.T_valid + t) * hd);
    const uint hd4 = hd >> 2;

    float ss = 0.0f;
    float4 kv_reg = float4(0);
    if (tiisg < hd4) {
        kv_reg = float4(ki4[tiisg]);
        ss = dot(kv_reg, kv_reg);
        vo4[tiisg] = vi4[tiisg];
    }
    float inv = rsqrt(simd_sum(ss) / float(hd) + args.eps);
    if (tiisg < hd4) {
        ko4[tiisg] = half4(kv_reg * inv * kn4[tiisg]);
    }
}

// ============================================================================
// 4. Decoder Batched Prefill / Speculative Verify Kernels
// ============================================================================
)METAL";

static const char * kCohereV2MetalSourcePart2 = R"METAL(

struct EmbedArgs {
    uint n_tok;
    uint D;
};

kernel void embed_split_q8_0_batched(
    device const int8_t * emb_qs [[buffer(0)]],
    device const half   * emb_ds [[buffer(1)]],
    device const int    * toks   [[buffer(2)]],
    device       float  * out    [[buffer(3)]],
    constant EmbedArgs  & args   [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= args.D || r >= args.n_tok) return;
    const uint nb = args.D >> 5;
    const uint tid = uint(toks[r]);
    out[r * args.D + c] = float(emb_qs[tid * args.D + c]) * float(emb_ds[tid * nb + (c >> 5)]);
}

kernel void embed_q4_0_batched(
    device const block_q4_0 * emb  [[buffer(0)]],
    device const int        * toks [[buffer(1)]],
    device       float      * out  [[buffer(2)]],
    constant EmbedArgs      & args [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= args.D || r >= args.n_tok) return;
    const uint nb = args.D >> 5;
    const int tid = toks[r];
    device const block_q4_0 * blk = emb + uint(tid) * nb + (c >> 5);
    const uint j = c & 31;
    int q = (j < 16) ? (int(blk->qs[j] & 0x0F) - 8) : (int(blk->qs[j - 16] >> 4) - 8);
    out[r * args.D + c] = float(q) * float(blk->d);
}

struct DecBatchSelfArgs {
    uint n_tok;
    uint pos0;
    uint H;
    uint Hkv;
    uint hd;
    uint cap;
    float eps;
    float log2_theta;
    float scale;
};

kernel void dec_batch_qkv_prep(
    device const half  * qkv     [[buffer(0)]],
    device const float * q_norm  [[buffer(1)]],
    device const float * k_norm  [[buffer(2)]],
    device       half  * Q_buf   [[buffer(3)]],
    device       half  * K_cache [[buffer(4)]],
    device       half  * V_cache [[buffer(5)]],
    constant DecBatchSelfArgs & args [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tiisg [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (t >= args.n_tok) return;

    const uint H = args.H, Hkv = args.Hkv, hd = args.hd;
    const uint half_hd = hd >> 1;
    const uint row_stride = (H + 2 * Hkv) * hd;
    const uint pos = args.pos0 + t;

    if (h < H) {
        device const half * qi = qkv + t * row_stride + h * hd;
        device       half * qo = Q_buf + (h * args.n_tok + t) * hd;
        float ss = 0.0f;
        for (uint i = tiisg; i < hd; i += 32) { float v = float(qi[i]); ss += v * v; }
        float inv = rsqrt(simd_sum(ss) / float(hd) + args.eps);
        for (uint i = tiisg; i < half_hd; i += 32) {
            float x0 = float(qi[i]) * inv * q_norm[i];
            float x1 = float(qi[i + half_hd]) * inv * q_norm[i + half_hd];
            float angle = float(pos) * rope_inv_freq(args.log2_theta, i, hd);
            float ca = cos(angle), sa = sin(angle);
            qo[i]           = half(x0 * ca - x1 * sa);
            qo[i + half_hd] = half(x1 * ca + x0 * sa);
        }
    } else if (h < H + Hkv) {
        const uint hk = h - H;
        device const half * ki = qkv + t * row_stride + (H + hk) * hd;
        device const half * vi = qkv + t * row_stride + (H + Hkv + hk) * hd;
        device       half * ko = K_cache + (hk * args.cap + pos) * hd;
        device       half * vo = V_cache + (hk * args.cap + pos) * hd;
        float ss = 0.0f;
        for (uint i = tiisg; i < hd; i += 32) {
            float v = float(ki[i]);
            ss += v * v;
            vo[i] = vi[i];
        }
        float inv = rsqrt(simd_sum(ss) / float(hd) + args.eps);
        for (uint i = tiisg; i < half_hd; i += 32) {
            float x0 = float(ki[i]) * inv * k_norm[i];
            float x1 = float(ki[i + half_hd]) * inv * k_norm[i + half_hd];
            float angle = float(pos) * rope_inv_freq(args.log2_theta, i, hd);
            float ca = cos(angle), sa = sin(angle);
            ko[i]           = half(x0 * ca - x1 * sa);
            ko[i + half_hd] = half(x1 * ca + x0 * sa);
        }
    }
}

kernel void dec_batch_self_attn(
    device const half * Q_buf   [[buffer(0)]],
    device const half * K_cache [[buffer(1)]],
    device const half * V_cache [[buffer(2)]],
    device       half * O_out   [[buffer(3)]],
    constant DecBatchSelfArgs & args [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tiisg [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint t = tgid.y;
    const uint H = args.H, Hkv = args.Hkv, hd = args.hd;
    if (h >= H || t >= args.n_tok) return;

    const uint hk = h / (H / Hkv);
    const uint n_kv = args.pos0 + t + 1;
    const uint hd4 = hd >> 2;
    device const half4 * qr4 = (device const half4 *)(Q_buf + (h * args.n_tok + t) * hd);

    float4 qv = (tiisg < hd4) ? float4(qr4[tiisg]) * (args.scale * LOG2E) : float4(0);
    float4 ov = float4(0);
    float m_max = NEG_INF;
    float l_sum = 0.0f;

    device const half4 * kb4 = (device const half4 *)(K_cache + hk * args.cap * hd);
    device const half4 * vb4 = (device const half4 *)(V_cache + hk * args.cap * hd);
    for (uint p = 0; p < n_kv; ++p) {
        float dp = (tiisg < hd4) ? dot(qv, float4(kb4[p * hd4 + tiisg])) : 0.0f;
        float s = simd_sum(dp);
        float m_new = max(m_max, s);
        float alpha = (m_max <= NEG_INF_THR) ? 0.0f : exp2(m_max - m_new);
        float pr = exp2(s - m_new);
        l_sum = l_sum * alpha + pr;
        if (tiisg < hd4) ov = ov * alpha + pr * float4(vb4[p * hd4 + tiisg]);
        m_max = m_new;
    }

    if (tiisg < hd4) {
        ((device half4 *)(O_out + t * (H * hd) + h * hd))[tiisg] = half4(ov * (1.0f / l_sum));
    }
}

struct DecBatchCrossArgs {
    uint n_tok;
    uint T_valid;
    uint H;
    uint hd;
    float eps;
    float scale;
};

kernel void dec_batch_cross_attn(
    device const half  * q_in   [[buffer(0)]],
    device const float * q_norm [[buffer(1)]],
    device const half  * Kc     [[buffer(2)]],
    device const half  * Vc     [[buffer(3)]],
    device       half  * O_out  [[buffer(4)]],
    constant DecBatchCrossArgs & args [[buffer(5)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  sgitg [[simdgroup_index_in_threadgroup]],
    uint  tiisg [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint t = tgid.y;
    const uint H = args.H, hd = args.hd, Tv = args.T_valid;
    const uint hd4 = hd >> 2;
    if (h >= H || t >= args.n_tok) return;

    device const half4  * qi4 = (device const half4 *)(q_in + t * (H * hd) + h * hd);
    device const float4 * qn4 = (device const float4 *)q_norm;

    float4 qv = (tiisg < hd4) ? float4(qi4[tiisg]) : float4(0);
    float ss = dot(qv, qv);
    float inv = rsqrt(simd_sum(ss) / float(hd) + args.eps) * (args.scale * LOG2E);
    if (tiisg < hd4) qv = qv * inv * qn4[tiisg];

    float4 ov = float4(0);
    float m_max = NEG_INF;
    float l_sum = 0.0f;
    device const half4 * kb4 = (device const half4 *)(Kc + h * Tv * hd);
    device const half4 * vb4 = (device const half4 *)(Vc + h * Tv * hd);
    for (uint tk = sgitg; tk < Tv; tk += 4) {
        float dp = (tiisg < hd4) ? dot(qv, float4(kb4[tk * hd4 + tiisg])) : 0.0f;
        float s = simd_sum(dp);
        float m_new = max(m_max, s);
        float alpha = (m_max <= NEG_INF_THR) ? 0.0f : exp2(m_max - m_new);
        float pr = exp2(s - m_new);
        l_sum = l_sum * alpha + pr;
        if (tiisg < hd4) ov = ov * alpha + pr * float4(vb4[tk * hd4 + tiisg]);
        m_max = m_new;
    }

    threadgroup float  sm[4];
    threadgroup float  sl[4];
    threadgroup float4 so[4 * 32];
    if (tiisg == 0) { sm[sgitg] = m_max; sl[sgitg] = l_sum; }
    if (tiisg < hd4) so[sgitg * 32 + tiisg] = ov;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0 && tiisg < hd4) {
        float gm = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
        float w0 = (sm[0] <= NEG_INF_THR) ? 0.0f : exp2(sm[0] - gm);
        float w1 = (sm[1] <= NEG_INF_THR) ? 0.0f : exp2(sm[1] - gm);
        float w2 = (sm[2] <= NEG_INF_THR) ? 0.0f : exp2(sm[2] - gm);
        float w3 = (sm[3] <= NEG_INF_THR) ? 0.0f : exp2(sm[3] - gm);
        float gl = sl[0] * w0 + sl[1] * w1 + sl[2] * w2 + sl[3] * w3;
        float4 go = so[0 * 32 + tiisg] * w0 + so[1 * 32 + tiisg] * w1
                  + so[2 * 32 + tiisg] * w2 + so[3 * 32 + tiisg] * w3;
        ((device half4 *)(O_out + t * (H * hd) + h * hd))[tiisg] = half4(go * (1.0f / gl));
    }
}

struct ArgmaxArgs {
    uint rows;
    uint V;
};

kernel void argmax_rows_f32(
    device const float * logits [[buffer(0)]],
    device       int   * out    [[buffer(1)]],
    constant ArgmaxArgs & args  [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tiitg [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]])
{
    if (tgid >= args.rows) return;
    device const float * row = logits + tgid * args.V;
    float best_v = NEG_INF;
    int   best_i = 0;
    for (uint i = tiitg; i < args.V; i += 256) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = int(i); }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        int   oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    threadgroup float sv[8];
    threadgroup int   si[8];
    if (tiisg == 0) { sv[sgitg] = best_v; si[sgitg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiitg == 0) {
        float bv = sv[0]; int bi = si[0];
        for (int k = 1; k < 8; ++k) {
            if (sv[k] > bv || (sv[k] == bv && si[k] < bi)) { bv = sv[k]; bi = si[k]; }
        }
        out[tgid] = bi;
    }
}

// ============================================================================
// 5. GPU-Autonomous Multi-Step Decode Kernels (165+ GB/s Split-Q8_0 char4 GEMV!)
// ============================================================================

kernel void dec_step_embed_split_q8_0(
    device const int8_t      * emb_qs [[buffer(0)]],
    device const half        * emb_ds [[buffer(1)]],
    device const DecodeState * state  [[buffer(2)]],
    device       float       * out    [[buffer(3)]],
    constant uint            & D      [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (state->done != 0 || gid >= D) return;
    const uint nb = D >> 5;
    const uint tid = uint(state->cur_token);
    out[gid] = float(emb_qs[tid * D + gid]) * float(emb_ds[tid * nb + (gid >> 5)]);
}

kernel void dec_step_embed_q4_0(
    device const block_q4_0  * emb   [[buffer(0)]],
    device const DecodeState * state [[buffer(1)]],
    device       float       * out   [[buffer(2)]],
    constant uint            & D     [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (state->done != 0 || gid >= D) return;
    const uint nb = D >> 5;
    const int tid = state->cur_token;
    device const block_q4_0 * blk = emb + uint(tid) * nb + (gid >> 5);
    const uint j = gid & 31;
    int q = (j < 16) ? (int(blk->qs[j] & 0x0F) - 8) : (int(blk->qs[j - 16] >> 4) - 8);
    out[gid] = float(q) * float(blk->d);
}

kernel void dec_step_rmsnorm(
    device const float       * x     [[buffer(0)]],
    device const float       * w     [[buffer(1)]],
    device       half        * out   [[buffer(2)]],
    device const DecodeState * state [[buffer(3)]],
    constant RmsArgs         & args  [[buffer(4)]],
    uint tiitg [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]])
{
    if (state->done != 0) return;
    device const float4 * xr4 = (device const float4 *)x;
    device const float4 * wr4 = (device const float4 *)w;
    device       half4  * yr4 = (device       half4 *)out;
    const uint D4 = args.D >> 2;
    float sum = 0.0f;
    for (uint i = tiitg; i < D4; i += 128) {
        float4 v = xr4[i];
        sum += dot(v, v);
    }
    sum = simd_sum(sum);
    threadgroup float sg_sums[4];
    if (tiisg == 0) sg_sums[sgitg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3]) / float(args.D) + args.eps);
    for (uint i = tiitg; i < D4; i += 128) {
        yr4[i] = half4(xr4[i] * inv * wr4[i]);
    }
}

struct GemvStepArgs {
    uint N;
    uint K;
    uint add_res;
    float eps;
};

// 145+ GB/s ZERO-BARRIER 4-SG Split-Q8_0 GEMV (8 rows/TG, 16B/lane!)
template<typename OutT>
inline void gemv_split_q8_0_step_impl(
    device const int8_t      * A_qs,
    device const half        * A_ds,
    device const half        * x,
    device       OutT        * y,
    device const DecodeState * state,
    constant GemvStepArgs    & args,
    uint tgid, uint sgitg, uint tiisg)
{
    if (state->done != 0) return;
    constexpr uint NR0 = 2;

    const uint N  = args.N;
    const uint K  = args.K;
    const uint nb = K >> 5;
    const uint r0 = (tgid * 4 + sgitg) * NR0;

    const uint ix = tiisg >> 1; // 0..15 blocks per SG
    const uint il = tiisg & 1;  // 0..1 -> 16 contiguous int8s = 4 char4s!

    float sumf[NR0] = { 0.0f, 0.0f };
    for (uint ib = ix; ib < nb; ib += 16) {
        const uint k_off = ib * 32 + il * 16;
        device const half4 * x4 = (device const half4 *)(x + k_off);
        float4 x0 = float4(x4[0]), x1 = float4(x4[1]), x2 = float4(x4[2]), x3 = float4(x4[3]);

        #pragma unroll
        for (uint row = 0; row < NR0; ++row) {
            uint gr = r0 + row;
            if (gr < N) {
                device const char4 * q4 = (device const char4 *)(A_qs + gr * K + k_off);
                float d = float(A_ds[gr * nb + ib]);
                float sumq = dot(float4(q4[0]), x0) + dot(float4(q4[1]), x1)
                           + dot(float4(q4[2]), x2) + dot(float4(q4[3]), x3);
                sumf[row] += sumq * d;
            }
        }
    }

    #pragma unroll
    for (uint row = 0; row < NR0; ++row) {
        float s = simd_sum(sumf[row]);
        if (tiisg == 0 && r0 + row < N) {
            uint gr = r0 + row;
            if (args.add_res) y[gr] = OutT(float(y[gr]) + s);
            else              y[gr] = OutT(s);
        }
    }
}

// FUSED RMSNorm + 4-SG Split-Q8_0 GEMV (eliminates 13 RMSNorm barriers/step, K=1024 -> 2KB shmem!)
template<typename OutT>
inline void gemv_rms_split_q8_0_step_impl(
    device const int8_t      * A_qs,
    device const half        * A_ds,
    device const float       * x_in,
    device const float       * nw,
    device       OutT        * y,
    device const DecodeState * state,
    constant GemvStepArgs    & args,
    threadgroup  half        * x_sh,
    threadgroup  float       * sg_s,
    uint tgid, uint tiitg, uint sgitg, uint tiisg)
{
    if (state->done != 0) return;
    constexpr uint NR0 = 2;
    const uint N  = args.N;
    const uint K  = args.K;
    const uint nb = K >> 5;

    device const float4 * xr4 = (device const float4 *)x_in;
    device const float4 * wr4 = (device const float4 *)nw;
    float4 xv0 = xr4[tiitg];
    float4 xv1 = xr4[tiitg + 128];
    float ss = simd_sum(dot(xv0, xv0) + dot(xv1, xv1));
    if (tiisg == 0) sg_s[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((sg_s[0] + sg_s[1] + sg_s[2] + sg_s[3]) / float(K) + args.eps);
    ((threadgroup half4 *)x_sh)[tiitg]       = half4(xv0 * inv * wr4[tiitg]);
    ((threadgroup half4 *)x_sh)[tiitg + 128] = half4(xv1 * inv * wr4[tiitg + 128]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r0 = (tgid * 4 + sgitg) * NR0;
    const uint ix = tiisg >> 1;
    const uint il = tiisg & 1;
    float sumf[NR0] = { 0.0f, 0.0f };
    for (uint ib = ix; ib < nb; ib += 16) {
        const uint k_off = ib * 32 + il * 16;
        threadgroup const half4 * x4 = (threadgroup const half4 *)(x_sh + k_off);
        float4 x0 = float4(x4[0]), x1 = float4(x4[1]), x2 = float4(x4[2]), x3 = float4(x4[3]);

        #pragma unroll
        for (uint row = 0; row < NR0; ++row) {
            uint gr = r0 + row;
            if (gr < N) {
                device const char4 * q4 = (device const char4 *)(A_qs + gr * K + k_off);
                float d = float(A_ds[gr * nb + ib]);
                float sumq = dot(float4(q4[0]), x0) + dot(float4(q4[1]), x1)
                           + dot(float4(q4[2]), x2) + dot(float4(q4[3]), x3);
                sumf[row] += sumq * d;
            }
        }
    }

    #pragma unroll
    for (uint row = 0; row < NR0; ++row) {
        float s = simd_sum(sumf[row]);
        if (tiisg == 0 && r0 + row < N) {
            uint gr = r0 + row;
            if (args.add_res) y[gr] = OutT(float(y[gr]) + s);
            else              y[gr] = OutT(s);
        }
    }
}

// FUSED RMSNorm + FF_GU + SwiGLU (eliminates 4 RMSNorms + 4 SwiGLUs/step!)
kernel void gemv_rms_swiglu_split_q8_0_step(
    device const int8_t      * A_qs  [[buffer(0)]],
    device const half        * A_ds  [[buffer(1)]],
    device const float       * x_in  [[buffer(2)]],
    device const float       * nw    [[buffer(3)]],
    device       half        * y     [[buffer(4)]],
    device const DecodeState * state [[buffer(5)]],
    constant GemvStepArgs    & args  [[buffer(6)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint tiitg [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]])
{
    if (state->done != 0) return;
    const uint dff = args.N;
    const uint K   = args.K;
    const uint nb  = K >> 5;

    threadgroup half  x_sh[1024];
    threadgroup float sg_s[4];
    device const float4 * xr4 = (device const float4 *)x_in;
    device const float4 * wr4 = (device const float4 *)nw;
    float4 xv0 = xr4[tiitg];
    float4 xv1 = xr4[tiitg + 128];
    float ss = simd_sum(dot(xv0, xv0) + dot(xv1, xv1));
    if (tiisg == 0) sg_s[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((sg_s[0] + sg_s[1] + sg_s[2] + sg_s[3]) / float(K) + args.eps);
    ((threadgroup half4 *)x_sh)[tiitg]       = half4(xv0 * inv * wr4[tiitg]);
    ((threadgroup half4 *)x_sh)[tiitg + 128] = half4(xv1 * inv * wr4[tiitg + 128]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r = tgid * 4 + sgitg;
    if (r >= dff) return;
    const uint ix = tiisg >> 1, il = tiisg & 1;
    float sg = 0.0f, su = 0.0f;
    for (uint ib = ix; ib < nb; ib += 16) {
        const uint k_off = ib * 32 + il * 16;
        threadgroup const half4 * x4 = (threadgroup const half4 *)(x_sh + k_off);
        float4 x0 = float4(x4[0]), x1 = float4(x4[1]), x2 = float4(x4[2]), x3 = float4(x4[3]);

        device const char4 * qg = (device const char4 *)(A_qs + r * K + k_off);
        float dg = float(A_ds[r * nb + ib]);
        sg += (dot(float4(qg[0]), x0) + dot(float4(qg[1]), x1) + dot(float4(qg[2]), x2) + dot(float4(qg[3]), x3)) * dg;

        device const char4 * qu = (device const char4 *)(A_qs + (r + dff) * K + k_off);
        float du = float(A_ds[(r + dff) * nb + ib]);
        su += (dot(float4(qu[0]), x0) + dot(float4(qu[1]), x1) + dot(float4(qu[2]), x2) + dot(float4(qu[3]), x3)) * du;
    }
    float g = simd_sum(sg);
    float u = simd_sum(su);
    if (tiisg == 0) {
        y[r] = half(silu_f32(g) * u);
    }
}

struct PrefillInitArgs {
    uint P;
    int  eos_id;
    int  cap;
};

kernel void dec_init_state_from_prefill(
    device const int         * argmax [[buffer(0)]],
    device       DecodeState * state  [[buffer(1)]],
    constant PrefillInitArgs & args   [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid != 0) return;
    int tok0 = argmax[args.P - 1];
    state->cur_token = tok0;
    state->pos       = int(args.P);
    state->eos_id    = args.eos_id;
    state->cap       = args.cap;
    state->out_tokens[0] = tok0;
    state->n_out     = 1;
    state->truncated = 0;
    state->done      = 0;
    if (tok0 == args.eos_id) {
        state->done = 1;
    } else if (int(args.P) + 1 >= args.cap) {
        state->truncated = 1;
        state->done      = 1;
    }
}

template<typename OutT>
inline void gemv_q4_0_step_impl(
    device const block_q4_0  * A,
    device const half        * x,
    device       OutT        * y,
    device const DecodeState * state,
    constant GemvStepArgs    & args,
    threadgroup  float       * sh,
    uint tgid, uint sgitg, uint tiisg)
{
    if (state->done != 0) return;
    constexpr uint NSG = 2;
    constexpr uint NR0 = 4;

    const uint N  = args.N;
    const uint nb = args.K >> 5;
    const uint r0 = tgid * NR0;

    const uint ix  = tiisg >> 2;
    const uint il  = tiisg & 3;
    const uint ib0 = sgitg * 8 + ix;

    float sumf[NR0] = { 0.0f, 0.0f, 0.0f, 0.0f };
    device const half * yb = x + ib0 * 32 + il * 4;

    for (uint ib = ib0; ib < nb; ib += NSG * 8) {
        float4 ylo = float4(*(device const half4 *)(yb + 0));
        float4 yhi = float4(*(device const half4 *)(yb + 16));
        #pragma unroll
        for (uint row = 0; row < NR0; ++row) {
            if (r0 + row < N) {
                device const block_q4_0 * blk = A + (r0 + row) * nb + ib;
                device const uint8_t * qs = blk->qs + il * 4;
                float4 qlo = float4(int(qs[0] & 0x0F) - 8, int(qs[1] & 0x0F) - 8,
                                    int(qs[2] & 0x0F) - 8, int(qs[3] & 0x0F) - 8);
                float4 qhi = float4(int(qs[0] >> 4)   - 8, int(qs[1] >> 4)   - 8,
                                    int(qs[2] >> 4)   - 8, int(qs[3] >> 4)   - 8);
                sumf[row] += (dot(qlo, ylo) + dot(qhi, yhi)) * float(blk->d);
            }
        }
        yb += NSG * 8 * 32;
    }

    #pragma unroll
    for (uint row = 0; row < NR0; ++row) {
        float s = simd_sum(sumf[row]);
        if (tiisg == 0) sh[sgitg * NR0 + row] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0 && tiisg < NR0) {
        uint row = r0 + tiisg;
        if (row < N) {
            float tot = sh[tiisg] + sh[NR0 + tiisg];
            if (args.add_res) y[row] = OutT(float(y[row]) + tot);
            else              y[row] = OutT(tot);
        }
    }
}

kernel void gemv_split_q8_0_step_f16(
    device const int8_t * A_qs [[buffer(0)]], device const half * A_ds [[buffer(1)]],
    device const half * x [[buffer(2)]], device half * y [[buffer(3)]],
    device const DecodeState * state [[buffer(4)]], constant GemvStepArgs & args [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]], uint tiisg [[thread_index_in_simdgroup]])
{ gemv_split_q8_0_step_impl<half>(A_qs, A_ds, x, y, state, args, tgid, sgitg, tiisg); }

kernel void gemv_split_q8_0_step_f32(
    device const int8_t * A_qs [[buffer(0)]], device const half * A_ds [[buffer(1)]],
    device const half * x [[buffer(2)]], device float * y [[buffer(3)]],
    device const DecodeState * state [[buffer(4)]], constant GemvStepArgs & args [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]], uint tiisg [[thread_index_in_simdgroup]])
{ gemv_split_q8_0_step_impl<float>(A_qs, A_ds, x, y, state, args, tgid, sgitg, tiisg); }

kernel void gemv_rms_split_q8_0_step_f16(
    device const int8_t * A_qs [[buffer(0)]], device const half * A_ds [[buffer(1)]],
    device const float * x_in [[buffer(2)]], device const float * nw [[buffer(3)]],
    device half * y [[buffer(4)]], device const DecodeState * state [[buffer(5)]],
    constant GemvStepArgs & args [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint tiitg [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]], uint tiisg [[thread_index_in_simdgroup]])
{
    threadgroup half x_sh[1024];
    threadgroup float sg_s[4];
    gemv_rms_split_q8_0_step_impl<half>(A_qs, A_ds, x_in, nw, y, state, args, x_sh, sg_s, tgid, tiitg, sgitg, tiisg);
}

kernel void gemv_rms_split_q8_0_step_f32(
    device const int8_t * A_qs [[buffer(0)]], device const half * A_ds [[buffer(1)]],
    device const float * x_in [[buffer(2)]], device const float * nw [[buffer(3)]],
    device float * y [[buffer(4)]], device const DecodeState * state [[buffer(5)]],
    constant GemvStepArgs & args [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint tiitg [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]], uint tiisg [[thread_index_in_simdgroup]])
{
    threadgroup half x_sh[1024];
    threadgroup float sg_s[4];
    gemv_rms_split_q8_0_step_impl<float>(A_qs, A_ds, x_in, nw, y, state, args, x_sh, sg_s, tgid, tiitg, sgitg, tiisg);
}

kernel void gemv_q4_0_step_f16(
    device const block_q4_0 * A [[buffer(0)]], device const half * x [[buffer(1)]],
    device half * y [[buffer(2)]], device const DecodeState * state [[buffer(3)]],
    constant GemvStepArgs & args [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]], uint tiisg [[thread_index_in_simdgroup]])
{ threadgroup float sh[8]; gemv_q4_0_step_impl<half>(A, x, y, state, args, sh, tgid, sgitg, tiisg); }

kernel void gemv_q4_0_step_f32(
    device const block_q4_0 * A [[buffer(0)]], device const half * x [[buffer(1)]],
    device float * y [[buffer(2)]], device const DecodeState * state [[buffer(3)]],
    constant GemvStepArgs & args [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]], uint tiisg [[thread_index_in_simdgroup]])
{ threadgroup float sh[8]; gemv_q4_0_step_impl<float>(A, x, y, state, args, sh, tgid, sgitg, tiisg); }

struct DecStepSelfArgs {
    uint H;
    uint Hkv;
    uint hd;
    uint cap;
    float eps;
    float log2_theta;
    float scale;
};

// FUSED KV-write + Split-K Self-Attention (eliminates dec_step_kv_write launch & barrier!)
kernel void dec_step_self_attn_fused(
    device const half        * qkv     [[buffer(0)]],
    device const float       * q_norm  [[buffer(1)]],
    device const float       * k_norm  [[buffer(2)]],
    device       half        * K_cache [[buffer(3)]],
    device       half        * V_cache [[buffer(4)]],
    device       half        * O_out   [[buffer(5)]],
    device const DecodeState * state   [[buffer(6)]],
    constant DecStepSelfArgs & args    [[buffer(7)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]])
{
    if (state->done != 0 || tgid >= args.H) return;
    const uint h     = tgid;
    const uint H     = args.H, Hkv = args.Hkv, hd = args.hd;
    const uint grp   = H / Hkv;
    const uint hk    = h / grp;
    const uint pos   = uint(state->pos);
    const uint hd4   = hd >> 2;
    const uint half_hd = hd >> 1;

    threadgroup float Q_sh[128];
    threadgroup half  K_cur[128];
    threadgroup half  V_cur[128];

    // SG 0 prepares Q (norm + RoPE + scale * LOG2E) in parallel with SG 1 preparing K_cur / V_cur!
    if (sgitg == 0) {
        device const half * qi = qkv + h * hd;
        float ss = 0.0f;
        for (uint i = tiisg; i < hd; i += 32) { float v = float(qi[i]); ss += v * v; }
        float inv = rsqrt(simd_sum(ss) / float(hd) + args.eps) * (args.scale * LOG2E);
        for (uint i = tiisg; i < half_hd; i += 32) {
            float x0 = float(qi[i]) * inv * q_norm[i];
            float x1 = float(qi[i + half_hd]) * inv * q_norm[i + half_hd];
            float angle = float(pos) * rope_inv_freq(args.log2_theta, i, hd);
            float ca = cos(angle), sa = sin(angle);
            Q_sh[i]           = x0 * ca - x1 * sa;
            Q_sh[i + half_hd] = x1 * ca + x0 * sa;
        }
    } else if (sgitg == 1) {
        device const half * ki = qkv + (H + hk) * hd;
        device const half * vi = qkv + (H + Hkv + hk) * hd;
        const bool write_cache = ((h % grp) == 0);
        device half * ko = K_cache + (hk * args.cap + pos) * hd;
        device half * vo = V_cache + (hk * args.cap + pos) * hd;

        float ss = 0.0f;
        for (uint i = tiisg; i < hd; i += 32) {
            float kv = float(ki[i]);
            ss += kv * kv;
            half vv = vi[i];
            V_cur[i] = vv;
            if (write_cache) vo[i] = vv;
        }
        float inv = rsqrt(simd_sum(ss) / float(hd) + args.eps);
        for (uint i = tiisg; i < half_hd; i += 32) {
            float x0 = float(ki[i]) * inv * k_norm[i];
            float x1 = float(ki[i + half_hd]) * inv * k_norm[i + half_hd];
            float angle = float(pos) * rope_inv_freq(args.log2_theta, i, hd);
            float ca = cos(angle), sa = sin(angle);
            half k0 = half(x0 * ca - x1 * sa);
            half k1 = half(x1 * ca + x0 * sa);
            K_cur[i]           = k0;
            K_cur[i + half_hd] = k1;
            if (write_cache) {
                ko[i]           = k0;
                ko[i + half_hd] = k1;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 qv = (tiisg < hd4) ? ((threadgroup const float4 *)Q_sh)[tiisg] : float4(0);
    float4 ov = float4(0);
    float m_max = NEG_INF;
    float l_sum = 0.0f;
    device const half4 * kb4 = (device const half4 *)(K_cache + hk * args.cap * hd);
    device const half4 * vb4 = (device const half4 *)(V_cache + hk * args.cap * hd);

    // Strictly p < pos reads only previously committed cache entries (race-free!)
    for (uint p = sgitg; p < pos; p += 4) {
        float dp = (tiisg < hd4) ? dot(qv, float4(kb4[p * hd4 + tiisg])) : 0.0f;
        float s = simd_sum(dp);
        float m_new = max(m_max, s);
        float alpha = (m_max <= NEG_INF_THR) ? 0.0f : exp2(m_max - m_new);
        float pr = exp2(s - m_new);
        l_sum = l_sum * alpha + pr;
        if (tiisg < hd4) ov = ov * alpha + pr * float4(vb4[p * hd4 + tiisg]);
        m_max = m_new;
    }
    // SG 0 attends to current pos directly from threadgroup K_cur / V_cur
    if (sgitg == 0) {
        float dp = (tiisg < hd4) ? dot(qv, float4(((threadgroup const half4 *)K_cur)[tiisg])) : 0.0f;
        float s = simd_sum(dp);
        float m_new = max(m_max, s);
        float alpha = (m_max <= NEG_INF_THR) ? 0.0f : exp2(m_max - m_new);
        float pr = exp2(s - m_new);
        l_sum = l_sum * alpha + pr;
        if (tiisg < hd4) ov = ov * alpha + pr * float4(((threadgroup const half4 *)V_cur)[tiisg]);
        m_max = m_new;
    }

    threadgroup float  sm[4];
    threadgroup float  sl[4];
    threadgroup float4 so[4 * 32];
    if (tiisg == 0) { sm[sgitg] = m_max; sl[sgitg] = l_sum; }
    if (tiisg < hd4) so[sgitg * 32 + tiisg] = ov;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0 && tiisg < hd4) {
        float gm = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
        float w0 = (sm[0] <= NEG_INF_THR) ? 0.0f : exp2(sm[0] - gm);
        float w1 = (sm[1] <= NEG_INF_THR) ? 0.0f : exp2(sm[1] - gm);
        float w2 = (sm[2] <= NEG_INF_THR) ? 0.0f : exp2(sm[2] - gm);
        float w3 = (sm[3] <= NEG_INF_THR) ? 0.0f : exp2(sm[3] - gm);
        float gl = sl[0] * w0 + sl[1] * w1 + sl[2] * w2 + sl[3] * w3;
        float4 go = so[0 * 32 + tiisg] * w0 + so[1 * 32 + tiisg] * w1
                  + so[2 * 32 + tiisg] * w2 + so[3 * 32 + tiisg] * w3;
        ((device half4 *)(O_out + h * hd))[tiisg] = half4(go * (1.0f / gl));
    }
}

struct DecStepCrossArgs {
    uint T_valid;
    uint H;
    uint hd;
    float eps;
    float scale;
};

// 8-Simdgroup (256 threads/head) Split-K Cross-Attention + native exp2!
kernel void dec_step_cross_attn(
    device const half        * q_in   [[buffer(0)]],
    device const float       * q_norm [[buffer(1)]],
    device const half        * Kc     [[buffer(2)]],
    device const half        * Vc     [[buffer(3)]],
    device       half        * O_out  [[buffer(4)]],
    device const DecodeState * state  [[buffer(5)]],
    constant DecStepCrossArgs & args  [[buffer(6)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]])
{
    if (state->done != 0 || tgid >= args.H) return;
    const uint h = tgid;
    const uint hd = args.hd, Tv = args.T_valid;
    const uint hd4 = hd >> 2;

    device const half4  * qi4 = (device const half4 *)(q_in + h * hd);
    device const float4 * qn4 = (device const float4 *)q_norm;

    float4 qv = (tiisg < hd4) ? float4(qi4[tiisg]) : float4(0);
    float ss = dot(qv, qv);
    float inv = rsqrt(simd_sum(ss) / float(hd) + args.eps) * (args.scale * LOG2E);
    if (tiisg < hd4) qv = qv * inv * qn4[tiisg];

    float4 ov = float4(0);
    float m_max = NEG_INF;
    float l_sum = 0.0f;
    device const half4 * kb4 = (device const half4 *)(Kc + h * Tv * hd);
    device const half4 * vb4 = (device const half4 *)(Vc + h * Tv * hd);
    for (uint tk = sgitg; tk < Tv; tk += 8) {
        float dp = (tiisg < hd4) ? dot(qv, float4(kb4[tk * hd4 + tiisg])) : 0.0f;
        float s = simd_sum(dp);
        float m_new = max(m_max, s);
        float alpha = (m_max <= NEG_INF_THR) ? 0.0f : exp2(m_max - m_new);
        float pr = exp2(s - m_new);
        l_sum = l_sum * alpha + pr;
        if (tiisg < hd4) ov = ov * alpha + pr * float4(vb4[tk * hd4 + tiisg]);
        m_max = m_new;
    }

    threadgroup float  sm[8];
    threadgroup float  sl[8];
    threadgroup float4 so[8 * 32];
    if (tiisg == 0) { sm[sgitg] = m_max; sl[sgitg] = l_sum; }
    if (tiisg < hd4) so[sgitg * 32 + tiisg] = ov;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0 && tiisg < hd4) {
        float gm = max(max(max(sm[0], sm[1]), max(sm[2], sm[3])),
                       max(max(sm[4], sm[5]), max(sm[6], sm[7])));
        float gl = 0.0f;
        float4 go = float4(0);
        #pragma unroll
        for (uint k = 0; k < 8; ++k) {
            float wk = (sm[k] <= NEG_INF_THR) ? 0.0f : exp2(sm[k] - gm);
            gl += sl[k] * wk;
            go += so[k * 32 + tiisg] * wk;
        }
        ((device half4 *)(O_out + h * hd))[tiisg] = half4(go * (1.0f / gl));
    }
}

kernel void dec_step_swiglu(
    device const half        * gu    [[buffer(0)]],
    device       half        * out   [[buffer(1)]],
    device const DecodeState * state [[buffer(2)]],
    constant uint            & dff   [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const uint dff4 = dff >> 2;
    if (state->done != 0 || gid >= dff4) return;
    float4 g = float4(((device const half4 *)gu)[gid]);
    float4 u = float4(((device const half4 *)(gu + dff))[gid]);
    ((device half4 *)out)[gid] = half4((g / (1.0f + exp(-g))) * u);
}

kernel void dec_step_argmax_update(
    device const float * logits [[buffer(0)]],
    device DecodeState * state  [[buffer(1)]],
    constant uint      & V      [[buffer(2)]],
    uint tiitg [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]])
{
    if (state->done != 0) return;
    float best_v = NEG_INF;
    int   best_i = 0;
    for (uint i = tiitg; i < V; i += 256) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = int(i); }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        int   oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    threadgroup float sv[8];
    threadgroup int   si[8];
    if (tiisg == 0) { sv[sgitg] = best_v; si[sgitg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiitg == 0) {
        float bv = sv[0]; int bi = si[0];
        for (int k = 1; k < 8; ++k) {
            if (sv[k] > bv || (sv[k] == bv && si[k] < bi)) { bv = sv[k]; bi = si[k]; }
        }
        state->pos += 1;
        state->out_tokens[state->n_out] = bi;
        state->n_out += 1;
        state->cur_token = bi;
        if (bi == state->eos_id) {
            state->done = 1;
        } else if (state->pos + 1 >= state->cap) {
            state->truncated = 1;
            state->done = 1;
        }
    }
}
)METAL";

static const char * kCohereV2MetalSourcePart3 = R"METAL(
// ============================================================================
// 6. Batched Multi-Chunk GPU-Autonomous Decode Kernels (up to 16 streams!)
//    Reads 89 MB decoder weights ONCE per step across all active chunks!
// ============================================================================

struct BatchDecodeState {
    int  active_ids[32];
    int  cur_token[32];
    int  pos[32];
    int  done[32];
    int  truncated[32];
    int  n_out[32];
    int  tv[32];
    uint ckv_off_half[32];
    int  n_active;
    int  eos_id;
    int  cap;
    int  pad;
    int  out_tokens[32][16];
};

kernel void dec_bstep_embed_split_q8_0(
    device const int8_t           * emb_qs [[buffer(0)]],
    device const half             * emb_ds [[buffer(1)]],
    device const BatchDecodeState * state  [[buffer(2)]],
    device       float            * out    [[buffer(3)]],
    constant     uint             & D      [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint m = gid.y;
    if (c >= D || int(m) >= state->n_active) return;
    const int b = state->active_ids[m];
    if (state->done[b] != 0) {
        out[m * D + c] = 0.0f;
        return;
    }
    const uint nb = D >> 5;
    const uint tid = uint(state->cur_token[b]);
    out[m * D + c] = float(emb_qs[tid * D + c]) * float(emb_ds[tid * nb + (c >> 5)]);
}

kernel void dec_bstep_embed_q4_0(
    device const block_q4_0       * emb   [[buffer(0)]],
    device const BatchDecodeState * state [[buffer(1)]],
    device       float            * out   [[buffer(2)]],
    constant     uint             & D     [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint m = gid.y;
    if (c >= D || int(m) >= state->n_active) return;
    const int b = state->active_ids[m];
    if (state->done[b] != 0) {
        out[m * D + c] = 0.0f;
        return;
    }
    const uint nb = D >> 5;
    const uint tid = uint(state->cur_token[b]);
    device const block_q4_0 * blk = emb + tid * nb + (c >> 5);
    const uint j = c & 31;
    int q = (j < 16) ? (int(blk->qs[j] & 0x0F) - 8) : (int(blk->qs[j - 16] >> 4) - 8);
    out[m * D + c] = float(q) * float(blk->d);
}

struct DecBStepSelfArgs {
    uint H;
    uint Hkv;
    uint hd;
    uint cap;
    uint n_layers;
    uint layer_idx;
    float eps;
    float log2_theta;
    float scale;
};

kernel void dec_bstep_self_attn_fused(
    device const half             * qkv     [[buffer(0)]],
    device const float            * q_norm  [[buffer(1)]],
    device const float            * k_norm  [[buffer(2)]],
    device       half             * K_cache [[buffer(3)]],
    device       half             * V_cache [[buffer(4)]],
    device       half             * O_out   [[buffer(5)]],
    device const BatchDecodeState * state   [[buffer(6)]],
    constant DecBStepSelfArgs     & args    [[buffer(7)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  sgitg [[simdgroup_index_in_threadgroup]],
    uint  tiisg [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint m = tgid.y;
    if (h >= args.H || int(m) >= state->n_active) return;
    const int b = state->active_ids[m];
    if (state->done[b] != 0) return;

    const uint H = args.H, Hkv = args.Hkv, hd = args.hd;
    const uint grp = H / Hkv;
    const uint hk  = h / grp;
    const uint pos = uint(state->pos[b]);
    const uint hd4 = hd >> 2;
    const uint half_hd = hd >> 1;
    const uint qkv_stride = (H + 2 * Hkv) * hd;
    device const half * qkv_m = qkv + m * qkv_stride;

    const uint skv_layer_half = Hkv * args.cap * hd;
    const uint skv_base_half  = (uint(b) * args.n_layers + args.layer_idx) * skv_layer_half;
    device half * K_base = K_cache + skv_base_half;
    device half * V_base = V_cache + skv_base_half;

    threadgroup float Q_sh[128];
    threadgroup half  K_cur[128];
    threadgroup half  V_cur[128];

    if (sgitg == 0) {
        device const half * qi = qkv_m + h * hd;
        float ss = 0.0f;
        for (uint i = tiisg; i < hd; i += 32) { float v = float(qi[i]); ss += v * v; }
        float inv = rsqrt(simd_sum(ss) / float(hd) + args.eps) * (args.scale * LOG2E);
        for (uint i = tiisg; i < half_hd; i += 32) {
            float x0 = float(qi[i]) * inv * q_norm[i];
            float x1 = float(qi[i + half_hd]) * inv * q_norm[i + half_hd];
            float angle = float(pos) * rope_inv_freq(args.log2_theta, i, hd);
            float ca = cos(angle), sa = sin(angle);
            Q_sh[i]           = x0 * ca - x1 * sa;
            Q_sh[i + half_hd] = x1 * ca + x0 * sa;
        }
    } else if (sgitg == 1) {
        device const half * ki = qkv_m + (H + hk) * hd;
        device const half * vi = qkv_m + (H + Hkv + hk) * hd;
        const bool write_cache = ((h % grp) == 0);
        device half * ko = K_base + (hk * args.cap + pos) * hd;
        device half * vo = V_base + (hk * args.cap + pos) * hd;

        float ss = 0.0f;
        for (uint i = tiisg; i < hd; i += 32) {
            float kv = float(ki[i]);
            ss += kv * kv;
            half vv = vi[i];
            V_cur[i] = vv;
            if (write_cache) vo[i] = vv;
        }
        float inv = rsqrt(simd_sum(ss) / float(hd) + args.eps);
        for (uint i = tiisg; i < half_hd; i += 32) {
            float x0 = float(ki[i]) * inv * k_norm[i];
            float x1 = float(ki[i + half_hd]) * inv * k_norm[i + half_hd];
            float angle = float(pos) * rope_inv_freq(args.log2_theta, i, hd);
            float ca = cos(angle), sa = sin(angle);
            half k0 = half(x0 * ca - x1 * sa);
            half k1 = half(x1 * ca + x0 * sa);
            K_cur[i]           = k0;
            K_cur[i + half_hd] = k1;
            if (write_cache) { ko[i] = k0; ko[i + half_hd] = k1; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 qv = (tiisg < hd4) ? ((threadgroup const float4 *)Q_sh)[tiisg] : float4(0);
    float4 ov = float4(0);
    float m_max = NEG_INF;
    float l_sum = 0.0f;
    device const half4 * kb4 = (device const half4 *)(K_base + hk * args.cap * hd);
    device const half4 * vb4 = (device const half4 *)(V_base + hk * args.cap * hd);

    for (uint p = sgitg; p < pos; p += 4) {
        float dp = (tiisg < hd4) ? dot(qv, float4(kb4[p * hd4 + tiisg])) : 0.0f;
        float s = simd_sum(dp);
        float m_new = max(m_max, s);
        float alpha = (m_max <= NEG_INF_THR) ? 0.0f : exp2(m_max - m_new);
        float pr = exp2(s - m_new);
        l_sum = l_sum * alpha + pr;
        if (tiisg < hd4) ov = ov * alpha + pr * float4(vb4[p * hd4 + tiisg]);
        m_max = m_new;
    }
    if (sgitg == 0) {
        float dp = (tiisg < hd4) ? dot(qv, float4(((threadgroup const half4 *)K_cur)[tiisg])) : 0.0f;
        float s = simd_sum(dp);
        float m_new = max(m_max, s);
        float alpha = (m_max <= NEG_INF_THR) ? 0.0f : exp2(m_max - m_new);
        float pr = exp2(s - m_new);
        l_sum = l_sum * alpha + pr;
        if (tiisg < hd4) ov = ov * alpha + pr * float4(((threadgroup const half4 *)V_cur)[tiisg]);
        m_max = m_new;
    }

    threadgroup float  sm[4];
    threadgroup float  sl[4];
    threadgroup float4 so[4 * 32];
    if (tiisg == 0) { sm[sgitg] = m_max; sl[sgitg] = l_sum; }
    if (tiisg < hd4) so[sgitg * 32 + tiisg] = ov;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0 && tiisg < hd4) {
        float gm = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
        float w0 = (sm[0] <= NEG_INF_THR) ? 0.0f : exp2(sm[0] - gm);
        float w1 = (sm[1] <= NEG_INF_THR) ? 0.0f : exp2(sm[1] - gm);
        float w2 = (sm[2] <= NEG_INF_THR) ? 0.0f : exp2(sm[2] - gm);
        float w3 = (sm[3] <= NEG_INF_THR) ? 0.0f : exp2(sm[3] - gm);
        float gl = sl[0] * w0 + sl[1] * w1 + sl[2] * w2 + sl[3] * w3;
        float4 go = so[0 * 32 + tiisg] * w0 + so[1 * 32 + tiisg] * w1
                  + so[2 * 32 + tiisg] * w2 + so[3 * 32 + tiisg] * w3;
        ((device half4 *)(O_out + m * (H * hd) + h * hd))[tiisg] = half4(go * (1.0f / gl));
    }
}

struct DecBStepCrossArgs {
    uint H;
    uint hd;
    uint layer_idx;
    float eps;
    float scale;
};

kernel void dec_bstep_cross_attn(
    device const half             * q_in   [[buffer(0)]],
    device const float            * q_norm [[buffer(1)]],
    device const half             * Kc     [[buffer(2)]],
    device const half             * Vc     [[buffer(3)]],
    device       half             * O_out  [[buffer(4)]],
    device const BatchDecodeState * state  [[buffer(5)]],
    constant DecBStepCrossArgs    & args   [[buffer(6)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  sgitg [[simdgroup_index_in_threadgroup]],
    uint  tiisg [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint m = tgid.y;
    if (h >= args.H || int(m) >= state->n_active) return;
    const int b = state->active_ids[m];
    if (state->done[b] != 0) return;

    const uint H = args.H, hd = args.hd;
    const uint Tv = uint(state->tv[b]);
    const uint hd4 = hd >> 2;

    device const half4  * qi4 = (device const half4 *)(q_in + m * (H * hd) + h * hd);
    device const float4 * qn4 = (device const float4 *)q_norm;

    float4 qv = (tiisg < hd4) ? float4(qi4[tiisg]) : float4(0);
    float ss = dot(qv, qv);
    float inv = rsqrt(simd_sum(ss) / float(hd) + args.eps) * (args.scale * LOG2E);
    if (tiisg < hd4) qv = qv * inv * qn4[tiisg];

    const uint stream_off = state->ckv_off_half[b] + (args.layer_idx * H + h) * Tv * hd;
    float4 ov = float4(0);
    float m_max = NEG_INF;
    float l_sum = 0.0f;
    device const half4 * kb4 = (device const half4 *)(Kc + stream_off);
    device const half4 * vb4 = (device const half4 *)(Vc + stream_off);
    for (uint tk = sgitg; tk < Tv; tk += 4) {
        float dp = (tiisg < hd4) ? dot(qv, float4(kb4[tk * hd4 + tiisg])) : 0.0f;
        float s = simd_sum(dp);
        float m_new = max(m_max, s);
        float alpha = (m_max <= NEG_INF_THR) ? 0.0f : exp2(m_max - m_new);
        float pr = exp2(s - m_new);
        l_sum = l_sum * alpha + pr;
        if (tiisg < hd4) ov = ov * alpha + pr * float4(vb4[tk * hd4 + tiisg]);
        m_max = m_new;
    }

    threadgroup float  sm[4];
    threadgroup float  sl[4];
    threadgroup float4 so[4 * 32];
    if (tiisg == 0) { sm[sgitg] = m_max; sl[sgitg] = l_sum; }
    if (tiisg < hd4) so[sgitg * 32 + tiisg] = ov;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0 && tiisg < hd4) {
        float gm = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
        float w0 = (sm[0] <= NEG_INF_THR) ? 0.0f : exp2(sm[0] - gm);
        float w1 = (sm[1] <= NEG_INF_THR) ? 0.0f : exp2(sm[1] - gm);
        float w2 = (sm[2] <= NEG_INF_THR) ? 0.0f : exp2(sm[2] - gm);
        float w3 = (sm[3] <= NEG_INF_THR) ? 0.0f : exp2(sm[3] - gm);
        float gl = sl[0] * w0 + sl[1] * w1 + sl[2] * w2 + sl[3] * w3;
        float4 go = so[0 * 32 + tiisg] * w0 + so[1 * 32 + tiisg] * w1
                  + so[2 * 32 + tiisg] * w2 + so[3 * 32 + tiisg] * w3;
        ((device half4 *)(O_out + m * (H * hd) + h * hd))[tiisg] = half4(go * (1.0f / gl));
    }
}

kernel void dec_bstep_argmax_update(
    device const float      * logits [[buffer(0)]],
    device BatchDecodeState * state  [[buffer(1)]],
    constant uint           & V      [[buffer(2)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint tiitg [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]])
{
    const uint m = tgid;
    if (int(m) >= state->n_active) return;
    const int b = state->active_ids[m];
    if (state->done[b] != 0) return;

    device const float * row = logits + m * V;
    float best_v = NEG_INF;
    int   best_i = 0;
    for (uint i = tiitg; i < V; i += 256) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = int(i); }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        int   oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    threadgroup float sv[8];
    threadgroup int   si[8];
    if (tiisg == 0) { sv[sgitg] = best_v; si[sgitg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiitg == 0) {
        float bv = sv[0]; int bi = si[0];
        for (int k = 1; k < 8; ++k) {
            if (sv[k] > bv || (sv[k] == bv && si[k] < bi)) { bv = sv[k]; bi = si[k]; }
        }
        state->pos[b] += 1;
        int n = state->n_out[b];
        state->out_tokens[b][n] = bi;
        state->n_out[b] = n + 1;
        state->cur_token[b] = bi;
        if (bi == state->eos_id) {
            state->done[b] = 1;
        } else if (state->pos[b] + 1 >= state->cap) {
            state->truncated[b] = 1;
            state->done[b] = 1;
        }
    }
}
)METAL";

struct BufRef {
    id<MTLBuffer> buf      = nil;
    size_t        off      = 0;
    ggml_type     type     = GGML_TYPE_COUNT;
    bool          is_split = false;
    size_t        qs_off   = 0;
    size_t        ds_off   = 0;
    uint32_t      n_blocks = 0;
};

static bool bind_tensor(const ggml_tensor * t, BufRef & out) {
    if (t == nullptr) {
        out = {};
        return true;
    }
    void * raw_buf = nullptr;
    size_t off     = 0;
    if (!ggml_backend_metal_get_tensor_buffer(t, &raw_buf, &off) || raw_buf == nullptr) {
        return false;
    }
    out.buf      = (__bridge id<MTLBuffer>)raw_buf;
    out.off      = off;
    out.type     = t->type;
    out.is_split = false;
    out.qs_off   = 0;
    out.ds_off   = 0;
    out.n_blocks = (t->type == GGML_TYPE_Q8_0) ? static_cast<uint32_t>(ggml_nelements(t) / 32) : 0u;
    return true;
}

static bool is_supported_quant(ggml_type t) {
    return t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_0;
}

static size_t align256(size_t v) {
    return (v + 255u) & ~size_t(255u);
}

struct EncBlockRefs {
    BufRef norm_ff1, ff1_gu_w, ff1_gu_b, ff1_down_w, ff1_down_b;
    BufRef norm_attn, attn_qkv_w, attn_q_norm, attn_k_norm, attn_out_w, attn_out_b;
    BufRef norm_conv, conv_pw1_w, conv_pw1_b, conv_pw2_w, conv_pw2_b;
    size_t dw_w_off = 0;
    size_t dw_b_off = 0;
    BufRef norm_ff2, ff2_gu_w, ff2_gu_b, ff2_down_w, ff2_down_b;
};

struct DecBlockRefs {
    BufRef norm_self, self_qkv_w, self_q_norm, self_k_norm, self_o_w;
    BufRef norm_cross, cross_q_w, cross_k_w, cross_v_w, cross_q_norm, cross_k_norm, cross_o_w;
    BufRef norm_ff, ff_gu_w, ff_down_w;
};

}  // namespace

struct MetalEngine::Impl {
    std::mutex          mu;
    id<MTLDevice>       dev   = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary>      lib   = nil;

    id<MTLComputePipelineState> p_unpack_q8        = nil;
    id<MTLComputePipelineState> p_conv0            = nil;
    id<MTLComputePipelineState> p_dw3x3            = nil;
    id<MTLComputePipelineState> p_pw1x1            = nil;
    id<MTLComputePipelineState> p_gemm_sq8_f16     = nil;
    id<MTLComputePipelineState> p_gemm_sq8_f32     = nil;
    id<MTLComputePipelineState> p_gemm_sq8_nr32_m16_f16 = nil;
    id<MTLComputePipelineState> p_gemm_sq8_nr32_m16_f32 = nil;
    id<MTLComputePipelineState> p_gemm_sq8_nr32_m24_f16 = nil;
    id<MTLComputePipelineState> p_gemm_sq8_nr32_m24_f32 = nil;
    id<MTLComputePipelineState> p_gemm_sq8_sg1[3][2][2] = {}; // [tm_idx: 0=m8,1=m16,2=m24][tn_idx: 0=n8,1=n16][f32]
    id<MTLComputePipelineState> p_gemm_sq8_sm_f16  = nil;
    id<MTLComputePipelineState> p_gemm_sq8_sm_f32  = nil;
    id<MTLComputePipelineState> p_gemm_q4_f16      = nil;
    id<MTLComputePipelineState> p_gemm_q4_f32      = nil;
    id<MTLComputePipelineState> p_rmsnorm          = nil;
    id<MTLComputePipelineState> p_swiglu           = nil;
    id<MTLComputePipelineState> p_enc_qkv          = nil;
    id<MTLComputePipelineState> p_enc_attn96       = nil;
    id<MTLComputePipelineState> p_enc_attn_g       = nil;
    id<MTLComputePipelineState> p_conf_conv        = nil;
    id<MTLComputePipelineState> p_cross_kv         = nil;
    id<MTLComputePipelineState> p_emb_sq8_b        = nil;
    id<MTLComputePipelineState> p_emb_q4_b         = nil;
    id<MTLComputePipelineState> p_dec_b_qkv        = nil;
    id<MTLComputePipelineState> p_dec_b_sa         = nil;
    id<MTLComputePipelineState> p_dec_b_ca         = nil;
    id<MTLComputePipelineState> p_argmax_b         = nil;
    id<MTLComputePipelineState> p_emb_sq8_s        = nil;
    id<MTLComputePipelineState> p_emb_q4_s         = nil;
    id<MTLComputePipelineState> p_rms_s            = nil;
    id<MTLComputePipelineState> p_gemv_sq8_f16     = nil;
    id<MTLComputePipelineState> p_gemv_sq8_f32     = nil;
    id<MTLComputePipelineState> p_gemv_rms_sq8_f16 = nil;
    id<MTLComputePipelineState> p_gemv_rms_sq8_f32 = nil;
    id<MTLComputePipelineState> p_gemv_rms_swi_sq8 = nil;
    id<MTLComputePipelineState> p_init_prefill_st  = nil;
    id<MTLComputePipelineState> p_gemv_q4_f16      = nil;
    id<MTLComputePipelineState> p_gemv_q4_f32      = nil;
    id<MTLComputePipelineState> p_dec_s_sa         = nil;
    id<MTLComputePipelineState> p_dec_s_ca         = nil;
    id<MTLComputePipelineState> p_swiglu_s         = nil;
    id<MTLComputePipelineState> p_argmax_s         = nil;
    id<MTLComputePipelineState> p_bstep_emb_sq8    = nil;
    id<MTLComputePipelineState> p_bstep_emb_q4     = nil;
    id<MTLComputePipelineState> p_bstep_sa         = nil;
    id<MTLComputePipelineState> p_bstep_ca         = nil;
    id<MTLComputePipelineState> p_bstep_argmax     = nil;

    HParams hp;
    const Weights * weights_ptr = nullptr;
    std::unique_ptr<AneEncoder> ane_enc;
    std::future<std::unique_ptr<AneEncoder>> ane_loading;
    int ane_frames = 0;
    bool ane_reported = false;
    float   enc_log2_theta = 0.0f;
    float   dec_log2_theta = 0.0f;

    BufRef pre_conv0_w, pre_conv0_b;
    std::vector<BufRef> pre_dw_w, pre_dw_b, pre_pw_b;
    std::vector<size_t> pre_pw_f16_off;
    id<MTLBuffer>       pre_pw_f16_buf = nil;
    id<MTLBuffer>       pre_conv_t_buf = nil; // [9, C] transposed conv0_w & dw_w for unit-stride coalescing
    size_t              pre_conv0_t_off = 0;
    std::vector<size_t> pre_dw_t_off;
    BufRef pre_out_w, pre_out_b;
    std::vector<EncBlockRefs> enc_blocks;
    BufRef enc_final_norm, enc_dec_proj;
    BufRef dec_embed, dec_final_norm;
    std::vector<DecBlockRefs> dec_blocks;

    // 16-byte-aligned Private Split-Q8_0 storage for ALL Q8_0 weights!
    id<MTLBuffer> split_qs_buf  = nil;
    id<MTLBuffer> split_ds_buf  = nil;
    id<MTLBuffer> folded_dw_buf = nil;
    id<MTLBuffer> dummy_buf     = nil;

    int cap_T_mel = 0, cap_T_enc = 0, cap_dec = 0, cap_ntok = 0;
    size_t cap_bck = 0, cap_bsk = 0, cap_bam = 0, cap_bmel = 0;
    int cached_T_valid = 0;

    id<MTLBuffer> mel_buf       = nil;
    id<MTLBuffer> mel_buf2      = nil;
    id<MTLBuffer> batch_mel[2]  = { nil, nil };
    id<MTLBuffer> batch_ck      = nil;
    id<MTLBuffer> batch_cv      = nil;
    id<MTLBuffer> batch_sk      = nil;
    id<MTLBuffer> batch_sv      = nil;
    id<MTLBuffer> batch_am      = nil;
    id<MTLBuffer> ane_in_buf    = nil;
    id<MTLBuffer> ane_out_buf   = nil;
    size_t        cap_ane_in    = 0;
    size_t        cap_ane_out   = 0;
    id<MTLBuffer> sub_a      = nil;
    id<MTLBuffer> sub_b      = nil;
    id<MTLBuffer> enc_x      = nil;
    id<MTLBuffer> enc_h      = nil;
    id<MTLBuffer> enc_tmp    = nil;
    id<MTLBuffer> enc_sw     = nil;
    id<MTLBuffer> enc_Q      = nil;
    id<MTLBuffer> enc_K      = nil;
    id<MTLBuffer> enc_V      = nil;
    id<MTLBuffer> cross_k    = nil;
    id<MTLBuffer> cross_v    = nil;
    id<MTLBuffer> self_k     = nil;
    id<MTLBuffer> self_v     = nil;
    id<MTLBuffer> dec_toks   = nil;
    id<MTLBuffer> dec_x      = nil;
    id<MTLBuffer> dec_h      = nil;
    id<MTLBuffer> dec_qkv    = nil;
    id<MTLBuffer> dec_Q      = nil;
    id<MTLBuffer> dec_gu     = nil;
    id<MTLBuffer> dec_sw     = nil;
    id<MTLBuffer> dec_logits = nil;
    id<MTLBuffer> dec_argmax = nil;
    id<MTLBuffer> dec_state  = nil;
    id<MTLBuffer> bdec_state = nil;

    void ensure_enc_buffers(int T_mel, int T_enc) {
        if (T_mel > cap_T_mel) {
            cap_T_mel = std::max(T_mel, 1600);
            mel_buf = [dev newBufferWithLength:static_cast<size_t>(hp.n_mels) * cap_T_mel * sizeof(float)
                                       options:MTLResourceStorageModeShared];
            mel_buf2 = [dev newBufferWithLength:static_cast<size_t>(hp.n_mels) * cap_T_mel * sizeof(float)
                                        options:MTLResourceStorageModeShared];
            int T1 = subsample_stage(cap_T_mel, hp);
            int F1 = subsample_stage(hp.n_mels, hp);
            sub_a = [dev newBufferWithLength:static_cast<size_t>(T1) * F1 * hp.sub_channels * sizeof(uint16_t)
                                     options:MTLResourceStorageModePrivate];
            int T2 = subsample_stage(T1, hp);
            int F2 = subsample_stage(F1, hp);
            sub_b = [dev newBufferWithLength:static_cast<size_t>(T2) * F2 * hp.sub_channels * sizeof(uint16_t)
                                     options:MTLResourceStorageModePrivate];
        }
        if (T_enc > cap_T_enc) {
            cap_T_enc = std::max(T_enc, 256);
            size_t d = hp.enc_d_model, D = hp.dec_d_model;
            size_t tmp_w = std::max({ static_cast<size_t>(2 * hp.enc_d_ff), 3 * d, 2 * D });
            size_t sw_w  = std::max(static_cast<size_t>(hp.enc_d_ff), D);
            enc_x   = [dev newBufferWithLength:static_cast<size_t>(cap_T_enc) * d * sizeof(float) options:MTLResourceStorageModePrivate];
            enc_h   = [dev newBufferWithLength:static_cast<size_t>(cap_T_enc) * std::max(d, D) * sizeof(uint16_t) options:MTLResourceStorageModePrivate];
            enc_tmp = [dev newBufferWithLength:static_cast<size_t>(cap_T_enc) * tmp_w * sizeof(uint16_t) options:MTLResourceStorageModePrivate];
            enc_sw  = [dev newBufferWithLength:static_cast<size_t>(cap_T_enc) * sw_w * sizeof(uint16_t) options:MTLResourceStorageModePrivate];
            enc_Q   = [dev newBufferWithLength:static_cast<size_t>(cap_T_enc) * d * sizeof(uint16_t) options:MTLResourceStorageModePrivate];
            enc_K   = [dev newBufferWithLength:static_cast<size_t>(cap_T_enc) * d * sizeof(uint16_t) options:MTLResourceStorageModePrivate];
            enc_V   = [dev newBufferWithLength:static_cast<size_t>(cap_T_enc) * d * sizeof(uint16_t) options:MTLResourceStorageModePrivate];
            size_t ckv_bytes = static_cast<size_t>(hp.dec_n_layers) * hp.dec_n_heads * cap_T_enc * hp.dec_head_dim * sizeof(uint16_t);
            cross_k = [dev newBufferWithLength:ckv_bytes options:MTLResourceStorageModePrivate];
            cross_v = [dev newBufferWithLength:ckv_bytes options:MTLResourceStorageModePrivate];
        }
    }

    void ensure_dec_buffers(int cap, int n_tok) {
        if (cap > cap_dec) {
            cap_dec = std::max(cap, hp.gen_max_length);
            size_t skv_bytes = static_cast<size_t>(hp.dec_n_layers) * hp.dec_n_kv_heads * cap_dec * hp.dec_head_dim * sizeof(uint16_t);
            self_k = [dev newBufferWithLength:skv_bytes options:MTLResourceStorageModePrivate];
            self_v = [dev newBufferWithLength:skv_bytes options:MTLResourceStorageModePrivate];
        }
        if (n_tok > cap_ntok) {
            cap_ntok = std::max(n_tok, 64);
            size_t D = hp.dec_d_model;
            size_t qkv_w = static_cast<size_t>(hp.dec_n_heads + 2 * hp.dec_n_kv_heads) * hp.dec_head_dim;
            dec_toks   = [dev newBufferWithLength:static_cast<size_t>(cap_ntok) * sizeof(int32_t) options:MTLResourceStorageModeShared];
            dec_x      = [dev newBufferWithLength:static_cast<size_t>(cap_ntok) * D * sizeof(float) options:MTLResourceStorageModePrivate];
            dec_h      = [dev newBufferWithLength:static_cast<size_t>(cap_ntok) * D * sizeof(uint16_t) options:MTLResourceStorageModePrivate];
            dec_qkv    = [dev newBufferWithLength:static_cast<size_t>(cap_ntok) * qkv_w * sizeof(uint16_t) options:MTLResourceStorageModePrivate];
            dec_Q      = [dev newBufferWithLength:static_cast<size_t>(cap_ntok) * D * sizeof(uint16_t) options:MTLResourceStorageModePrivate];
            dec_gu     = [dev newBufferWithLength:static_cast<size_t>(cap_ntok) * 2 * hp.dec_d_ff * sizeof(uint16_t) options:MTLResourceStorageModePrivate];
            dec_sw     = [dev newBufferWithLength:static_cast<size_t>(cap_ntok) * hp.dec_d_ff * sizeof(uint16_t) options:MTLResourceStorageModePrivate];
            dec_logits = [dev newBufferWithLength:static_cast<size_t>(cap_ntok) * hp.vocab_size * sizeof(float) options:MTLResourceStorageModeShared];
            dec_argmax = [dev newBufferWithLength:static_cast<size_t>(cap_ntok) * sizeof(int32_t) options:MTLResourceStorageModeShared];
        }
        if (dec_state == nil) {
            dec_state = [dev newBufferWithLength:sizeof(DecodeStateHost) options:MTLResourceStorageModeShared];
        }
        if (bdec_state == nil) {
            bdec_state = [dev newBufferWithLength:sizeof(BatchDecodeStateHost) options:MTLResourceStorageModeShared];
        }
    }

    void encode_gemm(id<MTLComputeCommandEncoder> enc,
                     const BufRef & W,
                     id<MTLBuffer>  X, size_t X_off,
                     const BufRef & B,
                     id<MTLBuffer>  Y, size_t Y_off,
                     uint32_t M, uint32_t N, uint32_t K,
                     bool out_f32, bool add_res, float scale) {
        struct { uint32_t M, N, K, has_bias, add_res; float scale; } args = {
            M, N, K, B.buf != nil ? 1u : 0u, add_res ? 1u : 0u, scale
        };
        if (W.is_split) {
            if (M <= 4) {
                [enc setComputePipelineState:(out_f32 ? p_gemm_sq8_sm_f32 : p_gemm_sq8_sm_f16)];
                [enc setBuffer:split_qs_buf offset:W.qs_off atIndex:0];
                [enc setBuffer:split_ds_buf offset:W.ds_off atIndex:1];
                [enc setBuffer:X offset:X_off atIndex:2];
                [enc setBuffer:(B.buf != nil ? B.buf : dummy_buf) offset:(B.buf != nil ? B.off : 0) atIndex:3];
                [enc setBuffer:Y offset:Y_off atIndex:4];
                [enc setBytes:&args length:sizeof(args) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (M <= 24 && N <= 2048) {
                const int tm_idx = (M <= 8) ? 0 : (M <= 16 ? 1 : 2);
                const uint32_t NR1 = (uint32_t)(8 * (tm_idx + 1));
                const uint32_t NR0 = 8u;
                [enc setComputePipelineState:p_gemm_sq8_sg1[tm_idx][0][out_f32 ? 1 : 0]];
                [enc setBuffer:split_qs_buf offset:W.qs_off atIndex:0];
                [enc setBuffer:split_ds_buf offset:W.ds_off atIndex:1];
                [enc setBuffer:X offset:X_off atIndex:2];
                [enc setBuffer:(B.buf != nil ? B.buf : dummy_buf) offset:(B.buf != nil ? B.off : 0) atIndex:3];
                [enc setBuffer:Y offset:Y_off atIndex:4];
                [enc setBytes:&args length:sizeof(args) atIndex:5];
                [enc setThreadgroupMemoryLength:(NR0 + NR1) * 32 * sizeof(uint16_t) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake((M + NR1 - 1) / NR1, (N + NR0 - 1) / NR0, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else if (M <= 16) {
                [enc setComputePipelineState:(out_f32 ? p_gemm_sq8_nr32_m16_f32 : p_gemm_sq8_nr32_m16_f16)];
                [enc setBuffer:split_qs_buf offset:W.qs_off atIndex:0];
                [enc setBuffer:split_ds_buf offset:W.ds_off atIndex:1];
                [enc setBuffer:X offset:X_off atIndex:2];
                [enc setBuffer:(B.buf != nil ? B.buf : dummy_buf) offset:(B.buf != nil ? B.off : 0) atIndex:3];
                [enc setBuffer:Y offset:Y_off atIndex:4];
                [enc setBytes:&args length:sizeof(args) atIndex:5];
                [enc setThreadgroupMemoryLength:(32 * 32 + 16 * 32) * sizeof(uint16_t) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake((M + 15) / 16, (N + 31) / 32, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else if (M <= 24) {
                [enc setComputePipelineState:(out_f32 ? p_gemm_sq8_nr32_m24_f32 : p_gemm_sq8_nr32_m24_f16)];
                [enc setBuffer:split_qs_buf offset:W.qs_off atIndex:0];
                [enc setBuffer:split_ds_buf offset:W.ds_off atIndex:1];
                [enc setBuffer:X offset:X_off atIndex:2];
                [enc setBuffer:(B.buf != nil ? B.buf : dummy_buf) offset:(B.buf != nil ? B.off : 0) atIndex:3];
                [enc setBuffer:Y offset:Y_off atIndex:4];
                [enc setBytes:&args length:sizeof(args) atIndex:5];
                [enc setThreadgroupMemoryLength:(32 * 32 + 24 * 32) * sizeof(uint16_t) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake((M + 23) / 24, (N + 31) / 32, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                [enc setComputePipelineState:(out_f32 ? p_gemm_sq8_f32 : p_gemm_sq8_f16)];
                [enc setBuffer:split_qs_buf offset:W.qs_off atIndex:0];
                [enc setBuffer:split_ds_buf offset:W.ds_off atIndex:1];
                [enc setBuffer:X offset:X_off atIndex:2];
                [enc setBuffer:(B.buf != nil ? B.buf : dummy_buf) offset:(B.buf != nil ? B.off : 0) atIndex:3];
                [enc setBuffer:Y offset:Y_off atIndex:4];
                [enc setBytes:&args length:sizeof(args) atIndex:5];
                [enc setThreadgroupMemoryLength:(64 * 32 + 32 * 32) * sizeof(uint16_t) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake((M + 31) / 32, (N + 63) / 64, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }
        [enc setComputePipelineState:(out_f32 ? p_gemm_q4_f32 : p_gemm_q4_f16)];
        [enc setBuffer:W.buf offset:W.off atIndex:0];
        [enc setBuffer:X offset:X_off atIndex:1];
        [enc setBuffer:(B.buf != nil ? B.buf : dummy_buf) offset:(B.buf != nil ? B.off : 0) atIndex:2];
        [enc setBuffer:Y offset:Y_off atIndex:3];
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        [enc setThreadgroupMemoryLength:(64 * 32 + 32 * 32) * sizeof(uint16_t) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((M + 31) / 32, (N + 63) / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_gemv_step(id<MTLComputeCommandEncoder> enc,
                          const BufRef & W,
                          id<MTLBuffer>  X,
                          id<MTLBuffer>  Y,
                          uint32_t N, uint32_t K,
                          bool out_f32, bool add_res) {
        struct { uint32_t N, K, add_res; float eps; } args = { N, K, add_res ? 1u : 0u, hp.dec_rms_eps };
        if (W.is_split) {
            [enc setComputePipelineState:(out_f32 ? p_gemv_sq8_f32 : p_gemv_sq8_f16)];
            [enc setBuffer:split_qs_buf offset:W.qs_off atIndex:0];
            [enc setBuffer:split_ds_buf offset:W.ds_off atIndex:1];
            [enc setBuffer:X offset:0 atIndex:2];
            [enc setBuffer:Y offset:0 atIndex:3];
            [enc setBuffer:dec_state offset:0 atIndex:4];
            [enc setBytes:&args length:sizeof(args) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        [enc setComputePipelineState:(out_f32 ? p_gemv_q4_f32 : p_gemv_q4_f16)];
        [enc setBuffer:W.buf offset:W.off atIndex:0];
        [enc setBuffer:X offset:0 atIndex:1];
        [enc setBuffer:Y offset:0 atIndex:2];
        [enc setBuffer:dec_state offset:0 atIndex:3];
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3) / 4, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    void encode_gemv_rms_step(id<MTLComputeCommandEncoder> enc,
                              const BufRef & W,
                              const BufRef & NW,
                              id<MTLBuffer>  X_f32,
                              id<MTLBuffer>  Y,
                              uint32_t N, uint32_t K,
                              bool out_f32, bool add_res) {
        if (W.is_split && K == 1024) {
            struct { uint32_t N, K, add_res; float eps; } args = { N, K, add_res ? 1u : 0u, hp.dec_rms_eps };
            [enc setComputePipelineState:(out_f32 ? p_gemv_rms_sq8_f32 : p_gemv_rms_sq8_f16)];
            [enc setBuffer:split_qs_buf offset:W.qs_off atIndex:0];
            [enc setBuffer:split_ds_buf offset:W.ds_off atIndex:1];
            [enc setBuffer:X_f32 offset:0 atIndex:2];
            [enc setBuffer:NW.buf offset:NW.off atIndex:3];
            [enc setBuffer:Y offset:0 atIndex:4];
            [enc setBuffer:dec_state offset:0 atIndex:5];
            [enc setBytes:&args length:sizeof(args) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        struct { uint32_t rows, D; float eps; } rms_a = { 1, K, hp.dec_rms_eps };
        [enc setComputePipelineState:p_rms_s];
        [enc setBuffer:X_f32 offset:0 atIndex:0];
        [enc setBuffer:NW.buf offset:NW.off atIndex:1];
        [enc setBuffer:dec_h offset:0 atIndex:2];
        [enc setBuffer:dec_state offset:0 atIndex:3];
        [enc setBytes:&rms_a length:sizeof(rms_a) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        encode_gemv_step(enc, W, dec_h, Y, N, K, out_f32, add_res);
    }

    void encode_rmsnorm(id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> X, const BufRef & W, id<MTLBuffer> Y,
                        uint32_t rows, uint32_t D, float eps,
                        size_t X_off = 0, size_t Y_off = 0) {
        struct { uint32_t rows, D; float eps; } args = { rows, D, eps };
        [enc setComputePipelineState:p_rmsnorm];
        [enc setBuffer:X offset:X_off atIndex:0];
        [enc setBuffer:W.buf offset:W.off atIndex:1];
        [enc setBuffer:Y offset:Y_off atIndex:2];
        [enc setBytes:&args length:sizeof(args) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_encoder_and_cross_kv(id<MTLComputeCommandEncoder> enc, int T_mel, int L_valid,
                                     id<MTLBuffer> dst_ck = nil, id<MTLBuffer> dst_cv = nil, size_t ckv_base_off = 0,
                                     id<MTLBuffer> src_mel = nil) {
        if (dst_ck == nil) { dst_ck = cross_k; dst_cv = cross_v; ckv_base_off = 0; }
        if (src_mel == nil) { src_mel = mel_buf; }
        const uint32_t C  = hp.sub_channels;
        const uint32_t d  = hp.enc_d_model;
        const uint32_t nh = hp.enc_n_heads;
        const uint32_t hd = hp.enc_head_dim;
        const uint32_t df = hp.enc_d_ff;
        const uint32_t D  = hp.dec_d_model;
        const float kq_scale = static_cast<float>(std::pow(static_cast<double>(hd), -0.5));

        int T1 = subsample_stage(T_mel, hp), Tv1 = subsample_stage(L_valid, hp);
        int F1 = subsample_stage(hp.n_mels, hp);
        {
            struct { uint32_t T_mel, n_mels, T1, F1, T1_valid, OC; } a = {
                (uint32_t)T_mel, (uint32_t)hp.n_mels, (uint32_t)T1, (uint32_t)F1, (uint32_t)Tv1, C
            };
            [enc setComputePipelineState:p_conv0];
            [enc setBuffer:src_mel offset:0 atIndex:0];
            [enc setBuffer:pre_conv_t_buf offset:pre_conv0_t_off atIndex:1];
            [enc setBuffer:pre_conv0_b.buf offset:pre_conv0_b.off atIndex:2];
            [enc setBuffer:sub_a offset:0 atIndex:3];
            [enc setBytes:&a length:sizeof(a) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(C / 4, F1, T1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
        int curT = T1, curTv = Tv1, curF = F1;
        id<MTLBuffer> cur_in = sub_a, cur_out = sub_b;
        const int n_rest = hp.sub_n_stages - 1;
        for (int st = 0; st < n_rest; ++st) {
            int nxtT  = subsample_stage(curT, hp);
            int nxtTv = subsample_stage(curTv, hp);
            int nxtF  = subsample_stage(curF, hp);
            {
                struct { uint32_t T_in, F_in, T_out, F_out, T_valid, C; } a = {
                    (uint32_t)curT, (uint32_t)curF, (uint32_t)nxtT, (uint32_t)nxtF, (uint32_t)nxtTv, C
                };
                [enc setComputePipelineState:p_dw3x3];
                [enc setBuffer:cur_in offset:0 atIndex:0];
                [enc setBuffer:pre_conv_t_buf offset:pre_dw_t_off[st] atIndex:1];
                [enc setBuffer:pre_dw_b[st].buf offset:pre_dw_b[st].off atIndex:2];
                [enc setBuffer:cur_out offset:0 atIndex:3];
                [enc setBytes:&a length:sizeof(a) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(C / 4, nxtF, nxtT) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
            {
                uint32_t M = (uint32_t)(nxtT * nxtF);
                struct { uint32_t M, T, F, T_valid, C, flatten_cf; } a = {
                    M, (uint32_t)nxtT, (uint32_t)nxtF, (uint32_t)nxtTv, C, (st + 1 == n_rest) ? 1u : 0u
                };
                [enc setComputePipelineState:p_pw1x1];
                [enc setBuffer:pre_pw_f16_buf offset:pre_pw_f16_off[st] atIndex:0];
                [enc setBuffer:cur_out offset:0 atIndex:1];
                [enc setBuffer:pre_pw_b[st].buf offset:pre_pw_b[st].off atIndex:2];
                [enc setBuffer:cur_in offset:0 atIndex:3];
                [enc setBytes:&a length:sizeof(a) atIndex:4];
                [enc setThreadgroupMemoryLength:(64 * 32 + 32 * 32) * sizeof(uint16_t) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake((M + 31) / 32, (C + 63) / 64, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            curT = nxtT; curTv = nxtTv; curF = nxtF;
        }
        const uint32_t T  = (uint32_t)curT;
        const uint32_t Tv = (uint32_t)curTv;
        cached_T_valid = curTv;

        encode_gemm(enc, pre_out_w, cur_in, 0, pre_out_b, enc_x, 0,
                    T, d, C * (uint32_t)curF, true, false, 1.0f);

        for (int il = 0; il < hp.enc_n_layers; ++il) {
            const EncBlockRefs & b = enc_blocks[il];

            // FFN1
            encode_rmsnorm(enc, enc_x, b.norm_ff1, enc_h, T, d, hp.enc_rms_eps);
            encode_gemm(enc, b.ff1_gu_w, enc_h, 0, b.ff1_gu_b, enc_tmp, 0, T, 2 * df, d, false, false, 1.0f);
            {
                struct { uint32_t rows, dff; } a = { T, df };
                [enc setComputePipelineState:p_swiglu];
                [enc setBuffer:enc_tmp offset:0 atIndex:0];
                [enc setBuffer:enc_sw offset:0 atIndex:1];
                [enc setBytes:&a length:sizeof(a) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(df / 4, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            }
            encode_gemm(enc, b.ff1_down_w, enc_sw, 0, b.ff1_down_b, enc_x, 0, T, d, df, true, true, hp.enc_ffn_scale);

            // MHSA
            encode_rmsnorm(enc, enc_x, b.norm_attn, enc_h, T, d, hp.enc_rms_eps);
            encode_gemm(enc, b.attn_qkv_w, enc_h, 0, BufRef{}, enc_tmp, 0, T, 3 * d, d, false, false, 1.0f);
            {
                struct { uint32_t T, nh, hd; float eps, log2_theta; } a = { T, nh, hd, hp.enc_rms_eps, enc_log2_theta };
                [enc setComputePipelineState:p_enc_qkv];
                [enc setBuffer:enc_tmp offset:0 atIndex:0];
                [enc setBuffer:b.attn_q_norm.buf offset:b.attn_q_norm.off atIndex:1];
                [enc setBuffer:b.attn_k_norm.buf offset:b.attn_k_norm.off atIndex:2];
                [enc setBuffer:enc_Q offset:0 atIndex:3];
                [enc setBuffer:enc_K offset:0 atIndex:4];
                [enc setBuffer:enc_V offset:0 atIndex:5];
                [enc setBytes:&a length:sizeof(a) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(nh, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            {
                struct { uint32_t T, Tv, nh, hd; float scale; } a = { T, Tv, nh, hd, kq_scale };
                if (hd == 96) {
                    [enc setComputePipelineState:p_enc_attn96];
                    [enc setBuffer:enc_Q offset:0 atIndex:0];
                    [enc setBuffer:enc_K offset:0 atIndex:1];
                    [enc setBuffer:enc_V offset:0 atIndex:2];
                    [enc setBuffer:enc_h offset:0 atIndex:3];
                    [enc setBytes:&a length:sizeof(a) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, (T + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:p_enc_attn_g];
                    [enc setBuffer:enc_Q offset:0 atIndex:0];
                    [enc setBuffer:enc_K offset:0 atIndex:1];
                    [enc setBuffer:enc_V offset:0 atIndex:2];
                    [enc setBuffer:enc_h offset:0 atIndex:3];
                    [enc setBytes:&a length:sizeof(a) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            }
            encode_gemm(enc, b.attn_out_w, enc_h, 0, b.attn_out_b, enc_x, 0, T, d, d, true, true, 1.0f);

            // Conformer Conv
            encode_rmsnorm(enc, enc_x, b.norm_conv, enc_h, T, d, hp.enc_rms_eps);
            encode_gemm(enc, b.conv_pw1_w, enc_h, 0, b.conv_pw1_b, enc_tmp, 0, T, 2 * d, d, false, false, 1.0f);
            {
                struct { uint32_t T, Tv, d, kc; } a = { T, Tv, d, (uint32_t)hp.enc_conv_kernel };
                [enc setComputePipelineState:p_conf_conv];
                [enc setBuffer:enc_tmp offset:0 atIndex:0];
                [enc setBuffer:folded_dw_buf offset:b.dw_w_off atIndex:1];
                [enc setBuffer:folded_dw_buf offset:b.dw_b_off atIndex:2];
                [enc setBuffer:enc_h offset:0 atIndex:3];
                [enc setBytes:&a length:sizeof(a) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((d + 31) / 32, (T + 7) / 8, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            }
            encode_gemm(enc, b.conv_pw2_w, enc_h, 0, b.conv_pw2_b, enc_x, 0, T, d, d, true, true, 1.0f);

            // FFN2
            encode_rmsnorm(enc, enc_x, b.norm_ff2, enc_h, T, d, hp.enc_rms_eps);
            encode_gemm(enc, b.ff2_gu_w, enc_h, 0, b.ff2_gu_b, enc_tmp, 0, T, 2 * df, d, false, false, 1.0f);
            {
                struct { uint32_t rows, dff; } a = { T, df };
                [enc setComputePipelineState:p_swiglu];
                [enc setBuffer:enc_tmp offset:0 atIndex:0];
                [enc setBuffer:enc_sw offset:0 atIndex:1];
                [enc setBytes:&a length:sizeof(a) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(df / 4, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            }
            encode_gemm(enc, b.ff2_down_w, enc_sw, 0, b.ff2_down_b, enc_x, 0, T, d, df, true, true, hp.enc_ffn_scale);
        }

        // Final RMSNorm + enc_dec_proj + Cross-KV
        encode_rmsnorm(enc, enc_x, enc_final_norm, enc_h, Tv, d, hp.enc_rms_eps);
        encode_gemm(enc, enc_dec_proj, enc_h, 0, BufRef{}, enc_sw, 0, Tv, D, d, false, false, 1.0f);

        const size_t layer_kv_bytes = static_cast<size_t>(hp.dec_n_heads) * Tv * hp.dec_head_dim * sizeof(uint16_t);
        const size_t tmp_v_off = static_cast<size_t>(Tv) * D * sizeof(uint16_t);
        for (int l = 0; l < hp.dec_n_layers; ++l) {
            const DecBlockRefs & db = dec_blocks[l];
            encode_gemm(enc, db.cross_k_w, enc_sw, 0, BufRef{}, enc_tmp, 0,         Tv, D, D, false, false, 1.0f);
            encode_gemm(enc, db.cross_v_w, enc_sw, 0, BufRef{}, enc_tmp, tmp_v_off, Tv, D, D, false, false, 1.0f);
            struct { uint32_t Tv, nh, hd; float eps; } a = { Tv, (uint32_t)hp.dec_n_heads, (uint32_t)hp.dec_head_dim, hp.dec_rms_eps };
            [enc setComputePipelineState:p_cross_kv];
            [enc setBuffer:enc_tmp offset:0 atIndex:0];
            [enc setBuffer:enc_tmp offset:tmp_v_off atIndex:1];
            [enc setBuffer:db.cross_k_norm.buf offset:db.cross_k_norm.off atIndex:2];
            [enc setBuffer:dst_ck offset:ckv_base_off + l * layer_kv_bytes atIndex:3];
            [enc setBuffer:dst_cv offset:ckv_base_off + l * layer_kv_bytes atIndex:4];
            [enc setBytes:&a length:sizeof(a) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(hp.dec_n_heads, Tv, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    }

    AneEncoder * ensure_ane(int pieces, int frames, const std::function<bool()> & poll_abort) {
        if (ane_frames != frames) {
            // Do not block on a different shape still compiling in the background.
            if (ane_loading.valid() && ane_loading.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready) {
                return nullptr;
            }
            ane_loading = {};
            ane_enc.reset();
            ane_frames = frames;
            ane_reported = false;
            if (weights_ptr != nullptr && !transcribe::env::flag("TRANSCRIBE_COHERE_NO_ANE")) {
                // Core ML may compile for tens of seconds after an update.
                // Use Metal alone until ready. The future joins before the
                // model releases the mapped weights.
                ane_loading = std::async(std::launch::async, [this, frames] { return AneEncoder::create(hp, *weights_ptr, frames); });
            }
        }
        // Give a cached model a bounded head start. The weight-dependent
        // preparation and the independent Core ML load share one deadline.
        for (int i = 0; i < std::min(40, 2 * pieces); ++i) {
            if (poll_abort && poll_abort()) return nullptr;
            if (ane_loading.valid()) {
                if (ane_loading.wait_for(std::chrono::milliseconds(10)) != std::future_status::ready) continue;
                ane_enc = ane_loading.get();
            }
            if (!ane_enc) return nullptr;
            if (!ane_enc->wait_for_load(10)) continue;
            if (!ane_enc->loaded()) {
                log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "%s: Core ML load failed, using Metal", kMetalTag);
                ane_enc.reset();
                return nullptr;
            }
            if (!ane_reported) {
                ane_reported = true;
                log_msg(TRANSCRIBE_LOG_LEVEL_INFO, "%s: Core ML ANE encoder ready (frames=%d)", kMetalTag, frames);
                if (transcribe::env::flag("TRANSCRIBE_COHERE_ANE_PLAN")) ane_enc->log_compute_plan();
            }
            return ane_enc.get();
        }
        return nullptr;
    }

    bool ensure_ane_io_buffers(size_t in_bytes, size_t out_bytes) {
        if (in_bytes > cap_ane_in) {
            cap_ane_in = in_bytes;
            ane_in_buf = [dev newBufferWithLength:cap_ane_in options:MTLResourceStorageModeShared];
        }
        if (out_bytes > cap_ane_out) {
            cap_ane_out = out_bytes;
            ane_out_buf = [dev newBufferWithLength:cap_ane_out options:MTLResourceStorageModeShared];
        }
        return ane_in_buf != nil && ane_out_buf != nil;
    }

    void encode_pre_encode_to_f16(id<MTLComputeCommandEncoder> enc,
                                  int T_mel, int L_valid,
                                  id<MTLBuffer> src_mel, size_t src_mel_off,
                                  id<MTLBuffer> dst_f16, size_t dst_f16_off) {
        const uint32_t C = hp.sub_channels;
        const uint32_t d = hp.enc_d_model;
        int T1 = subsample_stage(T_mel, hp), Tv1 = subsample_stage(L_valid, hp);
        int F1 = subsample_stage(hp.n_mels, hp);
        {
            struct { uint32_t T_mel, n_mels, T1, F1, T1_valid, OC; } a = {
                (uint32_t)T_mel, (uint32_t)hp.n_mels, (uint32_t)T1, (uint32_t)F1, (uint32_t)Tv1, C
            };
            [enc setComputePipelineState:p_conv0];
            [enc setBuffer:src_mel offset:src_mel_off atIndex:0];
            [enc setBuffer:pre_conv_t_buf offset:pre_conv0_t_off atIndex:1];
            [enc setBuffer:pre_conv0_b.buf offset:pre_conv0_b.off atIndex:2];
            [enc setBuffer:sub_a offset:0 atIndex:3];
            [enc setBytes:&a length:sizeof(a) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(C / 4, F1, T1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
        int curT = T1, curTv = Tv1, curF = F1;
        id<MTLBuffer> cur_in = sub_a, cur_out = sub_b;
        const int n_rest = hp.sub_n_stages - 1;
        for (int st = 0; st < n_rest; ++st) {
            int nxtT  = subsample_stage(curT, hp);
            int nxtTv = subsample_stage(curTv, hp);
            int nxtF  = subsample_stage(curF, hp);
            {
                struct { uint32_t T_in, F_in, T_out, F_out, T_valid, C; } a = {
                    (uint32_t)curT, (uint32_t)curF, (uint32_t)nxtT, (uint32_t)nxtF, (uint32_t)nxtTv, C
                };
                [enc setComputePipelineState:p_dw3x3];
                [enc setBuffer:cur_in offset:0 atIndex:0];
                [enc setBuffer:pre_conv_t_buf offset:pre_dw_t_off[st] atIndex:1];
                [enc setBuffer:pre_dw_b[st].buf offset:pre_dw_b[st].off atIndex:2];
                [enc setBuffer:cur_out offset:0 atIndex:3];
                [enc setBytes:&a length:sizeof(a) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(C / 4, nxtF, nxtT) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
            {
                uint32_t M = (uint32_t)(nxtT * nxtF);
                struct { uint32_t M, T, F, T_valid, C, flatten_cf; } a = {
                    M, (uint32_t)nxtT, (uint32_t)nxtF, (uint32_t)nxtTv, C, (st + 1 == n_rest) ? 1u : 0u
                };
                [enc setComputePipelineState:p_pw1x1];
                [enc setBuffer:pre_pw_f16_buf offset:pre_pw_f16_off[st] atIndex:0];
                [enc setBuffer:cur_out offset:0 atIndex:1];
                [enc setBuffer:pre_pw_b[st].buf offset:pre_pw_b[st].off atIndex:2];
                [enc setBuffer:cur_in offset:0 atIndex:3];
                [enc setBytes:&a length:sizeof(a) atIndex:4];
                [enc setThreadgroupMemoryLength:(64 * 32 + 32 * 32) * sizeof(uint16_t) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake((M + 31) / 32, (C + 63) / 64, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            curT = nxtT; curTv = nxtTv; curF = nxtF;
        }
        encode_gemm(enc, pre_out_w, cur_in, 0, pre_out_b, dst_f16, dst_f16_off,
                    (uint32_t)curT, d, C * (uint32_t)curF, /*out_f32=*/false, /*add_res=*/false, 1.0f);
    }

    bool ensure_batch_buffers(size_t ckv_bytes, size_t skv_bytes, size_t am_bytes, size_t bmel_bytes) {
        if (ckv_bytes > cap_bck) {
            cap_bck  = ckv_bytes;
            batch_ck = [dev newBufferWithLength:cap_bck options:MTLResourceStorageModePrivate];
            batch_cv = [dev newBufferWithLength:cap_bck options:MTLResourceStorageModePrivate];
        }
        if (skv_bytes > cap_bsk) {
            cap_bsk  = skv_bytes;
            batch_sk = [dev newBufferWithLength:cap_bsk options:MTLResourceStorageModePrivate];
            batch_sv = [dev newBufferWithLength:cap_bsk options:MTLResourceStorageModePrivate];
        }
        if (am_bytes > cap_bam) {
            cap_bam  = am_bytes;
            batch_am = [dev newBufferWithLength:cap_bam options:MTLResourceStorageModeShared];
        }
        if (bmel_bytes > cap_bmel) {
            cap_bmel     = bmel_bytes;
            batch_mel[0] = [dev newBufferWithLength:cap_bmel options:MTLResourceStorageModeShared];
            batch_mel[1] = [dev newBufferWithLength:cap_bmel options:MTLResourceStorageModeShared];
        }
        return batch_ck != nil && batch_cv != nil && batch_sk != nil && batch_sv != nil &&
               batch_am != nil && batch_mel[0] != nil && batch_mel[1] != nil;
    }

    void encode_encoder_batch_group(id<MTLComputeCommandEncoder> enc,
                                    int                          G,
                                    id<MTLBuffer>                src_mel,
                                    const size_t *               mel_offs,
                                    const int *                  T_mels,
                                    const int *                  L_valids,
                                    id<MTLBuffer>                dst_ck,
                                    id<MTLBuffer>                dst_cv,
                                    const size_t *               ckv_offs) {
        const uint32_t C  = hp.sub_channels;
        const uint32_t d  = hp.enc_d_model;
        const uint32_t nh = hp.enc_n_heads;
        const uint32_t hd = hp.enc_head_dim;
        const uint32_t df = hp.enc_d_ff;
        const uint32_t D  = hp.dec_d_model;
        const float kq_scale = static_cast<float>(std::pow(static_cast<double>(hd), -0.5));

        int T_encs[16], T_vals_g[16], row_offs[16];
        uint32_t T_tot = 0;

        // 1. Pre-encode each chunk in group directly into its contiguous slice of enc_x!
        for (int g = 0; g < G; ++g) {
            int T1 = subsample_stage(T_mels[g], hp), Tv1 = subsample_stage(L_valids[g], hp);
            int F1 = subsample_stage(hp.n_mels, hp);
            {
                struct { uint32_t T_mel, n_mels, T1, F1, T1_valid, OC; } a = {
                    (uint32_t)T_mels[g], (uint32_t)hp.n_mels, (uint32_t)T1, (uint32_t)F1, (uint32_t)Tv1, C
                };
                [enc setComputePipelineState:p_conv0];
                [enc setBuffer:src_mel offset:mel_offs[g] atIndex:0];
                [enc setBuffer:pre_conv_t_buf offset:pre_conv0_t_off atIndex:1];
                [enc setBuffer:pre_conv0_b.buf offset:pre_conv0_b.off atIndex:2];
                [enc setBuffer:sub_a offset:0 atIndex:3];
                [enc setBytes:&a length:sizeof(a) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(C / 4, F1, T1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
            int curT = T1, curTv = Tv1, curF = F1;
            id<MTLBuffer> cur_in = sub_a, cur_out = sub_b;
            const int n_rest = hp.sub_n_stages - 1;
            for (int st = 0; st < n_rest; ++st) {
                int nxtT  = subsample_stage(curT, hp);
                int nxtTv = subsample_stage(curTv, hp);
                int nxtF  = subsample_stage(curF, hp);
                {
                    struct { uint32_t T_in, F_in, T_out, F_out, T_valid, C; } a = {
                        (uint32_t)curT, (uint32_t)curF, (uint32_t)nxtT, (uint32_t)nxtF, (uint32_t)nxtTv, C
                    };
                    [enc setComputePipelineState:p_dw3x3];
                    [enc setBuffer:cur_in offset:0 atIndex:0];
                    [enc setBuffer:pre_conv_t_buf offset:pre_dw_t_off[st] atIndex:1];
                    [enc setBuffer:pre_dw_b[st].buf offset:pre_dw_b[st].off atIndex:2];
                    [enc setBuffer:cur_out offset:0 atIndex:3];
                    [enc setBytes:&a length:sizeof(a) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(C / 4, nxtF, nxtT) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                }
                {
                    uint32_t M = (uint32_t)(nxtT * nxtF);
                    struct { uint32_t M, T, F, T_valid, C, flatten_cf; } a = {
                        M, (uint32_t)nxtT, (uint32_t)nxtF, (uint32_t)nxtTv, C, (st + 1 == n_rest) ? 1u : 0u
                    };
                    [enc setComputePipelineState:p_pw1x1];
                    [enc setBuffer:pre_pw_f16_buf offset:pre_pw_f16_off[st] atIndex:0];
                    [enc setBuffer:cur_out offset:0 atIndex:1];
                    [enc setBuffer:pre_pw_b[st].buf offset:pre_pw_b[st].off atIndex:2];
                    [enc setBuffer:cur_in offset:0 atIndex:3];
                    [enc setBytes:&a length:sizeof(a) atIndex:4];
                    [enc setThreadgroupMemoryLength:(64 * 32 + 32 * 32) * sizeof(uint16_t) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake((M + 31) / 32, (C + 63) / 64, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                curT = nxtT; curTv = nxtTv; curF = nxtF;
            }
            row_offs[g] = (int)T_tot;
            T_encs[g]   = curT;
            T_vals_g[g] = curTv;
            const size_t y_off = static_cast<size_t>(T_tot) * d * sizeof(float);
            encode_gemm(enc, pre_out_w, cur_in, 0, pre_out_b, enc_x, y_off,
                        (uint32_t)curT, d, C * (uint32_t)curF, true, false, 1.0f);
            T_tot += (uint32_t)curT;
        }

        // 2. 24 Conformer layers with ALL linear GEMMs + RMSNorm + SwiGLU batched across all G chunks!
        for (int il = 0; il < hp.enc_n_layers; ++il) {
            const EncBlockRefs & b = enc_blocks[il];

            // FFN1 (batched across all G chunks!)
            encode_rmsnorm(enc, enc_x, b.norm_ff1, enc_h, T_tot, d, hp.enc_rms_eps);
            encode_gemm(enc, b.ff1_gu_w, enc_h, 0, b.ff1_gu_b, enc_tmp, 0, T_tot, 2 * df, d, false, false, 1.0f);
            {
                struct { uint32_t rows, dff; } a = { T_tot, df };
                [enc setComputePipelineState:p_swiglu];
                [enc setBuffer:enc_tmp offset:0 atIndex:0];
                [enc setBuffer:enc_sw offset:0 atIndex:1];
                [enc setBytes:&a length:sizeof(a) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(df / 4, T_tot, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            }
            encode_gemm(enc, b.ff1_down_w, enc_sw, 0, b.ff1_down_b, enc_x, 0, T_tot, d, df, true, true, hp.enc_ffn_scale);

            // MHSA (QKV + Out GEMMs batched; QKV-prep + FlashAttention chunk-bounded via 256B-aligned offsets)
            encode_rmsnorm(enc, enc_x, b.norm_attn, enc_h, T_tot, d, hp.enc_rms_eps);
            encode_gemm(enc, b.attn_qkv_w, enc_h, 0, BufRef{}, enc_tmp, 0, T_tot, 3 * d, d, false, false, 1.0f);
            for (int g = 0; g < G; ++g) {
                const uint32_t Tg  = (uint32_t)T_encs[g];
                const uint32_t Tvg = (uint32_t)T_vals_g[g];
                const size_t tmp_off = static_cast<size_t>(row_offs[g]) * (3 * d) * sizeof(uint16_t);
                const size_t qkv_off = static_cast<size_t>(row_offs[g]) * d * sizeof(uint16_t);
                const size_t h_off   = static_cast<size_t>(row_offs[g]) * d * sizeof(uint16_t);
                {
                    struct { uint32_t T, nh, hd; float eps, log2_theta; } a = { Tg, nh, hd, hp.enc_rms_eps, enc_log2_theta };
                    [enc setComputePipelineState:p_enc_qkv];
                    [enc setBuffer:enc_tmp offset:tmp_off atIndex:0];
                    [enc setBuffer:b.attn_q_norm.buf offset:b.attn_q_norm.off atIndex:1];
                    [enc setBuffer:b.attn_k_norm.buf offset:b.attn_k_norm.off atIndex:2];
                    [enc setBuffer:enc_Q offset:qkv_off atIndex:3];
                    [enc setBuffer:enc_K offset:qkv_off atIndex:4];
                    [enc setBuffer:enc_V offset:qkv_off atIndex:5];
                    [enc setBytes:&a length:sizeof(a) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, Tg, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                {
                    struct { uint32_t T, Tv, nh, hd; float scale; } a = { Tg, Tvg, nh, hd, kq_scale };
                    if (hd == 96) {
                        [enc setComputePipelineState:p_enc_attn96];
                        [enc setBuffer:enc_Q offset:qkv_off atIndex:0];
                        [enc setBuffer:enc_K offset:qkv_off atIndex:1];
                        [enc setBuffer:enc_V offset:qkv_off atIndex:2];
                        [enc setBuffer:enc_h offset:h_off atIndex:3];
                        [enc setBytes:&a length:sizeof(a) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(nh, (Tg + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:p_enc_attn_g];
                        [enc setBuffer:enc_Q offset:qkv_off atIndex:0];
                        [enc setBuffer:enc_K offset:qkv_off atIndex:1];
                        [enc setBuffer:enc_V offset:qkv_off atIndex:2];
                        [enc setBuffer:enc_h offset:h_off atIndex:3];
                        [enc setBytes:&a length:sizeof(a) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(nh, Tg, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                }
            }
            encode_gemm(enc, b.attn_out_w, enc_h, 0, b.attn_out_b, enc_x, 0, T_tot, d, d, true, true, 1.0f);

            // Conformer Conv (pw1 + pw2 batched; 9-tap DWConv chunk-bounded)
            encode_rmsnorm(enc, enc_x, b.norm_conv, enc_h, T_tot, d, hp.enc_rms_eps);
            encode_gemm(enc, b.conv_pw1_w, enc_h, 0, b.conv_pw1_b, enc_tmp, 0, T_tot, 2 * d, d, false, false, 1.0f);
            for (int g = 0; g < G; ++g) {
                const uint32_t Tg  = (uint32_t)T_encs[g];
                const uint32_t Tvg = (uint32_t)T_vals_g[g];
                const size_t tmp_off = static_cast<size_t>(row_offs[g]) * (2 * d) * sizeof(uint16_t);
                const size_t h_off   = static_cast<size_t>(row_offs[g]) * d * sizeof(uint16_t);
                struct { uint32_t T, Tv, d, kc; } a = { Tg, Tvg, d, (uint32_t)hp.enc_conv_kernel };
                [enc setComputePipelineState:p_conf_conv];
                [enc setBuffer:enc_tmp offset:tmp_off atIndex:0];
                [enc setBuffer:folded_dw_buf offset:b.dw_w_off atIndex:1];
                [enc setBuffer:folded_dw_buf offset:b.dw_b_off atIndex:2];
                [enc setBuffer:enc_h offset:h_off atIndex:3];
                [enc setBytes:&a length:sizeof(a) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((d + 31) / 32, (Tg + 7) / 8, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            }
            encode_gemm(enc, b.conv_pw2_w, enc_h, 0, b.conv_pw2_b, enc_x, 0, T_tot, d, d, true, true, 1.0f);

            // FFN2 (batched across all G chunks!)
            encode_rmsnorm(enc, enc_x, b.norm_ff2, enc_h, T_tot, d, hp.enc_rms_eps);
            encode_gemm(enc, b.ff2_gu_w, enc_h, 0, b.ff2_gu_b, enc_tmp, 0, T_tot, 2 * df, d, false, false, 1.0f);
            {
                struct { uint32_t rows, dff; } a = { T_tot, df };
                [enc setComputePipelineState:p_swiglu];
                [enc setBuffer:enc_tmp offset:0 atIndex:0];
                [enc setBuffer:enc_sw offset:0 atIndex:1];
                [enc setBytes:&a length:sizeof(a) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(df / 4, T_tot, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            }
            encode_gemm(enc, b.ff2_down_w, enc_sw, 0, b.ff2_down_b, enc_x, 0, T_tot, d, df, true, true, hp.enc_ffn_scale);
        }

        // 3. Final RMSNorm + enc_dec_proj + Cross-KV (batched linear GEMMs!)
        encode_rmsnorm(enc, enc_x, enc_final_norm, enc_h, T_tot, d, hp.enc_rms_eps);
        encode_gemm(enc, enc_dec_proj, enc_h, 0, BufRef{}, enc_sw, 0, T_tot, D, d, false, false, 1.0f);

        const size_t tmp_v_off = static_cast<size_t>(T_tot) * D * sizeof(uint16_t);
        for (int l = 0; l < hp.dec_n_layers; ++l) {
            const DecBlockRefs & db = dec_blocks[l];
            encode_gemm(enc, db.cross_k_w, enc_sw, 0, BufRef{}, enc_tmp, 0,         T_tot, D, D, false, false, 1.0f);
            encode_gemm(enc, db.cross_v_w, enc_sw, 0, BufRef{}, enc_tmp, tmp_v_off, T_tot, D, D, false, false, 1.0f);
            for (int g = 0; g < G; ++g) {
                const uint32_t Tvg = (uint32_t)T_vals_g[g];
                const size_t row_kv_off = static_cast<size_t>(row_offs[g]) * D * sizeof(uint16_t);
                const size_t layer_kv_bytes = static_cast<size_t>(hp.dec_n_heads) * Tvg * hp.dec_head_dim * sizeof(uint16_t);
                struct { uint32_t Tv, nh, hd; float eps; } a = { Tvg, (uint32_t)hp.dec_n_heads, (uint32_t)hp.dec_head_dim, hp.dec_rms_eps };
                [enc setComputePipelineState:p_cross_kv];
                [enc setBuffer:enc_tmp offset:row_kv_off atIndex:0];
                [enc setBuffer:enc_tmp offset:tmp_v_off + row_kv_off atIndex:1];
                [enc setBuffer:db.cross_k_norm.buf offset:db.cross_k_norm.off atIndex:2];
                [enc setBuffer:dst_ck offset:ckv_offs[g] + l * layer_kv_bytes atIndex:3];
                [enc setBuffer:dst_cv offset:ckv_offs[g] + l * layer_kv_bytes atIndex:4];
                [enc setBytes:&a length:sizeof(a) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(hp.dec_n_heads, Tvg, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
        }
    }

    void encode_decoder_batched(id<MTLComputeCommandEncoder> enc, uint32_t n_tok, uint32_t pos0, uint32_t cap,
                                id<MTLBuffer> sk_buf = nil, id<MTLBuffer> sv_buf = nil, size_t skv_base_off = 0,
                                id<MTLBuffer> ck_buf = nil, id<MTLBuffer> cv_buf = nil, size_t ckv_base_off = 0,
                                uint32_t tv_override = 0,
                                id<MTLBuffer> am_buf = nil, size_t am_off = 0) {
        if (sk_buf == nil) { sk_buf = self_k; sv_buf = self_v; skv_base_off = 0; }
        if (ck_buf == nil) { ck_buf = cross_k; cv_buf = cross_v; ckv_base_off = 0; }
        if (am_buf == nil) { am_buf = dec_argmax; am_off = 0; }
        const uint32_t D   = hp.dec_d_model;
        const uint32_t H   = hp.dec_n_heads;
        const uint32_t Hkv = hp.dec_n_kv_heads;
        const uint32_t hd  = hp.dec_head_dim;
        const uint32_t dff = hp.dec_d_ff;
        const uint32_t V   = hp.vocab_size;
        const uint32_t Tv  = tv_override > 0 ? tv_override : (uint32_t)cached_T_valid;
        const float kq_scale = static_cast<float>(std::pow(static_cast<double>(hd), -0.5));
        const size_t skv_layer_bytes = static_cast<size_t>(Hkv) * cap * hd * sizeof(uint16_t);
        const size_t ckv_layer_bytes = static_cast<size_t>(H) * Tv * hd * sizeof(uint16_t);

        {
            struct { uint32_t n_tok, D; } a = { n_tok, D };
            if (dec_embed.is_split) {
                [enc setComputePipelineState:p_emb_sq8_b];
                [enc setBuffer:split_qs_buf offset:dec_embed.qs_off atIndex:0];
                [enc setBuffer:split_ds_buf offset:dec_embed.ds_off atIndex:1];
                [enc setBuffer:dec_toks offset:0 atIndex:2];
                [enc setBuffer:dec_x offset:0 atIndex:3];
                [enc setBytes:&a length:sizeof(a) atIndex:4];
            } else {
                [enc setComputePipelineState:p_emb_q4_b];
                [enc setBuffer:dec_embed.buf offset:dec_embed.off atIndex:0];
                [enc setBuffer:dec_toks offset:0 atIndex:1];
                [enc setBuffer:dec_x offset:0 atIndex:2];
                [enc setBytes:&a length:sizeof(a) atIndex:3];
            }
            [enc dispatchThreads:MTLSizeMake(D, n_tok, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        for (int l = 0; l < hp.dec_n_layers; ++l) {
            const DecBlockRefs & db = dec_blocks[l];
            encode_rmsnorm(enc, dec_x, db.norm_self, dec_h, n_tok, D, hp.dec_rms_eps);
            encode_gemm(enc, db.self_qkv_w, dec_h, 0, BufRef{}, dec_qkv, 0, n_tok, (H + 2 * Hkv) * hd, D, false, false, 1.0f);
            {
                struct { uint32_t n_tok, pos0, H, Hkv, hd, cap; float eps, log2_theta, scale; } a = {
                    n_tok, pos0, H, Hkv, hd, cap, hp.dec_rms_eps, dec_log2_theta, kq_scale
                };
                [enc setComputePipelineState:p_dec_b_qkv];
                [enc setBuffer:dec_qkv offset:0 atIndex:0];
                [enc setBuffer:db.self_q_norm.buf offset:db.self_q_norm.off atIndex:1];
                [enc setBuffer:db.self_k_norm.buf offset:db.self_k_norm.off atIndex:2];
                [enc setBuffer:dec_Q offset:0 atIndex:3];
                [enc setBuffer:sk_buf offset:skv_base_off + l * skv_layer_bytes atIndex:4];
                [enc setBuffer:sv_buf offset:skv_base_off + l * skv_layer_bytes atIndex:5];
                [enc setBytes:&a length:sizeof(a) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(H + Hkv, n_tok, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [enc setComputePipelineState:p_dec_b_sa];
                [enc setBuffer:dec_Q offset:0 atIndex:0];
                [enc setBuffer:sk_buf offset:skv_base_off + l * skv_layer_bytes atIndex:1];
                [enc setBuffer:sv_buf offset:skv_base_off + l * skv_layer_bytes atIndex:2];
                [enc setBuffer:dec_h offset:0 atIndex:3];
                [enc setBytes:&a length:sizeof(a) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(H, n_tok, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            encode_gemm(enc, db.self_o_w, dec_h, 0, BufRef{}, dec_x, 0, n_tok, D, D, true, true, 1.0f);

            encode_rmsnorm(enc, dec_x, db.norm_cross, dec_h, n_tok, D, hp.dec_rms_eps);
            encode_gemm(enc, db.cross_q_w, dec_h, 0, BufRef{}, dec_qkv, 0, n_tok, D, D, false, false, 1.0f);
            {
                struct { uint32_t n_tok, Tv, H, hd; float eps, scale; } a = { n_tok, Tv, H, hd, hp.dec_rms_eps, kq_scale };
                [enc setComputePipelineState:p_dec_b_ca];
                [enc setBuffer:dec_qkv offset:0 atIndex:0];
                [enc setBuffer:db.cross_q_norm.buf offset:db.cross_q_norm.off atIndex:1];
                [enc setBuffer:ck_buf offset:ckv_base_off + l * ckv_layer_bytes atIndex:2];
                [enc setBuffer:cv_buf offset:ckv_base_off + l * ckv_layer_bytes atIndex:3];
                [enc setBuffer:dec_h offset:0 atIndex:4];
                [enc setBytes:&a length:sizeof(a) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(H, n_tok, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            encode_gemm(enc, db.cross_o_w, dec_h, 0, BufRef{}, dec_x, 0, n_tok, D, D, true, true, 1.0f);

            encode_rmsnorm(enc, dec_x, db.norm_ff, dec_h, n_tok, D, hp.dec_rms_eps);
            encode_gemm(enc, db.ff_gu_w, dec_h, 0, BufRef{}, dec_gu, 0, n_tok, 2 * dff, D, false, false, 1.0f);
            {
                struct { uint32_t rows, dff; } a = { n_tok, dff };
                [enc setComputePipelineState:p_swiglu];
                [enc setBuffer:dec_gu offset:0 atIndex:0];
                [enc setBuffer:dec_sw offset:0 atIndex:1];
                [enc setBytes:&a length:sizeof(a) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(dff / 4, n_tok, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            encode_gemm(enc, db.ff_down_w, dec_sw, 0, BufRef{}, dec_x, 0, n_tok, D, dff, true, true, 1.0f);
        }

        encode_rmsnorm(enc, dec_x, dec_final_norm, dec_h, n_tok, D, hp.dec_rms_eps);
        encode_gemm(enc, dec_embed, dec_h, 0, BufRef{}, dec_logits, 0, n_tok, V, D, true, false, 1.0f);
        {
            struct { uint32_t rows, V; } a = { n_tok, V };
            [enc setComputePipelineState:p_argmax_b];
            [enc setBuffer:dec_logits offset:0 atIndex:0];
            [enc setBuffer:am_buf offset:am_off atIndex:1];
            [enc setBytes:&a length:sizeof(a) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(n_tok, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    // Batched multi-chunk prompt prefill: reads 78 MB decoder weights ONCE across all
    // n_chunks streams and evaluates lm_head ONLY on each stream's last prompt token!
    void encode_decoder_batch_prefill(id<MTLComputeCommandEncoder> enc,
                                      const int *                  chunk_ids,
                                      int                          n_chunks,
                                      uint32_t                     P,
                                      uint32_t                     cap,
                                      id<MTLBuffer>                sk_buf,
                                      id<MTLBuffer>                sv_buf,
                                      size_t                       skv_stream_bytes,
                                      id<MTLBuffer>                ck_buf,
                                      id<MTLBuffer>                cv_buf,
                                      const uint32_t *             ckv_off_half,
                                      const int *                  T_vals,
                                      id<MTLBuffer>                am_buf,
                                      size_t                       am_stride_bytes) {
        if (n_chunks <= 0) return;
        const uint32_t M_p = static_cast<uint32_t>(n_chunks) * P;
        const uint32_t D   = hp.dec_d_model;
        const uint32_t H   = hp.dec_n_heads;
        const uint32_t Hkv = hp.dec_n_kv_heads;
        const uint32_t hd  = hp.dec_head_dim;
        const uint32_t dff = hp.dec_d_ff;
        const uint32_t V   = hp.vocab_size;
        const float kq_scale = static_cast<float>(std::pow(static_cast<double>(hd), -0.5));
        const size_t skv_layer_bytes = static_cast<size_t>(Hkv) * cap * hd * sizeof(uint16_t);
        const size_t qkv_row_bytes   = static_cast<size_t>(H + 2 * Hkv) * hd * sizeof(uint16_t);
        const size_t h_row_bytes     = static_cast<size_t>(D) * sizeof(uint16_t);

        {
            struct { uint32_t n_tok, D; } a = { M_p, D };
            if (dec_embed.is_split) {
                [enc setComputePipelineState:p_emb_sq8_b];
                [enc setBuffer:split_qs_buf offset:dec_embed.qs_off atIndex:0];
                [enc setBuffer:split_ds_buf offset:dec_embed.ds_off atIndex:1];
                [enc setBuffer:dec_toks offset:0 atIndex:2];
                [enc setBuffer:dec_x offset:0 atIndex:3];
                [enc setBytes:&a length:sizeof(a) atIndex:4];
            } else {
                [enc setComputePipelineState:p_emb_q4_b];
                [enc setBuffer:dec_embed.buf offset:dec_embed.off atIndex:0];
                [enc setBuffer:dec_toks offset:0 atIndex:1];
                [enc setBuffer:dec_x offset:0 atIndex:2];
                [enc setBytes:&a length:sizeof(a) atIndex:3];
            }
            [enc dispatchThreads:MTLSizeMake(D, M_p, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        for (int l = 0; l < hp.dec_n_layers; ++l) {
            const DecBlockRefs & db = dec_blocks[l];
            encode_rmsnorm(enc, dec_x, db.norm_self, dec_h, M_p, D, hp.dec_rms_eps);
            encode_gemm(enc, db.self_qkv_w, dec_h, 0, BufRef{}, dec_qkv, 0, M_p, (H + 2 * Hkv) * hd, D, false, false, 1.0f);
            {
                struct { uint32_t n_tok, pos0, H, Hkv, hd, cap; float eps, log2_theta, scale; } a = {
                    P, 0u, H, Hkv, hd, cap, hp.dec_rms_eps, dec_log2_theta, kq_scale
                };
                for (int c = 0; c < n_chunks; ++c) {
                    const int b = chunk_ids[c];
                    const size_t skv_off = static_cast<size_t>(b) * skv_stream_bytes + l * skv_layer_bytes;
                    const size_t qkv_off = static_cast<size_t>(c) * P * qkv_row_bytes;
                    const size_t h_off   = static_cast<size_t>(c) * P * h_row_bytes;
                    [enc setComputePipelineState:p_dec_b_qkv];
                    [enc setBuffer:dec_qkv offset:qkv_off atIndex:0];
                    [enc setBuffer:db.self_q_norm.buf offset:db.self_q_norm.off atIndex:1];
                    [enc setBuffer:db.self_k_norm.buf offset:db.self_k_norm.off atIndex:2];
                    [enc setBuffer:dec_Q offset:0 atIndex:3];
                    [enc setBuffer:sk_buf offset:skv_off atIndex:4];
                    [enc setBuffer:sv_buf offset:skv_off atIndex:5];
                    [enc setBytes:&a length:sizeof(a) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(H + Hkv, P, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    [enc setComputePipelineState:p_dec_b_sa];
                    [enc setBuffer:dec_Q offset:0 atIndex:0];
                    [enc setBuffer:sk_buf offset:skv_off atIndex:1];
                    [enc setBuffer:sv_buf offset:skv_off atIndex:2];
                    [enc setBuffer:dec_h offset:h_off atIndex:3];
                    [enc setBytes:&a length:sizeof(a) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(H, P, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            }
            encode_gemm(enc, db.self_o_w, dec_h, 0, BufRef{}, dec_x, 0, M_p, D, D, true, true, 1.0f);

            encode_rmsnorm(enc, dec_x, db.norm_cross, dec_h, M_p, D, hp.dec_rms_eps);
            encode_gemm(enc, db.cross_q_w, dec_h, 0, BufRef{}, dec_qkv, 0, M_p, D, D, false, false, 1.0f);
            for (int c = 0; c < n_chunks; ++c) {
                const int b = chunk_ids[c];
                const uint32_t Tv = static_cast<uint32_t>(T_vals[b]);
                const size_t ckv_layer_bytes = static_cast<size_t>(H) * Tv * hd * sizeof(uint16_t);
                const size_t ckv_off = static_cast<size_t>(ckv_off_half[b]) * sizeof(uint16_t) + l * ckv_layer_bytes;
                const size_t row_off = static_cast<size_t>(c) * P * h_row_bytes;
                struct { uint32_t n_tok, Tv, H, hd; float eps, scale; } a = { P, Tv, H, hd, hp.dec_rms_eps, kq_scale };
                [enc setComputePipelineState:p_dec_b_ca];
                [enc setBuffer:dec_qkv offset:row_off atIndex:0];
                [enc setBuffer:db.cross_q_norm.buf offset:db.cross_q_norm.off atIndex:1];
                [enc setBuffer:ck_buf offset:ckv_off atIndex:2];
                [enc setBuffer:cv_buf offset:ckv_off atIndex:3];
                [enc setBuffer:dec_h offset:row_off atIndex:4];
                [enc setBytes:&a length:sizeof(a) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(H, P, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            encode_gemm(enc, db.cross_o_w, dec_h, 0, BufRef{}, dec_x, 0, M_p, D, D, true, true, 1.0f);

            encode_rmsnorm(enc, dec_x, db.norm_ff, dec_h, M_p, D, hp.dec_rms_eps);
            encode_gemm(enc, db.ff_gu_w, dec_h, 0, BufRef{}, dec_gu, 0, M_p, 2 * dff, D, false, false, 1.0f);
            {
                struct { uint32_t rows, dff; } a = { M_p, dff };
                [enc setComputePipelineState:p_swiglu];
                [enc setBuffer:dec_gu offset:0 atIndex:0];
                [enc setBuffer:dec_sw offset:0 atIndex:1];
                [enc setBytes:&a length:sizeof(a) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(dff / 4, M_p, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            encode_gemm(enc, db.ff_down_w, dec_sw, 0, BufRef{}, dec_x, 0, M_p, D, dff, true, true, 1.0f);
        }

        // Only evaluate final norm + lm_head + argmax on each stream's LAST prompt token!
        for (int c = 0; c < n_chunks; ++c) {
            encode_rmsnorm(enc, dec_x, dec_final_norm, dec_h, 1, D, hp.dec_rms_eps,
                           static_cast<size_t>(c * P + (P - 1)) * D * sizeof(float),
                           static_cast<size_t>(c) * D * sizeof(uint16_t));
        }
        encode_gemm(enc, dec_embed, dec_h, 0, BufRef{}, dec_logits, 0, static_cast<uint32_t>(n_chunks), V, D, true, false, 1.0f);
        for (int c = 0; c < n_chunks; ++c) {
            const int b = chunk_ids[c];
            struct { uint32_t rows, V; } a = { 1u, V };
            [enc setComputePipelineState:p_argmax_b];
            [enc setBuffer:dec_logits offset:static_cast<size_t>(c) * V * sizeof(float) atIndex:0];
            [enc setBuffer:am_buf offset:static_cast<size_t>(b) * am_stride_bytes atIndex:1];
            [enc setBytes:&a length:sizeof(a) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    void encode_decoder_single_step(id<MTLComputeCommandEncoder> enc, uint32_t cap,
                                    id<MTLBuffer> sk_buf = nil, id<MTLBuffer> sv_buf = nil, size_t skv_base_off = 0,
                                    id<MTLBuffer> ck_buf = nil, id<MTLBuffer> cv_buf = nil, size_t ckv_base_off = 0,
                                    uint32_t tv_override = 0) {
        if (sk_buf == nil) { sk_buf = self_k; sv_buf = self_v; skv_base_off = 0; }
        if (ck_buf == nil) { ck_buf = cross_k; cv_buf = cross_v; ckv_base_off = 0; }
        const uint32_t D   = hp.dec_d_model;
        const uint32_t H   = hp.dec_n_heads;
        const uint32_t Hkv = hp.dec_n_kv_heads;
        const uint32_t hd  = hp.dec_head_dim;
        const uint32_t dff = hp.dec_d_ff;
        const uint32_t V   = hp.vocab_size;
        const uint32_t Tv  = tv_override > 0 ? tv_override : (uint32_t)cached_T_valid;
        const float kq_scale = static_cast<float>(std::pow(static_cast<double>(hd), -0.5));
        const size_t skv_layer_bytes = static_cast<size_t>(Hkv) * cap * hd * sizeof(uint16_t);
        const size_t ckv_layer_bytes = static_cast<size_t>(H) * Tv * hd * sizeof(uint16_t);

        if (dec_embed.is_split) {
            [enc setComputePipelineState:p_emb_sq8_s];
            [enc setBuffer:split_qs_buf offset:dec_embed.qs_off atIndex:0];
            [enc setBuffer:split_ds_buf offset:dec_embed.ds_off atIndex:1];
            [enc setBuffer:dec_state offset:0 atIndex:2];
            [enc setBuffer:dec_x offset:0 atIndex:3];
            [enc setBytes:&D length:sizeof(D) atIndex:4];
        } else {
            [enc setComputePipelineState:p_emb_q4_s];
            [enc setBuffer:dec_embed.buf offset:dec_embed.off atIndex:0];
            [enc setBuffer:dec_state offset:0 atIndex:1];
            [enc setBuffer:dec_x offset:0 atIndex:2];
            [enc setBytes:&D length:sizeof(D) atIndex:3];
        }
        [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        for (int l = 0; l < hp.dec_n_layers; ++l) {
            const DecBlockRefs & db = dec_blocks[l];
            encode_gemv_rms_step(enc, db.self_qkv_w, db.norm_self, dec_x, dec_qkv, (H + 2 * Hkv) * hd, D, false, false);

            {
                struct { uint32_t H, Hkv, hd, cap; float eps, log2_theta, scale; } a = {
                    H, Hkv, hd, cap, hp.dec_rms_eps, dec_log2_theta, kq_scale
                };
                [enc setComputePipelineState:p_dec_s_sa];
                [enc setBuffer:dec_qkv offset:0 atIndex:0];
                [enc setBuffer:db.self_q_norm.buf offset:db.self_q_norm.off atIndex:1];
                [enc setBuffer:db.self_k_norm.buf offset:db.self_k_norm.off atIndex:2];
                [enc setBuffer:sk_buf offset:skv_base_off + l * skv_layer_bytes atIndex:3];
                [enc setBuffer:sv_buf offset:skv_base_off + l * skv_layer_bytes atIndex:4];
                [enc setBuffer:dec_h offset:0 atIndex:5];
                [enc setBuffer:dec_state offset:0 atIndex:6];
                [enc setBytes:&a length:sizeof(a) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            encode_gemv_step(enc, db.self_o_w, dec_h, dec_x, D, D, true, true);

            encode_gemv_rms_step(enc, db.cross_q_w, db.norm_cross, dec_x, dec_qkv, D, D, false, false);

            {
                struct { uint32_t Tv, H, hd; float eps, scale; } a = { Tv, H, hd, hp.dec_rms_eps, kq_scale };
                [enc setComputePipelineState:p_dec_s_ca];
                [enc setBuffer:dec_qkv offset:0 atIndex:0];
                [enc setBuffer:db.cross_q_norm.buf offset:db.cross_q_norm.off atIndex:1];
                [enc setBuffer:ck_buf offset:ckv_base_off + l * ckv_layer_bytes atIndex:2];
                [enc setBuffer:cv_buf offset:ckv_base_off + l * ckv_layer_bytes atIndex:3];
                [enc setBuffer:dec_h offset:0 atIndex:4];
                [enc setBuffer:dec_state offset:0 atIndex:5];
                [enc setBytes:&a length:sizeof(a) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            encode_gemv_step(enc, db.cross_o_w, dec_h, dec_x, D, D, true, true);

            if (db.ff_gu_w.is_split && D == 1024) {
                struct { uint32_t N, K, add_res; float eps; } args = { dff, D, 0u, hp.dec_rms_eps };
                [enc setComputePipelineState:p_gemv_rms_swi_sq8];
                [enc setBuffer:split_qs_buf offset:db.ff_gu_w.qs_off atIndex:0];
                [enc setBuffer:split_ds_buf offset:db.ff_gu_w.ds_off atIndex:1];
                [enc setBuffer:dec_x offset:0 atIndex:2];
                [enc setBuffer:db.norm_ff.buf offset:db.norm_ff.off atIndex:3];
                [enc setBuffer:dec_sw offset:0 atIndex:4];
                [enc setBuffer:dec_state offset:0 atIndex:5];
                [enc setBytes:&args length:sizeof(args) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((dff + 3) / 4, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                encode_gemv_rms_step(enc, db.ff_gu_w, db.norm_ff, dec_x, dec_gu, 2 * dff, D, false, false);
                [enc setComputePipelineState:p_swiglu_s];
                [enc setBuffer:dec_gu offset:0 atIndex:0];
                [enc setBuffer:dec_sw offset:0 atIndex:1];
                [enc setBuffer:dec_state offset:0 atIndex:2];
                [enc setBytes:&dff length:sizeof(dff) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(dff / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            encode_gemv_step(enc, db.ff_down_w, dec_sw, dec_x, D, dff, true, true);
        }

        encode_gemv_rms_step(enc, dec_embed, dec_final_norm, dec_x, dec_logits, V, D, true, false);

        [enc setComputePipelineState:p_argmax_s];
        [enc setBuffer:dec_logits offset:0 atIndex:0];
        [enc setBuffer:dec_state offset:0 atIndex:1];
        [enc setBytes:&V length:sizeof(V) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_decoder_batch_step(id<MTLComputeCommandEncoder> enc,
                                   uint32_t                     n_active,
                                   uint32_t                     cap,
                                   id<MTLBuffer>                sk_buf,
                                   id<MTLBuffer>                sv_buf,
                                   id<MTLBuffer>                ck_buf,
                                   id<MTLBuffer>                cv_buf) {
        const uint32_t D   = hp.dec_d_model;
        const uint32_t H   = hp.dec_n_heads;
        const uint32_t Hkv = hp.dec_n_kv_heads;
        const uint32_t hd  = hp.dec_head_dim;
        const uint32_t dff = hp.dec_d_ff;
        const uint32_t V   = hp.vocab_size;
        const float kq_scale = static_cast<float>(std::pow(static_cast<double>(hd), -0.5));

        if (dec_embed.is_split) {
            [enc setComputePipelineState:p_bstep_emb_sq8];
            [enc setBuffer:split_qs_buf offset:dec_embed.qs_off atIndex:0];
            [enc setBuffer:split_ds_buf offset:dec_embed.ds_off atIndex:1];
            [enc setBuffer:bdec_state offset:0 atIndex:2];
            [enc setBuffer:dec_x offset:0 atIndex:3];
            [enc setBytes:&D length:sizeof(D) atIndex:4];
        } else {
            [enc setComputePipelineState:p_bstep_emb_q4];
            [enc setBuffer:dec_embed.buf offset:dec_embed.off atIndex:0];
            [enc setBuffer:bdec_state offset:0 atIndex:1];
            [enc setBuffer:dec_x offset:0 atIndex:2];
            [enc setBytes:&D length:sizeof(D) atIndex:3];
        }
        [enc dispatchThreads:MTLSizeMake(D, n_active, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        for (int l = 0; l < hp.dec_n_layers; ++l) {
            const DecBlockRefs & db = dec_blocks[l];
            encode_rmsnorm(enc, dec_x, db.norm_self, dec_h, n_active, D, hp.dec_rms_eps);
            encode_gemm(enc, db.self_qkv_w, dec_h, 0, BufRef{}, dec_qkv, 0, n_active, (H + 2 * Hkv) * hd, D, false, false, 1.0f);
            {
                struct { uint32_t H, Hkv, hd, cap, n_layers, layer_idx; float eps, log2_theta, scale; } a = {
                    H, Hkv, hd, cap, (uint32_t)hp.dec_n_layers, (uint32_t)l, hp.dec_rms_eps, dec_log2_theta, kq_scale
                };
                [enc setComputePipelineState:p_bstep_sa];
                [enc setBuffer:dec_qkv offset:0 atIndex:0];
                [enc setBuffer:db.self_q_norm.buf offset:db.self_q_norm.off atIndex:1];
                [enc setBuffer:db.self_k_norm.buf offset:db.self_k_norm.off atIndex:2];
                [enc setBuffer:sk_buf offset:0 atIndex:3];
                [enc setBuffer:sv_buf offset:0 atIndex:4];
                [enc setBuffer:dec_h offset:0 atIndex:5];
                [enc setBuffer:bdec_state offset:0 atIndex:6];
                [enc setBytes:&a length:sizeof(a) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(H, n_active, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            encode_gemm(enc, db.self_o_w, dec_h, 0, BufRef{}, dec_x, 0, n_active, D, D, true, true, 1.0f);

            encode_rmsnorm(enc, dec_x, db.norm_cross, dec_h, n_active, D, hp.dec_rms_eps);
            encode_gemm(enc, db.cross_q_w, dec_h, 0, BufRef{}, dec_qkv, 0, n_active, D, D, false, false, 1.0f);
            {
                struct { uint32_t H, hd, layer_idx; float eps, scale; } a = {
                    H, hd, (uint32_t)l, hp.dec_rms_eps, kq_scale
                };
                [enc setComputePipelineState:p_bstep_ca];
                [enc setBuffer:dec_qkv offset:0 atIndex:0];
                [enc setBuffer:db.cross_q_norm.buf offset:db.cross_q_norm.off atIndex:1];
                [enc setBuffer:ck_buf offset:0 atIndex:2];
                [enc setBuffer:cv_buf offset:0 atIndex:3];
                [enc setBuffer:dec_h offset:0 atIndex:4];
                [enc setBuffer:bdec_state offset:0 atIndex:5];
                [enc setBytes:&a length:sizeof(a) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(H, n_active, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            encode_gemm(enc, db.cross_o_w, dec_h, 0, BufRef{}, dec_x, 0, n_active, D, D, true, true, 1.0f);

            encode_rmsnorm(enc, dec_x, db.norm_ff, dec_h, n_active, D, hp.dec_rms_eps);
            encode_gemm(enc, db.ff_gu_w, dec_h, 0, BufRef{}, dec_gu, 0, n_active, 2 * dff, D, false, false, 1.0f);
            {
                struct { uint32_t rows, dff; } a = { n_active, dff };
                [enc setComputePipelineState:p_swiglu];
                [enc setBuffer:dec_gu offset:0 atIndex:0];
                [enc setBuffer:dec_sw offset:0 atIndex:1];
                [enc setBytes:&a length:sizeof(a) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(dff / 4, n_active, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            encode_gemm(enc, db.ff_down_w, dec_sw, 0, BufRef{}, dec_x, 0, n_active, D, dff, true, true, 1.0f);
        }

        encode_rmsnorm(enc, dec_x, dec_final_norm, dec_h, n_active, D, hp.dec_rms_eps);
        encode_gemm(enc, dec_embed, dec_h, 0, BufRef{}, dec_logits, 0, n_active, V, D, true, false, 1.0f);
        [enc setComputePipelineState:p_bstep_argmax];
        [enc setBuffer:dec_logits offset:0 atIndex:0];
        [enc setBuffer:bdec_state offset:0 atIndex:1];
        [enc setBytes:&V length:sizeof(V) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n_active, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Zero-downside lossless 2-gram lookup in generated history for self-speculative verify
    static int find_ngram_draft(const std::vector<int32_t> & gen, int max_draft, int32_t * out_draft) {
        const int n = static_cast<int>(gen.size());
        if (n < 5 || max_draft < 2) return 0;
        const int32_t t0 = gen[n - 2];
        const int32_t t1 = gen[n - 1];
        for (int i = n - 4; i >= 0; --i) {
            if (gen[i] == t0 && gen[i + 1] == t1) {
                int avail = std::min(max_draft, n - 2 - (i + 2));
                if (avail >= 2) {
                    for (int k = 0; k < avail; ++k) out_draft[k] = gen[i + 2 + k];
                    return avail;
                }
            }
        }
        return 0;
    }

    bool finish_decode_loop(int                           cur_pos,
                            int32_t                       next_tok,
                            int                           cap,
                            const std::function<bool()> & poll_abort,
                            MetalRunResult &              out) {
        constexpr int K_STEPS = 16;
        while (true) {
            if (poll_abort && poll_abort()) {
                out.aborted = true;
                return true;
            }

            // Lossless N-gram self-speculative verify (M <= 7 runs at ~0.65ms = 1-step cost!)
            int32_t ng_draft[6];
            int ng_max = std::min(6, std::max(0, cap - cur_pos - 2));
            int ng_len = find_ngram_draft(out.generated, ng_max, ng_draft);
            if (ng_len >= 2) {
                int32_t * toks_ptr = static_cast<int32_t *>([dec_toks contents]);
                toks_ptr[0] = next_tok;
                for (int k = 0; k < ng_len; ++k) toks_ptr[1 + k] = ng_draft[k];
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode_decoder_batched(enc, (uint32_t)(1 + ng_len), (uint32_t)cur_pos, (uint32_t)cap);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if ([cb status] != MTLCommandBufferStatusCompleted) return false;
                }
                const int32_t * bam = static_cast<const int32_t *>([dec_argmax contents]);
                int acc = 0;
                while (acc < ng_len) {
                    int32_t pred = bam[acc];
                    if (pred == ng_draft[acc]) {
                        if (pred == hp.eos_id) {
                            out.eos = true;
                            return true;
                        }
                        out.generated.push_back(pred);
                        acc++;
                    } else {
                        break;
                    }
                }
                int32_t corr = bam[acc];
                if (corr == hp.eos_id) {
                    out.eos = true;
                    return true;
                }
                out.generated.push_back(corr);
                cur_pos  = cur_pos + acc + 1;
                next_tok = corr;
                if (cur_pos + 1 >= cap) {
                    out.truncated = true;
                    return true;
                }
                if (acc >= 2) {
                    continue;
                }
            }

            auto * st = static_cast<DecodeStateHost *>([dec_state contents]);
            st->cur_token = next_tok;
            st->pos       = cur_pos;
            st->done      = 0;
            st->eos_id    = hp.eos_id;
            st->cap       = cap;
            st->n_out     = 0;
            st->truncated = 0;

            int steps = std::min(K_STEPS, std::max(1, cap - cur_pos - 1));
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int s = 0; s < steps; ++s) {
                    encode_decoder_single_step(enc, (uint32_t)cap);
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if ([cb status] != MTLCommandBufferStatusCompleted) {
                    return false;
                }
            }

            st = static_cast<DecodeStateHost *>([dec_state contents]);
            for (int i = 0; i < st->n_out; ++i) {
                int32_t tok = st->out_tokens[i];
                if (tok == hp.eos_id) {
                    out.eos = true;
                    return true;
                }
                out.generated.push_back(tok);
            }
            cur_pos  = st->pos;
            next_tok = st->cur_token;
            if (st->truncated) {
                out.truncated = true;
                return true;
            }
            if (st->done) {
                out.eos = true;
                return true;
            }
        }
    }

    bool finish_decode_after_prefill(int                           P,
                                     int                           n_draft,
                                     const std::vector<int32_t> *  draft_tokens,
                                     int                           cap,
                                     bool                          want_lang_scores,
                                     bool                          probe_only,
                                     const std::function<bool()> & poll_abort,
                                     MetalRunResult &              out) {
        if (want_lang_scores && P >= 2) {
            const float * row0 = static_cast<const float *>([dec_logits contents]) +
                                 static_cast<size_t>(P - 2) * hp.vocab_size;
            out.lang_scores.assign(hp.prompt_language_ids.size(), -INFINITY);
            for (size_t i = 0; i < hp.prompt_language_ids.size(); ++i) {
                const int32_t id = hp.prompt_language_ids[i];
                if (id >= 0 && id < hp.vocab_size) {
                    out.lang_scores[i] = row0[id];
                }
            }
        }
        if (probe_only) {
            return true;
        }

        const int32_t * am = static_cast<const int32_t *>([dec_argmax contents]);
        int k_accept = 0;
        if (n_draft > 0 && draft_tokens != nullptr) {
            while (k_accept < n_draft) {
                int32_t pred = am[P - 1 + k_accept];
                if (pred == (*draft_tokens)[k_accept]) {
                    if (pred == hp.eos_id) {
                        out.eos = true;
                        return true;
                    }
                    out.generated.push_back(pred);
                    k_accept++;
                    if (P + k_accept >= cap) {
                        out.truncated = true;
                        return true;
                    }
                } else {
                    break;
                }
            }
        }
        int32_t next_tok = am[P - 1 + k_accept];
        if (next_tok == hp.eos_id) {
            out.eos = true;
            return true;
        }
        out.generated.push_back(next_tok);
        int cur_pos = P + k_accept;
        if (cur_pos + 1 >= cap) {
            out.truncated = true;
            return true;
        }
        return finish_decode_loop(cur_pos, next_tok, cap, poll_abort, out);
    }
};

MetalEngine::MetalEngine() : impl_(std::make_unique<Impl>()) {}
MetalEngine::~MetalEngine() = default;

std::unique_ptr<MetalEngine> MetalEngine::create(ggml_backend_t backend, const HParams & hp, const Weights & w) {
    if (backend == nullptr || !ggml_backend_is_metal(backend)) {
        return nullptr;
    }
    if (hp.sub_kernel != 3 || hp.sub_stride != 2 || hp.enc_conv_kernel != 9 ||
        hp.enc_head_dim > 128 || hp.dec_head_dim != 128 ||
        (hp.enc_d_model % 32) != 0 || (hp.enc_d_ff % 32) != 0 ||
        (hp.dec_d_model % 32) != 0 || (hp.dec_d_ff % 32) != 0 ||
        (hp.sub_channels % 64) != 0 || hp.dec_n_heads > 16) {
        return nullptr;
    }

    void * raw_dev = nullptr;
    void * raw_q   = nullptr;
    if (!ggml_backend_metal_get_device_and_queue(backend, &raw_dev, &raw_q) || raw_dev == nullptr || raw_q == nullptr) {
        return nullptr;
    }

    std::unique_ptr<MetalEngine> eng(new MetalEngine());
    Impl & im = *eng->impl_;
    im.dev   = (__bridge id<MTLDevice>)raw_dev;
    im.queue = (__bridge id<MTLCommandQueue>)raw_q;
    im.hp    = hp;
    im.weights_ptr = &w;
    im.enc_log2_theta = static_cast<float>(std::log2(static_cast<double>(hp.enc_rope_theta)));
    im.dec_log2_theta = static_cast<float>(std::log2(static_cast<double>(hp.dec_rope_theta)));

    if (!bind_tensor(w.pre_encode.conv0_w, im.pre_conv0_w) ||
        !bind_tensor(w.pre_encode.conv0_b, im.pre_conv0_b) ||
        !bind_tensor(w.pre_encode.out_w, im.pre_out_w) ||
        !bind_tensor(w.pre_encode.out_b, im.pre_out_b) ||
        im.pre_conv0_w.type != GGML_TYPE_F32 ||
        !is_supported_quant(im.pre_out_w.type)) {
        return nullptr;
    }

    // Pre-convert tiny F32 pre_encode pointwise weights to F16 once at load
    const size_t n_rest = w.pre_encode.dw_w.size();
    im.pre_dw_w.resize(n_rest); im.pre_dw_b.resize(n_rest);
    im.pre_pw_b.resize(n_rest); im.pre_pw_f16_off.resize(n_rest);
    size_t total_pw_f16_bytes = 0;
    for (size_t i = 0; i < n_rest; ++i) {
        if (!bind_tensor(w.pre_encode.dw_w[i], im.pre_dw_w[i]) ||
            !bind_tensor(w.pre_encode.dw_b[i], im.pre_dw_b[i]) ||
            !bind_tensor(w.pre_encode.pw_b[i], im.pre_pw_b[i]) ||
            im.pre_dw_w[i].type != GGML_TYPE_F32 ||
            w.pre_encode.pw_w[i] == nullptr ||
            w.pre_encode.pw_w[i]->type != GGML_TYPE_F32) {
            return nullptr;
        }
        im.pre_pw_f16_off[i] = total_pw_f16_bytes;
        total_pw_f16_bytes += align256(static_cast<size_t>(ggml_nelements(w.pre_encode.pw_w[i])) * sizeof(uint16_t));
    }
    if (total_pw_f16_bytes > 0) {
        im.pre_pw_f16_buf = [im.dev newBufferWithLength:total_pw_f16_bytes options:MTLResourceStorageModeShared];
        uint8_t * pw_base = static_cast<uint8_t *>([im.pre_pw_f16_buf contents]);
        std::vector<float> tmp_pw;
        for (size_t i = 0; i < n_rest; ++i) {
            const size_t ne = static_cast<size_t>(ggml_nelements(w.pre_encode.pw_w[i]));
            tmp_pw.resize(ne);
            ggml_backend_tensor_get(w.pre_encode.pw_w[i], tmp_pw.data(), 0, ne * sizeof(float));
            __fp16 * dst_h = reinterpret_cast<__fp16 *>(pw_base + im.pre_pw_f16_off[i]);
            for (size_t k = 0; k < ne; ++k) dst_h[k] = static_cast<__fp16>(tmp_pw[k]);
        }
    }
    // Pre-transpose [C, 9] conv0_w & dw_w -> [9, C] once at load for coalesced unit-stride reads!
    {
        const size_t C = static_cast<size_t>(hp.sub_channels);
        const size_t one_bytes = align256(9u * C * sizeof(float));
        im.pre_conv0_t_off = 0;
        im.pre_dw_t_off.resize(n_rest);
        for (size_t i = 0; i < n_rest; ++i) im.pre_dw_t_off[i] = (1u + i) * one_bytes;
        im.pre_conv_t_buf = [im.dev newBufferWithLength:(1u + n_rest) * one_bytes options:MTLResourceStorageModeShared];
        uint8_t * base = static_cast<uint8_t *>([im.pre_conv_t_buf contents]);
        std::vector<float> tmp_c(9u * C);
        auto write_transposed = [&](ggml_tensor * t, size_t off) {
            ggml_backend_tensor_get(t, tmp_c.data(), 0, 9u * C * sizeof(float));
            float * dst = reinterpret_cast<float *>(base + off);
            for (size_t c = 0; c < C; ++c) {
                for (size_t k = 0; k < 9u; ++k) {
                    dst[k * C + c] = tmp_c[c * 9u + k];
                }
            }
        };
        write_transposed(w.pre_encode.conv0_w, im.pre_conv0_t_off);
        for (size_t i = 0; i < n_rest; ++i) {
            write_transposed(w.pre_encode.dw_w[i], im.pre_dw_t_off[i]);
        }
    }

    im.enc_blocks.resize(hp.enc_n_layers);
    const size_t dw_w_floats = static_cast<size_t>(hp.enc_d_model) * hp.enc_conv_kernel;
    const size_t dw_b_floats = static_cast<size_t>(hp.enc_d_model);
    const size_t per_layer_bytes = (dw_w_floats + dw_b_floats) * sizeof(float);
    im.folded_dw_buf = [im.dev newBufferWithLength:per_layer_bytes * hp.enc_n_layers options:MTLResourceStorageModeShared];
    im.dummy_buf     = [im.dev newBufferWithLength:256 options:MTLResourceStorageModeShared];

    std::vector<float> tmp_w(dw_w_floats), tmp_b(dw_b_floats), alpha(dw_b_floats), beta(dw_b_floats);
    for (int i = 0; i < hp.enc_n_layers; ++i) {
        const EncBlock & src = w.blocks[i];
        EncBlockRefs & dst   = im.enc_blocks[i];
        if (src.ff1_gu_w == nullptr || src.ff2_gu_w == nullptr || src.attn_qkv_w == nullptr) {
            return nullptr;
        }
        if (!bind_tensor(src.norm_ff1_w, dst.norm_ff1) ||
            !bind_tensor(src.ff1_gu_w, dst.ff1_gu_w) || !bind_tensor(src.ff1_gu_b, dst.ff1_gu_b) ||
            !bind_tensor(src.ff1_down_w, dst.ff1_down_w) || !bind_tensor(src.ff1_down_b, dst.ff1_down_b) ||
            !bind_tensor(src.norm_attn_w, dst.norm_attn) ||
            !bind_tensor(src.attn_qkv_w, dst.attn_qkv_w) ||
            !bind_tensor(src.attn_q_norm, dst.attn_q_norm) || !bind_tensor(src.attn_k_norm, dst.attn_k_norm) ||
            !bind_tensor(src.attn_out_w, dst.attn_out_w) || !bind_tensor(src.attn_out_b, dst.attn_out_b) ||
            !bind_tensor(src.norm_conv_w, dst.norm_conv) ||
            !bind_tensor(src.conv_pw1_w, dst.conv_pw1_w) || !bind_tensor(src.conv_pw1_b, dst.conv_pw1_b) ||
            !bind_tensor(src.conv_pw2_w, dst.conv_pw2_w) || !bind_tensor(src.conv_pw2_b, dst.conv_pw2_b) ||
            !bind_tensor(src.norm_ff2_w, dst.norm_ff2) ||
            !bind_tensor(src.ff2_gu_w, dst.ff2_gu_w) || !bind_tensor(src.ff2_gu_b, dst.ff2_gu_b) ||
            !bind_tensor(src.ff2_down_w, dst.ff2_down_w) || !bind_tensor(src.ff2_down_b, dst.ff2_down_b)) {
            return nullptr;
        }
        for (ggml_type tp : { dst.ff1_gu_w.type, dst.ff1_down_w.type, dst.attn_qkv_w.type, dst.attn_out_w.type,
                              dst.conv_pw1_w.type, dst.conv_pw2_w.type, dst.ff2_gu_w.type, dst.ff2_down_w.type }) {
            if (!is_supported_quant(tp)) return nullptr;
        }
        ggml_backend_tensor_get(src.conv_dw_w, tmp_w.data(), 0, tmp_w.size() * sizeof(float));
        if (src.conv_dw_b != nullptr) {
            ggml_backend_tensor_get(src.conv_dw_b, tmp_b.data(), 0, tmp_b.size() * sizeof(float));
        } else {
            std::fill(tmp_b.begin(), tmp_b.end(), 0.0f);
        }
        ggml_backend_tensor_get(src.conv_bn_alpha, alpha.data(), 0, alpha.size() * sizeof(float));
        ggml_backend_tensor_get(src.conv_bn_beta, beta.data(), 0, beta.size() * sizeof(float));
        for (int c = 0; c < hp.enc_d_model; ++c) {
            for (int k = 0; k < hp.enc_conv_kernel; ++k) {
                tmp_w[static_cast<size_t>(c) * hp.enc_conv_kernel + k] *= alpha[c];
            }
            tmp_b[c] = tmp_b[c] * alpha[c] + beta[c];
        }
        dst.dw_w_off = i * per_layer_bytes;
        dst.dw_b_off = dst.dw_w_off + dw_w_floats * sizeof(float);
        uint8_t * base = static_cast<uint8_t *>([im.folded_dw_buf contents]);
        std::memcpy(base + dst.dw_w_off, tmp_w.data(), dw_w_floats * sizeof(float));
        std::memcpy(base + dst.dw_b_off, tmp_b.data(), dw_b_floats * sizeof(float));
    }

    if (!bind_tensor(w.enc_final_norm, im.enc_final_norm) ||
        !bind_tensor(w.enc_dec_proj, im.enc_dec_proj) ||
        !bind_tensor(w.dec_embed, im.dec_embed) ||
        !bind_tensor(w.dec_final_norm, im.dec_final_norm) ||
        !is_supported_quant(im.enc_dec_proj.type) ||
        !is_supported_quant(im.dec_embed.type)) {
        return nullptr;
    }

    im.dec_blocks.resize(hp.dec_n_layers);
    for (int l = 0; l < hp.dec_n_layers; ++l) {
        const DecBlock & src = w.dec_blocks[l];
        DecBlockRefs & dst   = im.dec_blocks[l];
        if (src.self_qkv_w == nullptr || src.ff_gu_w == nullptr) {
            return nullptr;
        }
        if (!bind_tensor(src.norm_self_w, dst.norm_self) ||
            !bind_tensor(src.self_qkv_w, dst.self_qkv_w) ||
            !bind_tensor(src.self_q_norm, dst.self_q_norm) || !bind_tensor(src.self_k_norm, dst.self_k_norm) ||
            !bind_tensor(src.self_o_w, dst.self_o_w) ||
            !bind_tensor(src.norm_cross_w, dst.norm_cross) ||
            !bind_tensor(src.cross_q_w, dst.cross_q_w) ||
            !bind_tensor(src.cross_k_w, dst.cross_k_w) || !bind_tensor(src.cross_v_w, dst.cross_v_w) ||
            !bind_tensor(src.cross_q_norm, dst.cross_q_norm) || !bind_tensor(src.cross_k_norm, dst.cross_k_norm) ||
            !bind_tensor(src.cross_o_w, dst.cross_o_w) ||
            !bind_tensor(src.norm_ff_w, dst.norm_ff) ||
            !bind_tensor(src.ff_gu_w, dst.ff_gu_w) || !bind_tensor(src.ff_down_w, dst.ff_down_w)) {
            return nullptr;
        }
        for (ggml_type tp : { dst.self_qkv_w.type, dst.self_o_w.type, dst.cross_q_w.type, dst.cross_k_w.type,
                              dst.cross_v_w.type, dst.cross_o_w.type, dst.ff_gu_w.type, dst.ff_down_w.type }) {
            if (!is_supported_quant(tp)) return nullptr;
        }
    }

    @autoreleasepool {
        NSError * err = nil;
        MTLCompileOptions * opts = [MTLCompileOptions new];
        if (@available(macOS 15.0, iOS 18.0, *)) {
            opts.mathMode = MTLMathModeFast;
        }
        std::string full_src(kCohereV2MetalSourcePart1);
        full_src += kCohereV2MetalSourcePart2;
        full_src += kCohereV2MetalSourcePart3;
        im.lib = [im.dev newLibraryWithSource:[NSString stringWithUTF8String:full_src.c_str()]
                                      options:opts
                                        error:&err];
        if (im.lib == nil) {
            log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "%s: shader compile failed: %s", kMetalTag,
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            return nullptr;
        }
        auto make_pso = [&](const char * name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [im.lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (fn == nil) return nil;
            NSError * pe = nil;
            id<MTLComputePipelineState> pso = [im.dev newComputePipelineStateWithFunction:fn error:&pe];
            if (pso == nil) {
                log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "%s: pipeline %s failed: %s", kMetalTag, name,
                        pe ? [[pe localizedDescription] UTF8String] : "unknown");
            }
            return pso;
        };
        im.p_unpack_q8        = make_pso("unpack_q8_0_to_split");
        im.p_conv0            = make_pso("conv0_3x3_s2_silu");
        im.p_dw3x3            = make_pso("dw_conv3x3_s2_mask");
        im.p_pw1x1            = make_pso("pw1x1_f16_silu");
        im.p_gemm_sq8_f16     = make_pso("gemm_split_q8_0_to_f16");
        im.p_gemm_sq8_f32     = make_pso("gemm_split_q8_0_to_f32");
        im.p_gemm_sq8_nr32_m16_f16 = make_pso("gemm_split_q8_0_nr32_m16_to_f16");
        im.p_gemm_sq8_nr32_m16_f32 = make_pso("gemm_split_q8_0_nr32_m16_to_f32");
        im.p_gemm_sq8_nr32_m24_f16 = make_pso("gemm_split_q8_0_nr32_m24_to_f16");
        im.p_gemm_sq8_nr32_m24_f32 = make_pso("gemm_split_q8_0_nr32_m24_to_f32");
        im.p_gemm_sq8_sg1[0][0][0] = make_pso("gemm_sq8_sg1_m8_n8_f16");
        im.p_gemm_sq8_sg1[0][0][1] = make_pso("gemm_sq8_sg1_m8_n8_f32");
        im.p_gemm_sq8_sg1[0][1][0] = make_pso("gemm_sq8_sg1_m8_n16_f16");
        im.p_gemm_sq8_sg1[0][1][1] = make_pso("gemm_sq8_sg1_m8_n16_f32");
        im.p_gemm_sq8_sg1[1][0][0] = make_pso("gemm_sq8_sg1_m16_n8_f16");
        im.p_gemm_sq8_sg1[1][0][1] = make_pso("gemm_sq8_sg1_m16_n8_f32");
        im.p_gemm_sq8_sg1[1][1][0] = make_pso("gemm_sq8_sg1_m16_n16_f16");
        im.p_gemm_sq8_sg1[1][1][1] = make_pso("gemm_sq8_sg1_m16_n16_f32");
        im.p_gemm_sq8_sg1[2][0][0] = make_pso("gemm_sq8_sg1_m24_n8_f16");
        im.p_gemm_sq8_sg1[2][0][1] = make_pso("gemm_sq8_sg1_m24_n8_f32");
        im.p_gemm_sq8_sg1[2][1][0] = make_pso("gemm_sq8_sg1_m24_n16_f16");
        im.p_gemm_sq8_sg1[2][1][1] = make_pso("gemm_sq8_sg1_m24_n16_f32");
        im.p_gemm_sq8_sm_f16  = make_pso("gemm_split_q8_0_smallm_to_f16");
        im.p_gemm_sq8_sm_f32  = make_pso("gemm_split_q8_0_smallm_to_f32");
        im.p_gemm_q4_f16      = make_pso("gemm_q4_0_to_f16");
        im.p_gemm_q4_f32      = make_pso("gemm_q4_0_to_f32");
        im.p_rmsnorm          = make_pso("rmsnorm_f32_to_f16");
        im.p_swiglu           = make_pso("swiglu_f16");
        im.p_enc_qkv          = make_pso("enc_qk_norm_rope_split");
        im.p_enc_attn96       = make_pso("enc_flash_attn_tiled96");
        im.p_enc_attn_g       = make_pso("enc_flash_attn_generic");
        im.p_conf_conv        = make_pso("conformer_conv_fused");
        im.p_cross_kv         = make_pso("cross_kv_norm_transpose");
        im.p_emb_sq8_b        = make_pso("embed_split_q8_0_batched");
        im.p_emb_q4_b         = make_pso("embed_q4_0_batched");
        im.p_dec_b_qkv        = make_pso("dec_batch_qkv_prep");
        im.p_dec_b_sa         = make_pso("dec_batch_self_attn");
        im.p_dec_b_ca         = make_pso("dec_batch_cross_attn");
        im.p_argmax_b         = make_pso("argmax_rows_f32");
        im.p_emb_sq8_s        = make_pso("dec_step_embed_split_q8_0");
        im.p_emb_q4_s         = make_pso("dec_step_embed_q4_0");
        im.p_rms_s            = make_pso("dec_step_rmsnorm");
        im.p_gemv_sq8_f16     = make_pso("gemv_split_q8_0_step_f16");
        im.p_gemv_sq8_f32     = make_pso("gemv_split_q8_0_step_f32");
        im.p_gemv_rms_sq8_f16 = make_pso("gemv_rms_split_q8_0_step_f16");
        im.p_gemv_rms_sq8_f32 = make_pso("gemv_rms_split_q8_0_step_f32");
        im.p_gemv_rms_swi_sq8 = make_pso("gemv_rms_swiglu_split_q8_0_step");
        im.p_init_prefill_st  = make_pso("dec_init_state_from_prefill");
        im.p_gemv_q4_f16      = make_pso("gemv_q4_0_step_f16");
        im.p_gemv_q4_f32      = make_pso("gemv_q4_0_step_f32");
        im.p_dec_s_sa         = make_pso("dec_step_self_attn_fused");
        im.p_dec_s_ca         = make_pso("dec_step_cross_attn");
        im.p_swiglu_s         = make_pso("dec_step_swiglu");
        im.p_argmax_s         = make_pso("dec_step_argmax_update");
        im.p_bstep_emb_sq8    = make_pso("dec_bstep_embed_split_q8_0");
        im.p_bstep_emb_q4     = make_pso("dec_bstep_embed_q4_0");
        im.p_bstep_sa         = make_pso("dec_bstep_self_attn_fused");
        im.p_bstep_ca         = make_pso("dec_bstep_cross_attn");
        im.p_bstep_argmax     = make_pso("dec_bstep_argmax_update");

        if (!im.p_unpack_q8 || !im.p_conv0 || !im.p_dw3x3 || !im.p_pw1x1 ||
            !im.p_gemm_sq8_f16 || !im.p_gemm_sq8_f32 ||
            !im.p_gemm_sq8_nr32_m16_f16 || !im.p_gemm_sq8_nr32_m16_f32 || !im.p_gemm_sq8_nr32_m24_f16 || !im.p_gemm_sq8_nr32_m24_f32 ||
            !im.p_gemm_sq8_sm_f16 || !im.p_gemm_sq8_sm_f32 || !im.p_gemm_q4_f16 || !im.p_gemm_q4_f32 ||
            !im.p_rmsnorm || !im.p_swiglu || !im.p_enc_qkv || !im.p_enc_attn96 || !im.p_enc_attn_g ||
            !im.p_conf_conv || !im.p_cross_kv || !im.p_emb_sq8_b || !im.p_emb_q4_b || !im.p_dec_b_qkv ||
            !im.p_dec_b_sa || !im.p_dec_b_ca || !im.p_argmax_b || !im.p_emb_sq8_s || !im.p_emb_q4_s ||
            !im.p_rms_s || !im.p_gemv_sq8_f16 || !im.p_gemv_sq8_f32 || !im.p_gemv_rms_sq8_f16 ||
            !im.p_gemv_rms_sq8_f32 || !im.p_gemv_rms_swi_sq8 || !im.p_init_prefill_st ||
            !im.p_gemv_q4_f16 || !im.p_gemv_q4_f32 ||
            !im.p_dec_s_sa || !im.p_dec_s_ca || !im.p_swiglu_s || !im.p_argmax_s ||
            !im.p_bstep_emb_sq8 || !im.p_bstep_emb_q4 || !im.p_bstep_sa || !im.p_bstep_ca || !im.p_bstep_argmax) {
            return nullptr;
        }
    }

    // Collect all Q8_0 weights and repack once on GPU into 16-byte-aligned Private Split-Q8_0!
    std::vector<BufRef *> q8_refs;
    auto maybe_add = [&](BufRef & r) {
        if (r.type == GGML_TYPE_Q8_0 && r.n_blocks > 0) q8_refs.push_back(&r);
    };
    maybe_add(im.pre_out_w);
    for (auto & b : im.enc_blocks) {
        maybe_add(b.ff1_gu_w); maybe_add(b.ff1_down_w);
        maybe_add(b.attn_qkv_w); maybe_add(b.attn_out_w);
        maybe_add(b.conv_pw1_w); maybe_add(b.conv_pw2_w);
        maybe_add(b.ff2_gu_w); maybe_add(b.ff2_down_w);
    }
    maybe_add(im.enc_dec_proj);
    maybe_add(im.dec_embed);
    for (auto & b : im.dec_blocks) {
        maybe_add(b.self_qkv_w); maybe_add(b.self_o_w);
        maybe_add(b.cross_q_w); maybe_add(b.cross_k_w); maybe_add(b.cross_v_w); maybe_add(b.cross_o_w);
        maybe_add(b.ff_gu_w); maybe_add(b.ff_down_w);
    }

    if (!q8_refs.empty()) {
        size_t qs_total = 0, ds_total = 0;
        for (BufRef * r : q8_refs) {
            r->qs_off   = qs_total;
            r->ds_off   = ds_total;
            r->is_split = true;
            qs_total   += align256(static_cast<size_t>(r->n_blocks) * 32u);
            ds_total   += align256(static_cast<size_t>(r->n_blocks) * sizeof(uint16_t));
        }
        im.split_qs_buf = [im.dev newBufferWithLength:qs_total options:MTLResourceStorageModePrivate];
        im.split_ds_buf = [im.dev newBufferWithLength:ds_total options:MTLResourceStorageModePrivate];
        if (im.split_qs_buf == nil || im.split_ds_buf == nil) {
            return nullptr;
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [im.queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:im.p_unpack_q8];
            for (const BufRef * r : q8_refs) {
                uint32_t nb = r->n_blocks;
                [enc setBuffer:r->buf offset:r->off atIndex:0];
                [enc setBuffer:im.split_qs_buf offset:r->qs_off atIndex:1];
                [enc setBuffer:im.split_ds_buf offset:r->ds_off atIndex:2];
                [enc setBytes:&nb length:sizeof(nb) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(static_cast<size_t>(nb) * 4u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                return nullptr;
            }
        }
    }

    im.ensure_enc_buffers(1600, 256);
    im.ensure_dec_buffers(hp.gen_max_length, 64);

    log_msg(TRANSCRIBE_LOG_LEVEL_INFO, "%s: fused Metal fast path active (enc=%dL, dec=%dL, type=%s, split_q8=%zu)",
            kMetalTag, hp.enc_n_layers, hp.dec_n_layers, ggml_type_name(im.pre_out_w.type), q8_refs.size());
    return eng;
}

bool MetalEngine::run(const float *                 mel_data,
                      int                           n_mels,
                      int                           T_mel,
                      int                           L_valid,
                      const std::vector<int32_t> &  prompt,
                      int                           cap,
                      bool                          want_lang_scores,
                      bool                          probe_only,
                      const std::vector<int32_t> *  draft_tokens,
                      const std::function<bool()> & poll_abort,
                      MetalRunResult &              out) {
    Impl & im = *impl_;
    std::lock_guard<std::mutex> lock(im.mu);
    if (n_mels != im.hp.n_mels) return false;
    const int T_enc = subsample_length(T_mel, im.hp);
    const int T_val = subsample_length(L_valid, im.hp);
    if (T_val < 1) return false;

    const int P = static_cast<int>(prompt.size());
    int n_draft = 0;
    if (!probe_only && draft_tokens != nullptr && !draft_tokens->empty()) {
        n_draft = std::min(static_cast<int>(draft_tokens->size()), std::max(0, cap - P - 1));
    }
    const int n_tok = P + n_draft;

    im.ensure_enc_buffers(T_mel, T_enc);
    im.ensure_dec_buffers(cap, n_tok);

    std::memcpy([im.mel_buf contents], mel_data, static_cast<size_t>(n_mels) * T_mel * sizeof(float));
    int32_t * toks_ptr = static_cast<int32_t *>([im.dec_toks contents]);
    std::memcpy(toks_ptr, prompt.data(), static_cast<size_t>(P) * sizeof(int32_t));
    if (n_draft > 0) {
        std::memcpy(toks_ptr + P, draft_tokens->data(), static_cast<size_t>(n_draft) * sizeof(int32_t));
    }

    const bool fuse_first_steps = (!probe_only && !want_lang_scores && n_draft == 0 && P + 1 < cap);
    const int first_steps = fuse_first_steps
        ? std::min(std::clamp(T_val / 3 + 3, 8, 16), std::max(0, cap - P - 1))
        : 0;

    const int64_t t0 = ggml_time_us();
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [im.queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        im.encode_encoder_and_cross_kv(enc, T_mel, L_valid);
        im.encode_decoder_batched(enc, (uint32_t)n_tok, 0, (uint32_t)cap);
        if (first_steps > 0) {
            struct { uint32_t P; int32_t eos_id, cap; } ia = { (uint32_t)P, im.hp.eos_id, cap };
            [enc setComputePipelineState:im.p_init_prefill_st];
            [enc setBuffer:im.dec_argmax offset:0 atIndex:0];
            [enc setBuffer:im.dec_state offset:0 atIndex:1];
            [enc setBytes:&ia length:sizeof(ia) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            for (int s = 0; s < first_steps; ++s) {
                im.encode_decoder_single_step(enc, (uint32_t)cap);
            }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            return false;
        }
    }
    const int64_t t1 = ggml_time_us();
    out.enc_us = t1 - t0;

    const int64_t t2 = ggml_time_us();
    if (first_steps > 0) {
        auto * st = static_cast<DecodeStateHost *>([im.dec_state contents]);
        for (int i = 0; i < st->n_out; ++i) {
            int32_t tok = st->out_tokens[i];
            if (tok == im.hp.eos_id) {
                out.eos = true;
                out.dec_us = ggml_time_us() - t2;
                return true;
            }
            out.generated.push_back(tok);
        }
        if (st->truncated) {
            out.truncated = true;
            out.dec_us = ggml_time_us() - t2;
            return true;
        }
        if (st->done) {
            out.eos = true;
            out.dec_us = ggml_time_us() - t2;
            return true;
        }
        if (!im.finish_decode_loop(st->pos, st->cur_token, cap, poll_abort, out)) {
            return false;
        }
    } else {
        if (!im.finish_decode_after_prefill(P, n_draft, draft_tokens, cap, want_lang_scores, probe_only, poll_abort, out)) {
            return false;
        }
    }
    out.dec_us = ggml_time_us() - t2;
    return true;
}

bool MetalEngine::run_with_lang_picker(const float *                                              mel_data,
                                       int                                                        n_mels,
                                       int                                                        T_mel,
                                       int                                                        L_valid,
                                       const std::vector<int32_t> &                               probe_prompt,
                                       int                                                        cap,
                                       const std::vector<int32_t> *                               draft_tokens,
                                       const std::function<std::vector<int32_t>(const std::vector<float> &)> & pick_prompt,
                                       const std::function<bool()> &                              poll_abort,
                                       MetalRunResult &                                           out) {
    Impl & im = *impl_;
    std::lock_guard<std::mutex> lock(im.mu);
    if (n_mels != im.hp.n_mels) return false;
    const int T_enc = subsample_length(T_mel, im.hp);
    const int T_val = subsample_length(L_valid, im.hp);
    if (T_val < 1) return false;

    const int P_probe = static_cast<int>(probe_prompt.size());
    im.ensure_enc_buffers(T_mel, T_enc);
    im.ensure_dec_buffers(cap, P_probe);

    std::memcpy([im.mel_buf contents], mel_data, static_cast<size_t>(n_mels) * T_mel * sizeof(float));
    std::memcpy([im.dec_toks contents], probe_prompt.data(), static_cast<size_t>(P_probe) * sizeof(int32_t));

    const int64_t t0 = ggml_time_us();
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [im.queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        im.encode_encoder_and_cross_kv(enc, T_mel, L_valid);
        im.encode_decoder_batched(enc, (uint32_t)P_probe, 0, (uint32_t)cap);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return false;
    }
    out.enc_us = ggml_time_us() - t0;

    MetalRunResult probe_res;
    if (!im.finish_decode_after_prefill(P_probe, 0, nullptr, cap, true, true, poll_abort, probe_res)) {
        return false;
    }
    const std::vector<int32_t> chosen_prompt = pick_prompt(probe_res.lang_scores);
    const int P = static_cast<int>(chosen_prompt.size());
    int n_draft = 0;
    if (draft_tokens != nullptr && !draft_tokens->empty()) {
        n_draft = std::min(static_cast<int>(draft_tokens->size()), std::max(0, cap - P - 1));
    }
    const int n_tok = P + n_draft;
    im.ensure_dec_buffers(cap, n_tok);

    int32_t * toks_ptr = static_cast<int32_t *>([im.dec_toks contents]);
    std::memcpy(toks_ptr, chosen_prompt.data(), static_cast<size_t>(P) * sizeof(int32_t));
    if (n_draft > 0) {
        std::memcpy(toks_ptr + P, draft_tokens->data(), static_cast<size_t>(n_draft) * sizeof(int32_t));
    }

    const int64_t td0 = ggml_time_us();
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [im.queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        im.encode_decoder_batched(enc, (uint32_t)n_tok, 0, (uint32_t)cap);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return false;
    }
    if (!im.finish_decode_after_prefill(P, n_draft, draft_tokens, cap, false, false, poll_abort, out)) {
        return false;
    }
    out.dec_us = ggml_time_us() - td0;
    return true;
}

bool MetalEngine::decode_cached(const std::vector<int32_t> &  prompt,
                                int                           cap,
                                bool                          want_lang_scores,
                                const std::vector<int32_t> *  draft_tokens,
                                const std::function<bool()> & poll_abort,
                                MetalRunResult &              out) {
    Impl & im = *impl_;
    std::lock_guard<std::mutex> lock(im.mu);
    if (im.cached_T_valid < 1) return false;
    const int P = static_cast<int>(prompt.size());
    int n_draft = 0;
    if (draft_tokens != nullptr && !draft_tokens->empty()) {
        n_draft = std::min(static_cast<int>(draft_tokens->size()), std::max(0, cap - P - 1));
    }
    const int n_tok = P + n_draft;
    im.ensure_dec_buffers(cap, n_tok);

    int32_t * toks_ptr = static_cast<int32_t *>([im.dec_toks contents]);
    std::memcpy(toks_ptr, prompt.data(), static_cast<size_t>(P) * sizeof(int32_t));
    if (n_draft > 0) {
        std::memcpy(toks_ptr + P, draft_tokens->data(), static_cast<size_t>(n_draft) * sizeof(int32_t));
    }

    const int64_t t0 = ggml_time_us();
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [im.queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        im.encode_decoder_batched(enc, (uint32_t)n_tok, 0, (uint32_t)cap);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            return false;
        }
    }
    if (!im.finish_decode_after_prefill(P, n_draft, draft_tokens, cap, want_lang_scores, false, poll_abort, out)) {
        return false;
    }
    out.dec_us = ggml_time_us() - t0;
    return true;
}

bool MetalEngine::run_batch_pieces(const std::vector<MetalPieceInput> & pieces,
                                   int                                  n_mels,
                                   const std::vector<int32_t> &         prompt,
                                   int                                  cap,
                                   const MetalMelProvider &             mel_provider,
                                   const std::function<bool()> &        poll_abort,
                                   std::vector<MetalRunResult> &        outs) {
    Impl & im = *impl_;
    std::lock_guard<std::mutex> lock(im.mu);
    const int B = static_cast<int>(pieces.size());
    if (B <= 0 || B > 32 || n_mels != im.hp.n_mels) return false;
    outs.assign(B, MetalRunResult{});

    const int P = static_cast<int>(prompt.size());
    int max_T_mel = 0, max_T_enc = 0;
    std::vector<int> T_vals(B, 0);
    std::vector<uint32_t> ckv_off_half(B, 0);
    size_t total_ckv_half = 0;
    for (int b = 0; b < B; ++b) {
        if (pieces[b].mel_data == nullptr && !mel_provider) return false;
        const int T_mel_est = pieces[b].T_mel > 0 ? pieces[b].T_mel : (pieces[b].L_valid + 8);
        const int T_enc = subsample_length(T_mel_est, im.hp);
        const int T_val = subsample_length(pieces[b].L_valid, im.hp);
        if (T_val < 1) return false;
        max_T_mel = std::max(max_T_mel, T_mel_est);
        max_T_enc = std::max(max_T_enc, T_enc);
        T_vals[b] = T_val;
        ckv_off_half[b] = static_cast<uint32_t>(total_ckv_half);
        // Align each stream's cross-KV slice to 128 halfs (256 bytes) for Metal offset alignment!
        const size_t piece_half = static_cast<size_t>(im.hp.dec_n_layers) * im.hp.dec_n_heads * T_val * im.hp.dec_head_dim;
        total_ckv_half += (piece_half + 127u) & ~size_t(127u);
    }

    int n_ane = 0;
    AneEncoder * ane = nullptr;
    if (B >= 3 && im.hp.enc_d_model % 128 == 0 && im.hp.dec_d_model % 128 == 0) {
        int req_ane = (B * 3 + 1) / 4;
        if (const char * ea = std::getenv("TRANSCRIBE_COHERE_ANE_CHUNKS")) {
            req_ane = std::clamp(std::atoi(ea), 0, B);
        }
        if (req_ane > 0 && max_T_enc <= AneEncoder::kMaxT) {
            const int frames = max_T_enc <= AneEncoder::kFileT ? AneEncoder::kFileT : AneEncoder::kMaxT;
            ane = im.ensure_ane(B, frames, poll_abort);
            if (ane != nullptr) {
                n_ane = req_ane;
            }
        }
    }

    int enc_group = (n_ane > 0 && B > n_ane) ? std::clamp(B - n_ane, 1, 6) : 4;
    if (const char * eg = std::getenv("TRANSCRIBE_COHERE_ENC_GROUP")) {
        enc_group = std::clamp(std::atoi(eg), 1, 16);
    }
    if (im.hp.enc_d_model % 128 != 0 || im.hp.dec_d_model % 128 != 0) {
        enc_group = 1;
    }
    enc_group = std::min(enc_group, B);

    const size_t mel_slot_stride = align256(static_cast<size_t>(n_mels) * max_T_mel * sizeof(float));
    im.ensure_enc_buffers(max_T_mel, max_T_enc * enc_group);
    im.ensure_dec_buffers(cap, std::max(B * P, B));

    const size_t skv_stream_bytes = static_cast<size_t>(im.hp.dec_n_layers) * im.hp.dec_n_kv_heads * cap * im.hp.dec_head_dim * sizeof(uint16_t);
    const size_t ckv_total_bytes  = total_ckv_half * sizeof(uint16_t);
    const size_t am_stride_bytes  = align256(static_cast<size_t>(P) * sizeof(int32_t));
    const size_t bmel_bytes       = static_cast<size_t>(std::max(enc_group, 4)) * mel_slot_stride;

    @autoreleasepool {
        const bool do_prof = (std::getenv("TRANSCRIBE_COHERE_METAL_PROFILE") != nullptr);
        const int64_t t_alloc0 = do_prof ? ggml_time_us() : 0;
        if (!im.ensure_batch_buffers(ckv_total_bytes, static_cast<size_t>(B) * skv_stream_bytes,
                                     static_cast<size_t>(B) * am_stride_bytes, bmel_bytes)) {
            return false;
        }
        double prof_alloc_ms = do_prof ? (ggml_time_us() - t_alloc0) / 1000.0 : 0.0;
        id<MTLBuffer> b_ck = im.batch_ck;
        id<MTLBuffer> b_cv = im.batch_cv;
        id<MTLBuffer> b_sk = im.batch_sk;
        id<MTLBuffer> b_sv = im.batch_sv;
        id<MTLBuffer> b_am = im.batch_am;

        int32_t * toks_ptr = static_cast<int32_t *>([im.dec_toks contents]);
        for (int b = 0; b < B; ++b) {
            std::memcpy(toks_ptr + static_cast<size_t>(b) * P, prompt.data(), static_cast<size_t>(P) * sizeof(int32_t));
        }

        // 1. Hybrid ANE + Metal GPU parallel encoder split (for B >= 3 long-form)
        //    OR pure Metal GPU batched encoder (G=4) when ANE is disabled/unavailable.
        double prof_mel_cpu_ms = 0.0;
        double prof_dec_gpu_ms = 0.0;
        int    prof_dec_cbs = 0, prof_dec_steps = 0;

        const int64_t t_enc0 = ggml_time_us();

        // Phase A (if ANE active): chunk 0 runs alone (~6 ms) to wake ANE immediately,
        // then chunks 1..n_ane-1 pre-encode in batched 4-chunk Metal CBs (double-buffered).
        AneEncoder::StreamHandle ane_stream;
        std::vector<size_t> ane_out_offs;
        double prof_pre_ms = 0.0, prof_ane_wait_ms = 0.0, prof_post_ms = 0.0;

        if (n_ane > 0) {
            const size_t in_stride = align256(static_cast<size_t>(AneEncoder::kMaxT) * im.hp.enc_d_model * sizeof(uint16_t));
            size_t total_ane_out_bytes = 0;
            ane_out_offs.resize(n_ane);
            for (int b = 0; b < n_ane; ++b) {
                ane_out_offs[b] = total_ane_out_bytes;
                total_ane_out_bytes += static_cast<size_t>(T_vals[b]) * im.hp.dec_d_model * sizeof(uint16_t);
            }
            if (!im.ensure_ane_io_buffers(static_cast<size_t>(n_ane) * in_stride, total_ane_out_bytes)) {
                n_ane = 0;
            } else {
                const int64_t tp0 = do_prof ? ggml_time_us() : 0;
                uint8_t * in_base  = static_cast<uint8_t *>([im.ane_in_buf contents]);
                uint8_t * out_base = static_cast<uint8_t *>([im.ane_out_buf contents]);
                ane_stream = ane->begin_stream();

                id<MTLCommandBuffer> pre_slot_cb[2] = { nil, nil };
                int                  pre_slot_n[2]  = { 0, 0 };
                int                  pre_slot_b[2][4];
                int                  pre_slot_Te[2][4];
                id<MTLCommandBuffer> pre_last_cb    = nil;
                std::vector<float>   tmp_mel_ane;

                auto flush_pre_slot = [&](int slot) -> bool {
                    if (pre_slot_cb[slot] == nil) return true;
                    [pre_slot_cb[slot] waitUntilCompleted];
                    const bool ok_cb = ([pre_slot_cb[slot] status] == MTLCommandBufferStatusCompleted);
                    pre_slot_cb[slot] = nil;
                    const int cnt = pre_slot_n[slot];
                    pre_slot_n[slot] = 0;
                    if (!ok_cb) return false;
                    for (int i = 0; i < cnt; ++i) {
                        const int sb = pre_slot_b[slot][i];
                        const uint16_t * src_p = reinterpret_cast<const uint16_t *>(in_base + static_cast<size_t>(sb) * in_stride);
                        uint16_t *       dst_p = reinterpret_cast<uint16_t *>(out_base + ane_out_offs[sb]);
                        if (!ane->submit_chunk(*ane_stream, sb, src_p, pre_slot_Te[slot][i], T_vals[sb], dst_p)) {
                            return false;
                        }
                    }
                    return true;
                };

                // Keep result indices stable while starting longer pieces first.
                int order[32];
                for (int b = 0; b < n_ane; ++b) order[b] = b;
                std::stable_sort(order + 1, order + n_ane, [&](int a, int b) {
                    return T_vals[a] > T_vals[b];
                });
                int pre_grp_idx = 0;
                for (int b0 = 0; b0 < n_ane; ) {
                    const int PG = (b0 == 0) ? 1 : std::min(4, n_ane - b0);
                    const int slot = pre_grp_idx & 1;
                    if (!flush_pre_slot(slot)) {
                        flush_pre_slot(slot ^ 1);
                        ane->finish_stream(*ane_stream);
                        im.ane_enc.reset();
                        return false;
                    }
                    size_t pg_mel_offs[4];
                    int    pg_T_mels[4];
                    int    pg_Tes[4];
                    size_t cur_off = 0;
                    uint8_t * dst_mel_base = static_cast<uint8_t *>([im.batch_mel[slot] contents]);
                    for (int g = 0; g < PG; ++g) {
                        const int b = order[b0 + g];
                        if (poll_abort && poll_abort()) {
                            if (pre_last_cb != nil) [pre_last_cb waitUntilCompleted];
                            ane->finish_stream(*ane_stream);
                            outs[b].aborted = true;
                            return true;
                        }
                        const float * mptr = pieces[b].mel_data;
                        int T_mel = pieces[b].T_mel;
                        if (mptr == nullptr) {
                            const int64_t tm0 = do_prof ? ggml_time_us() : 0;
                            if (!mel_provider(b, tmp_mel_ane, T_mel)) {
                                if (pre_last_cb != nil) [pre_last_cb waitUntilCompleted];
                                ane->finish_stream(*ane_stream);
                                return false;
                            }
                            if (do_prof) prof_mel_cpu_ms += (ggml_time_us() - tm0) / 1000.0;
                            mptr = tmp_mel_ane.data();
                        }
                        const int Te = subsample_length(T_mel, im.hp);
                        if (Te > im.ane_frames) {
                            if (pre_last_cb != nil) [pre_last_cb waitUntilCompleted];
                            ane->finish_stream(*ane_stream);
                            return false;
                        }
                        const size_t bytes = static_cast<size_t>(n_mels) * T_mel * sizeof(float);
                        if (T_mel > im.cap_T_mel || cur_off + bytes > im.cap_bmel) {
                            const bool ok_other = flush_pre_slot(slot ^ 1);
                            if (!ok_other) {
                                ane->finish_stream(*ane_stream);
                                im.ane_enc.reset();
                                return false;
                            }
                            std::vector<uint8_t> saved;
                            if (cur_off > 0) saved.assign(dst_mel_base, dst_mel_base + cur_off);
                            im.ensure_enc_buffers(std::max(T_mel, im.cap_T_mel), im.cap_T_enc);
                            if (!im.ensure_batch_buffers(im.cap_bck, im.cap_bsk, im.cap_bam,
                                                         std::max(im.cap_bmel, cur_off + align256(bytes) * (PG - g)))) {
                                ane->finish_stream(*ane_stream);
                                return false;
                            }
                            dst_mel_base = static_cast<uint8_t *>([im.batch_mel[slot] contents]);
                            if (!saved.empty()) std::memcpy(dst_mel_base, saved.data(), saved.size());
                        }
                        std::memcpy(dst_mel_base + cur_off, mptr, bytes);
                        pg_mel_offs[g] = cur_off;
                        pg_T_mels[g]   = T_mel;
                        pg_Tes[g]      = Te;
                        cur_off       += align256(bytes);
                    }
                    id<MTLCommandBuffer> cb = [im.queue commandBufferWithUnretainedReferences];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (int g = 0; g < PG; ++g) {
                        const int b = order[b0 + g];
                        const size_t dst_off = static_cast<size_t>(b) * in_stride;
                        im.encode_pre_encode_to_f16(enc, pg_T_mels[g], pieces[b].L_valid,
                                                    im.batch_mel[slot], pg_mel_offs[g],
                                                    im.ane_in_buf, dst_off);
                        pre_slot_b[slot][g]  = b;
                        pre_slot_Te[slot][g] = pg_Tes[g];
                    }
                    [enc endEncoding];
                    [cb commit];
                    pre_slot_cb[slot] = cb;
                    pre_slot_n[slot]  = PG;
                    pre_last_cb       = cb;
                    if (b0 == 0 && !flush_pre_slot(slot)) {
                        ane->finish_stream(*ane_stream);
                        return false;
                    }
                    b0 += PG;
                    ++pre_grp_idx;
                }
                const bool ok0 = flush_pre_slot(pre_grp_idx & 1);
                const bool ok1 = flush_pre_slot((pre_grp_idx & 1) ^ 1);
                const bool okf = (ok0 && ok1) && ane->flush_stream(*ane_stream);
                if (!okf) {
                    ane->finish_stream(*ane_stream);
                    im.ane_enc.reset();
                    return false;
                }
                if (do_prof) prof_pre_ms = (ggml_time_us() - tp0) / 1000.0;
            }
        }

        // Phase B: Metal GPU encodes remaining chunks [n_ane..B) IN PARALLEL with ANE!
        id<MTLCommandBuffer> slot_cb[2] = { nil, nil };
        id<MTLCommandBuffer> last_cb    = nil;
        std::vector<id<MTLCommandBuffer>> prof_cbs;
        std::vector<float> tmp_mel;

        int grp_idx = 0;
        for (int b0 = n_ane; b0 < B; b0 += enc_group, ++grp_idx) {
            const int G = std::min(enc_group, B - b0);
            const int slot = grp_idx & 1;
            if (slot_cb[slot] != nil) {
                [slot_cb[slot] waitUntilCompleted];
                if ([slot_cb[slot] status] != MTLCommandBufferStatusCompleted) {
                    if (last_cb != nil && last_cb != slot_cb[slot]) [last_cb waitUntilCompleted];
                    if (ane_stream) ane->finish_stream(*ane_stream);
                    return false;
                }
                slot_cb[slot] = nil;
            }

            size_t g_mel_offs[16], g_ckv_offs[16];
            int    g_T_mels[16], g_L_valids[16];
            size_t cur_mel_off = 0;
            int    g_T_enc_sum = 0;
            uint8_t * dst_mel_base = static_cast<uint8_t *>([im.batch_mel[slot] contents]);

            for (int g = 0; g < G; ++g) {
                const int b = b0 + g;
                if (poll_abort && poll_abort()) {
                    if (last_cb != nil) [last_cb waitUntilCompleted];
                    if (ane_stream) ane->finish_stream(*ane_stream);
                    outs[b].aborted = true;
                    return true;
                }
                const float * mptr = pieces[b].mel_data;
                int T_mel = pieces[b].T_mel;
                if (mptr == nullptr) {
                    const int64_t tm0 = do_prof ? ggml_time_us() : 0;
                    if (!mel_provider(b, tmp_mel, T_mel)) {
                        if (last_cb != nil) [last_cb waitUntilCompleted];
                        if (ane_stream) ane->finish_stream(*ane_stream);
                        return false;
                    }
                    if (do_prof) prof_mel_cpu_ms += (ggml_time_us() - tm0) / 1000.0;
                    mptr = tmp_mel.data();
                }
                const size_t bytes = static_cast<size_t>(n_mels) * T_mel * sizeof(float);
                if (T_mel > im.cap_T_mel || cur_mel_off + bytes > im.cap_bmel) {
                    if (last_cb != nil) {
                        [last_cb waitUntilCompleted];
                        if ([last_cb status] != MTLCommandBufferStatusCompleted) {
                            if (ane_stream) ane->finish_stream(*ane_stream);
                            return false;
                        }
                    }
                    slot_cb[0] = nil;
                    slot_cb[1] = nil;
                    std::vector<uint8_t> saved_mel;
                    if (cur_mel_off > 0) {
                        saved_mel.assign(dst_mel_base, dst_mel_base + cur_mel_off);
                    }
                    im.ensure_enc_buffers(std::max(T_mel, im.cap_T_mel), std::max(im.cap_T_enc, subsample_length(T_mel, im.hp) * enc_group));
                    if (!im.ensure_batch_buffers(im.cap_bck, im.cap_bsk, im.cap_bam,
                                                 std::max(im.cap_bmel, cur_mel_off + bytes + align256(bytes) * (G - g)))) {
                        if (ane_stream) ane->finish_stream(*ane_stream);
                        return false;
                    }
                    dst_mel_base = static_cast<uint8_t *>([im.batch_mel[slot] contents]);
                    if (!saved_mel.empty()) {
                        std::memcpy(dst_mel_base, saved_mel.data(), saved_mel.size());
                    }
                }
                std::memcpy(dst_mel_base + cur_mel_off, mptr, bytes);
                g_mel_offs[g] = cur_mel_off;
                g_T_mels[g]   = T_mel;
                g_L_valids[g] = pieces[b].L_valid;
                g_ckv_offs[g] = static_cast<size_t>(ckv_off_half[b]) * sizeof(uint16_t);
                cur_mel_off  += align256(bytes);
                g_T_enc_sum  += subsample_length(T_mel, im.hp);
            }
            if (g_T_enc_sum > im.cap_T_enc) {
                if (last_cb != nil) {
                    [last_cb waitUntilCompleted];
                    if ([last_cb status] != MTLCommandBufferStatusCompleted) {
                        if (ane_stream) ane->finish_stream(*ane_stream);
                        return false;
                    }
                }
                slot_cb[0] = nil;
                slot_cb[1] = nil;
                im.ensure_enc_buffers(im.cap_T_mel, g_T_enc_sum);
            }

            id<MTLCommandBuffer> cb = [im.queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (G == 1) {
                im.encode_encoder_and_cross_kv(enc, g_T_mels[0], g_L_valids[0], b_ck, b_cv, g_ckv_offs[0], im.batch_mel[slot]);
            } else {
                im.encode_encoder_batch_group(enc, G, im.batch_mel[slot], g_mel_offs, g_T_mels, g_L_valids,
                                              b_ck, b_cv, g_ckv_offs);
            }
            int gpu_ids[16];
            for (int g = 0; g < G; ++g) gpu_ids[g] = b0 + g;
            im.encode_decoder_batch_prefill(enc, gpu_ids, G, (uint32_t)P, (uint32_t)cap,
                                            b_sk, b_sv, skv_stream_bytes,
                                            b_ck, b_cv, ckv_off_half.data(), T_vals.data(),
                                            b_am, am_stride_bytes);
            [enc endEncoding];
            [cb commit];
            if (do_prof) prof_cbs.push_back(cb);
            slot_cb[slot] = cb;
            last_cb = cb;
        }
        if (last_cb != nil) {
            [last_cb waitUntilCompleted];
            if ([last_cb status] != MTLCommandBufferStatusCompleted) {
                if (ane_stream) ane->finish_stream(*ane_stream);
                return false;
            }
        }
        outs[0].enc_us = ggml_time_us() - t_enc0;

        // 2. Continuous-Batching Decode + ANE Overlap!
        //    As soon as Metal GPU finishes its GPU chunks [n_ane..B), immediately
        //    ingest all already-completed ANE chunks and start batched decoding
        //    WHILE the last few ANE chunks finish on the Neural Engine!
        std::vector<int32_t> cur_tok(B, 0);
        std::vector<int32_t> cur_pos(B, P);
        std::vector<int> active;
        active.reserve(B);
        const uint8_t * am_bytes = static_cast<const uint8_t *>([b_am contents]);

        auto activate_chunk = [&](int b) {
            const int32_t * am = reinterpret_cast<const int32_t *>(am_bytes + static_cast<size_t>(b) * am_stride_bytes);
            int32_t tok0 = am[0];
            if (tok0 == im.hp.eos_id) {
                outs[b].eos = true;
            } else {
                outs[b].generated.push_back(tok0);
                cur_tok[b] = tok0;
                cur_pos[b] = P;
                if (P + 1 >= cap) {
                    outs[b].truncated = true;
                } else {
                    active.push_back(b);
                }
            }
        };

        // Activate GPU chunks [n_ane..B) immediately!
        for (int b = n_ane; b < B; ++b) {
            activate_chunk(b);
        }

        // Helper: run cross_kv (batched over contiguous ready runs) + prefill for newly completed ANE chunks
        auto ingest_ane_chunks = [&](const std::vector<int> & ready_ids) -> bool {
            if (ready_ids.empty()) return true;
            const int64_t tpo0 = do_prof ? ggml_time_us() : 0;
            const uint32_t D = im.hp.dec_d_model;
            const size_t enc_tmp_cap_rows = static_cast<size_t>([im.enc_tmp length]) / (2 * static_cast<size_t>(D) * sizeof(uint16_t));
            id<MTLCommandBuffer> cb = [im.queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            size_t j0 = 0;
            while (j0 < ready_ids.size()) {
                size_t j1 = j0 + 1;
                size_t M_sum = static_cast<size_t>(T_vals[ready_ids[j0]]);
                while (j1 < ready_ids.size() &&
                       ready_ids[j1] == ready_ids[j1 - 1] + 1 &&
                       M_sum + static_cast<size_t>(T_vals[ready_ids[j1]]) <= enc_tmp_cap_rows) {
                    M_sum += static_cast<size_t>(T_vals[ready_ids[j1]]);
                    ++j1;
                }
                const size_t tmp_v_off = M_sum * D * sizeof(uint16_t);
                const size_t base_ane_off = ane_out_offs[ready_ids[j0]];
                for (int l = 0; l < im.hp.dec_n_layers; ++l) {
                    const DecBlockRefs & db = im.dec_blocks[l];
                    im.encode_gemm(enc, db.cross_k_w, im.ane_out_buf, base_ane_off, BufRef{}, im.enc_tmp, 0,         (uint32_t)M_sum, D, D, false, false, 1.0f);
                    im.encode_gemm(enc, db.cross_v_w, im.ane_out_buf, base_ane_off, BufRef{}, im.enc_tmp, tmp_v_off, (uint32_t)M_sum, D, D, false, false, 1.0f);
                    size_t row_off = 0;
                    for (size_t j = j0; j < j1; ++j) {
                        const int b = ready_ids[j];
                        const uint32_t Tv = (uint32_t)T_vals[b];
                        const size_t ckv_off_bytes  = static_cast<size_t>(ckv_off_half[b]) * sizeof(uint16_t);
                        const size_t layer_kv_bytes = static_cast<size_t>(im.hp.dec_n_heads) * Tv * im.hp.dec_head_dim * sizeof(uint16_t);
                        const size_t row_bytes      = row_off * D * sizeof(uint16_t);
                        struct { uint32_t Tv, nh, hd; float eps; } a = { Tv, (uint32_t)im.hp.dec_n_heads, (uint32_t)im.hp.dec_head_dim, im.hp.dec_rms_eps };
                        [enc setComputePipelineState:im.p_cross_kv];
                        [enc setBuffer:im.enc_tmp offset:row_bytes atIndex:0];
                        [enc setBuffer:im.enc_tmp offset:tmp_v_off + row_bytes atIndex:1];
                        [enc setBuffer:db.cross_k_norm.buf offset:db.cross_k_norm.off atIndex:2];
                        [enc setBuffer:b_ck offset:ckv_off_bytes + l * layer_kv_bytes atIndex:3];
                        [enc setBuffer:b_cv offset:ckv_off_bytes + l * layer_kv_bytes atIndex:4];
                        [enc setBytes:&a length:sizeof(a) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(im.hp.dec_n_heads, Tv, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        row_off += Tv;
                    }
                }
                im.encode_decoder_batch_prefill(enc, ready_ids.data() + j0, static_cast<int>(j1 - j0),
                                                (uint32_t)P, (uint32_t)cap,
                                                b_sk, b_sv, skv_stream_bytes,
                                                b_ck, b_cv, ckv_off_half.data(), T_vals.data(),
                                                b_am, am_stride_bytes);
                j0 = j1;
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) return false;
            if (do_prof) prof_post_ms += (ggml_time_us() - tpo0) / 1000.0;
            for (int b : ready_ids) activate_chunk(b);
            return true;
        };

        const int64_t td0 = ggml_time_us();
        int pending_ane = n_ane;
        bool aborted_batch = false;
        std::vector<int> ready_ids;
        constexpr int K_BSTEPS = 16;

        // Optional sync barrier before decode: eliminates continuous-batching
        // step bloat (304 -> 128 steps) and GPU/ANE DRAM contention while ANE runs.
        const bool sync_ane = (std::getenv("TRANSCRIBE_COHERE_SYNC_ANE") != nullptr &&
                               std::atoi(std::getenv("TRANSCRIBE_COHERE_SYNC_ANE")) != 0);
        if (sync_ane && pending_ane > 0 && ane_stream) {
            const int64_t tw0 = do_prof ? ggml_time_us() : 0;
            const bool ane_ok = ane->finish_stream(*ane_stream);
            if (do_prof) prof_ane_wait_ms += (ggml_time_us() - tw0) / 1000.0;
            if (!ane_ok) {
                im.ane_enc.reset();
                return false;
            }
            ane->poll_ready(*ane_stream, ready_ids);
            pending_ane -= static_cast<int>(ready_ids.size());
            if (!ready_ids.empty() && !ingest_ane_chunks(ready_ids)) return false;
            if (pending_ane > 0) {
                im.ane_enc.reset();
                return false;
            }
        }

        while (!active.empty() || pending_ane > 0) {
            if (poll_abort && poll_abort()) {
                if (ane_stream) ane->finish_stream(*ane_stream);
                if (!active.empty()) {
                    for (int b : active) outs[b].aborted = true;
                } else if (B > 0) {
                    outs[0].aborted = true;
                }
                aborted_batch = true;
                break;
            }
            if (pending_ane > 0 && ane_stream) {
                ane->poll_ready(*ane_stream, ready_ids);
                if (!ready_ids.empty()) {
                    pending_ane -= static_cast<int>(ready_ids.size());
                    if (!ingest_ane_chunks(ready_ids)) {
                        ane->finish_stream(*ane_stream);
                        return false;
                    }
                } else if (active.empty()) {
                    // Nothing active on GPU yet (e.g. n_ane == B); wait for ANE stream.
                    const int64_t tw0 = do_prof ? ggml_time_us() : 0;
                    const bool ane_ok = ane->finish_stream(*ane_stream);
                    if (do_prof) prof_ane_wait_ms += (ggml_time_us() - tw0) / 1000.0;
                    if (!ane_ok) {
                        im.ane_enc.reset();
                        return false;
                    }
                    ane->poll_ready(*ane_stream, ready_ids);
                    pending_ane -= static_cast<int>(ready_ids.size());
                    if (!ingest_ane_chunks(ready_ids)) return false;
                    if (pending_ane > 0) {
                        im.ane_enc.reset();
                        return false;
                    }
                    continue;
                }
            }
            if (active.empty()) break;
            // Fast path when only 1 stream is active: switch to fused RMS+SwiGLU single-step!
            if (active.size() == 1) {
                const int b = active[0];
                const size_t ckv_off_bytes = static_cast<size_t>(ckv_off_half[b]) * sizeof(uint16_t);
                const size_t skv_off_bytes = static_cast<size_t>(b) * skv_stream_bytes;
                auto * st = static_cast<DecodeStateHost *>([im.dec_state contents]);
                st->cur_token = cur_tok[b];
                st->pos       = cur_pos[b];
                st->done      = 0;
                st->eos_id    = im.hp.eos_id;
                st->cap       = cap;
                st->n_out     = 0;
                st->truncated = 0;
                int steps = std::min(K_BSTEPS, std::max(1, cap - cur_pos[b] - 1));

                id<MTLCommandBuffer> cb = [im.queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int s = 0; s < steps; ++s) {
                    im.encode_decoder_single_step(enc, (uint32_t)cap,
                                                  b_sk, b_sv, skv_off_bytes,
                                                  b_ck, b_cv, ckv_off_bytes, (uint32_t)T_vals[b]);
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if ([cb status] != MTLCommandBufferStatusCompleted) {
                    if (ane_stream) ane->finish_stream(*ane_stream);
                    return false;
                }
                if (do_prof) { prof_dec_gpu_ms += ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0; prof_dec_cbs++; prof_dec_steps += steps; }

                st = static_cast<DecodeStateHost *>([im.dec_state contents]);
                bool finished = false;
                for (int i = 0; i < st->n_out; ++i) {
                    int32_t tok = st->out_tokens[i];
                    if (tok == im.hp.eos_id) {
                        outs[b].eos = true;
                        finished = true;
                        break;
                    }
                    outs[b].generated.push_back(tok);
                }
                cur_pos[b] = st->pos;
                cur_tok[b] = st->cur_token;
                if (finished || st->done) {
                    if (!finished) outs[b].eos = !st->truncated;
                    if (st->truncated) outs[b].truncated = true;
                    active.clear();
                }
                continue;
            }

            auto * st = static_cast<BatchDecodeStateHost *>([im.bdec_state contents]);
            const int n_act = static_cast<int>(active.size());
            st->n_active = n_act;
            st->eos_id   = im.hp.eos_id;
            st->cap      = cap;
            // When only the short tail of a batch remains, poll more
            // frequently so completed streams stop costing GPU steps.
            int max_steps = pending_ane == 0 && n_act <= B / 2 ? 5 : K_BSTEPS;
            for (int m = 0; m < n_act; ++m) {
                int b = active[m];
                st->active_ids[m]   = b;
                st->cur_token[b]    = cur_tok[b];
                st->pos[b]          = cur_pos[b];
                st->done[b]         = 0;
                st->truncated[b]    = 0;
                st->n_out[b]        = 0;
                st->tv[b]           = T_vals[b];
                st->ckv_off_half[b] = ckv_off_half[b];
                max_steps = std::min(max_steps, std::max(1, cap - cur_pos[b] - 1));
            }

            id<MTLCommandBuffer> cb = [im.queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int s = 0; s < max_steps; ++s) {
                im.encode_decoder_batch_step(enc, (uint32_t)n_act, (uint32_t)cap, b_sk, b_sv, b_ck, b_cv);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                if (ane_stream) ane->finish_stream(*ane_stream);
                return false;
            }
            if (do_prof) { prof_dec_gpu_ms += ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0; prof_dec_cbs++; prof_dec_steps += max_steps; }

            st = static_cast<BatchDecodeStateHost *>([im.bdec_state contents]);
            std::vector<int> still;
            still.reserve(active.size());
            for (int b : active) {
                bool finished = false;
                for (int i = 0; i < st->n_out[b]; ++i) {
                    int32_t tok = st->out_tokens[b][i];
                    if (tok == im.hp.eos_id) {
                        outs[b].eos = true;
                        finished = true;
                        break;
                    }
                    outs[b].generated.push_back(tok);
                }
                cur_pos[b] = st->pos[b];
                cur_tok[b] = st->cur_token[b];
                if (!finished) {
                    if (st->truncated[b]) {
                        outs[b].truncated = true;
                    } else if (st->done[b]) {
                        outs[b].eos = true;
                    } else {
                        still.push_back(b);
                    }
                }
            }
            active.swap(still);
        }
        if (ane_stream && !aborted_batch) {
            if (!ane->finish_stream(*ane_stream)) {
                im.ane_enc.reset();
                return false;
            }
        }
        const int64_t dec_total = ggml_time_us() - td0;
        if (do_prof) {
            double gpu_active_ms = 0.0, gpu_gaps_ms = 0.0;
            for (size_t i = 0; i < prof_cbs.size(); ++i) {
                double s = [prof_cbs[i] GPUStartTime];
                double e = [prof_cbs[i] GPUEndTime];
                gpu_active_ms += (e - s) * 1000.0;
                if (i > 0) {
                    double prev_e = [prof_cbs[i - 1] GPUEndTime];
                    if (s > prev_e) gpu_gaps_ms += (s - prev_e) * 1000.0;
                }
            }
            fprintf(stderr, "[METAL_PROF] ENCODE(G=%d,B=%d,ane=%d,gpu=%d) wall=%.2fms | pre=%.2fms gpu_active=%.2fms gpu_gaps=%.2fms post=%.2fms ane_wait=%.2fms mel_cpu=%.2fms alloc=%.2fms\n",
                    enc_group, B, n_ane, B - n_ane,
                    outs[0].enc_us / 1000.0, prof_pre_ms, gpu_active_ms, gpu_gaps_ms,
                    prof_post_ms, prof_ane_wait_ms, prof_mel_cpu_ms, prof_alloc_ms);
            fprintf(stderr, "[METAL_PROF] DECODE+OVERLAP wall=%.2fms dec_gpu=%.2fms post=%.2fms ane_wait=%.2fms cbs=%d steps=%d (%.2f ms/step) | TOTAL=%.2fms\n",
                    dec_total / 1000.0, prof_dec_gpu_ms, prof_post_ms, prof_ane_wait_ms,
                    prof_dec_cbs, prof_dec_steps,
                    prof_dec_steps > 0 ? prof_dec_gpu_ms / prof_dec_steps : 0.0,
                    (outs[0].enc_us + dec_total) / 1000.0);
        }
        if (B > 0) outs[0].dec_us = dec_total;
    }
    return true;
}

}  // namespace transcribe::cohere_v2
