// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// The conv ukernel of the native conv pipeline (npu4, bf16 x bf16 -> f32
// through bfp16): acc += conv(in, filt) for one core tile and one input
// channel chunk, with unit strides and dilations. The operands are the core's
// local buffers in the layout the ukernel lowering gives them
// (AMDAIELowerToUKernels, `packForConvUKernel`): the L2 -> L1 DMA packs the
// input channels and the filter into groups of 8 channels as it moves the
// tile, so every mmul operand tile below is one contiguous load.
// - in   [ICT/8][IH][IW][8]        IH = OHT + KH - 1, IW >= OWT + KW - 1
// - filt [KH][KW][ICT/8][OCT][8]   (per tap and channel group, OCT rows of 8)
// - acc  [OHT][OWT][OCT] f32       (the pipeline's layout)
// (the input and the accumulator with a leading unit dim in the IR).
//
// Every filter tap is a small matmul, C[ow][oc] += A[ow][ic] * B[ic][oc], done
// with aie::mmul<8, 8, 8> over 8 output columns x 8 output channels x 8 input
// channels. A 2x2 block of them (16 output columns x 16 output channels) stays
// in accumulator registers across all taps and channel groups, as in the
// matmul ukernel's 2x2 loop (matmul.cc), so each accumulator tile is loaded
// and stored once per call.
// - A, 8 consecutive pixels x 8 channels of one channel group, is 64
//   contiguous elements at any column (the kw shift moves its start by
//   16-byte steps).
// - B is read as the contiguous 8 x 8 (oc, ic) block of its tap and channel
//   group and transposed in registers (the matmul ukernel's transposed B): the
//   filter is output-channel-major in shared memory (the memtile split cuts it
//   by output channel) and a DMA cannot transpose 2-byte elements.
// - C rows are OCT-strided 8-float rows.
// The entry points take the (pointer, offset) operands of a ukernel call.

#include <stdint.h>
#include <type_traits>

#define AIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16 1

#include "aie_kernels/aie_arch.h"
#include "aie_kernels/aie_kernel_utils.h"

#include <aie_api/aie.hpp>

namespace {

constexpr unsigned kR = 8;  // output columns per mmul
constexpr unsigned kS = 8;  // input channels per mmul
constexpr unsigned kT = 8;  // output channels per mmul
using MMUL = aie::mmul<kR, kS, kT, bfloat16, bfloat16, accauto>;

// The tap and channel-group loops of a block are not software-pipelined.
// Their trip counts are small (KH x KW taps of ICT / 8 groups), and the
// pipelined schedule overlaps the bfp16 conversions of several iterations
// with the 2x2 accumulators, more than the registers hold: it spilled them
// inside the loop and took 640 to 896 bytes of stack (k3x3, k3x1), which with
// the core's own frame exceeded the 1 KiB the cores get (a 3x1 conv failed to
// link). Unpipelined, every instance takes 320 bytes. `UK_CONV_TAP_PIPELINE`
// (`--iree-amdaie-ukernel-extra-defines`) restores the pipelined loops, for
// measurements.
#ifdef UK_CONV_TAP_PIPELINE
#define CONV_TAP_LOOP
#else
#define CONV_TAP_LOOP _Pragma("clang loop pipeline(disable)")
#endif

// Concatenates 8 vectors of 8 into one row-major 8 x 8 tile.
template <typename T>
static inline aie::vector<T, 64> concat8(const aie::vector<T, 8> (&rows)[8]) {
  return aie::concat(rows[0], rows[1], rows[2], rows[3], rows[4], rows[5],
                     rows[6], rows[7]);
}

// The 8 x 8 (ow, ic) tile of a channel group starting at pixel `p`. A pixel
// of a group is 16 bytes and the buffer is 64-byte aligned.
static inline aie::vector<bfloat16, 64> loadA(const bfloat16 *__restrict p) {
  return aie::load_unaligned_v<64>(p, 8);
}

// The 8 x 8 (ic, oc) tile from the contiguous (oc, ic) block at `p`, which
// starts at a multiple of 64 elements of the buffer.
static inline aie::vector<bfloat16, 64> loadB(const bfloat16 *__restrict p) {
  return aie::transpose(aie::load_unaligned_v<64>(p, 32), kT, kS);
}

// The 8 x 8 (ow, oc) accumulator tile starting at `p` (OCT-strided rows).
template <unsigned OCT>
static inline aie::vector<float, 64> loadC(const float *__restrict p) {
  aie::vector<float, 8> rows[8];
  AIE_LOOP_UNROLL_FULL
  for (unsigned r = 0; r < 8; ++r)
    rows[r] = aie::load_v<8>(p + r * OCT);
  return concat8(rows);
}

template <unsigned OCT>
static inline void storeC(float *__restrict p, const aie::vector<float, 64> &v) {
  AIE_LOOP_UNROLL_FULL
  for (unsigned r = 0; r < 8; ++r) aie::store_v(p + r * OCT, v.extract<8>(r));
}

// `NR` (1 or 2) row tiles of 8 output columns starting at column `ow` of
// output row `oh`, for output channels [oc, oc + 16).
template <unsigned NR, unsigned OHT, unsigned OWT, unsigned OCT, unsigned ICT,
          unsigned IW, unsigned KH, unsigned KW>
static inline void convBlock(const bfloat16 *__restrict in,
                             const bfloat16 *__restrict filt,
                             float *__restrict acc, unsigned oh, unsigned ow,
                             unsigned oc) {
  constexpr unsigned IH = OHT + KH - 1;
  constexpr unsigned groups = ICT / kS;
  constexpr unsigned inGroupStride = IH * IW * kS;  // one input channel group
  constexpr unsigned filtGroupStride = OCT * kS;    // one tap's channel group
  float *__restrict pC0 = acc + (oh * OWT + ow) * OCT + oc;
  float *__restrict pC1 = pC0 + kR * OCT;  // 8 output columns further

  MMUL C00(loadC<OCT>(pC0));
  MMUL C01(loadC<OCT>(pC0 + kT));
  MMUL C10, C11;
  if constexpr (NR == 2) {
    C10 = MMUL(loadC<OCT>(pC1));
    C11 = MMUL(loadC<OCT>(pC1 + kT));
  }

  CONV_TAP_LOOP
  for (unsigned kh = 0; kh < KH; ++kh) {
    CONV_TAP_LOOP
    for (unsigned kw = 0; kw < KW; ++kw) {
      const bfloat16 *__restrict pA0 = in + ((oh + kh) * IW + ow + kw) * kS;
      const bfloat16 *__restrict pB0 =
          filt + (kh * KW + kw) * groups * filtGroupStride + oc * kS;
      CONV_TAP_LOOP
      for (unsigned g = 0; g < groups; ++g) {
        const bfloat16 *__restrict pA = pA0 + g * inGroupStride;
        const bfloat16 *__restrict pB = pB0 + g * filtGroupStride;
        aie::vector<bfloat16, 64> B0 = loadB(pB);
        aie::vector<bfloat16, 64> B1 = loadB(pB + kT * kS);
        aie::vector<bfloat16, 64> A0 = loadA(pA);
        C00.mac(A0, B0);
        C01.mac(A0, B1);
        if constexpr (NR == 2) {
          aie::vector<bfloat16, 64> A1 = loadA(pA + kR * kS);
          C10.mac(A1, B0);
          C11.mac(A1, B1);
        }
      }
    }
  }

  storeC<OCT>(pC0, C00.template to_vector<float>());
  storeC<OCT>(pC0 + kT, C01.template to_vector<float>());
  if constexpr (NR == 2) {
    storeC<OCT>(pC1, C10.template to_vector<float>());
    storeC<OCT>(pC1 + kT, C11.template to_vector<float>());
  }
}

template <unsigned OHT, unsigned OWT, unsigned OCT, unsigned ICT, unsigned IW,
          unsigned KH, unsigned KW>
static inline void conv_bf16_bf16_f32(const bfloat16 *__restrict in,
                                      const bfloat16 *__restrict filt,
                                      float *__restrict acc) {
  static_assert(OWT % kR == 0, "output columns must be 8-multiples");
  static_assert(OCT % (2 * kT) == 0, "output channels must be 16-multiples");
  static_assert(ICT % kS == 0, "input channels must be whole mmul depths");
  static_assert(IW >= OWT + KW - 1, "input row narrower than its window");

  // As in the matmul ukernel: the bfp16 emulation converts A and B with the
  // core rounding mode, whose default (floor) biases every element low. Use
  // round-to-nearest-even and restore the caller's mode at the end.
  aie::rounding_mode savedRounding =
      aie::swap_rounding(aie::rounding_mode::conv_even);

  for (unsigned oc = 0; oc < OCT; oc += 2 * kT) {
    for (unsigned oh = 0; oh < OHT; ++oh) {
      // Pairs of tiles, then an odd one.
      unsigned ow = 0;
      for (; ow + 2 * kR <= OWT; ow += 2 * kR)
        convBlock<2, OHT, OWT, OCT, ICT, IW, KH, KW>(in, filt, acc, oh, ow, oc);
      if constexpr ((OWT / kR) % 2 != 0)
        convBlock<1, OHT, OWT, OCT, ICT, IW, KH, KW>(in, filt, acc, oh, ow, oc);
    }
  }

  aie::set_rounding(savedRounding);
}

}  // namespace

// clang-format off
extern "C" {

#define conv_named_c_func(name, OHT, OWT, OCT, ICT, IW, KH, KW)                 \
  void name(bfloat16 *in, unsigned offsetIn, bfloat16 *filt,                    \
            unsigned offsetFilt, float *acc, unsigned offsetAcc) {              \
    conv_bf16_bf16_f32<OHT, OWT, OCT, ICT, IW, KH, KW>(                         \
        in + offsetIn, filt + offsetFilt, acc + offsetAcc);                     \
  }

// The compiler passes the functions a device calls as `UK_INSTANCES`, a list
// of `UK_INSTANCE(name, in, filt, acc, OHT, OWT, OCT, ICT, IW, KH, KW)` with
// MLIR element type names (bf16, bf16, f32 only).
#define UK_INSTANCE(name, in, filt, acc, OHT, OWT, OCT, ICT, IW, KH, KW)        \
  conv_named_c_func(name, OHT, OWT, OCT, ICT, IW, KH, KW)

#ifndef UK_INSTANCES
#error "UK_INSTANCES must list the functions to define"
#endif
UK_INSTANCES

}  // extern "C"
// clang-format on
