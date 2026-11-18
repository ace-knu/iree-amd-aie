// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// GELU epilogues of matmuls. Int8: an i32 accumulator tile to int8, with GELU
// in its tanh form,
//   x = in * inScale
//   q = sat(rne(0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))) / outScale)
//           + zp)
// 16 lanes at a time in bf16 with fp32 accumulators, tanh on the core's
// vector tanh unit. The erf form the model has differs from this by at most
// about 1e-3 (absolute, in x's units). Bf16: an f32 accumulator tile to bf16,
// the same form without the scales.

#include <aie_api/aie.hpp>

#include "aie_kernels/aie_kernel_utils.h"
#include <stdint.h>

template <int MN>
void gelu_requant(const int32_t *__restrict in, float inScale, float invOut,
                  float zeroPoint, int8_t *__restrict out) {
  static_assert(MN % 16 == 0);
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  ::aie::set_saturation(aie::saturation_mode::saturate);
  const bfloat16 c = 0.7978845608f, b = 0.044715f, one = 1.0f;
  const bfloat16 s = inScale, halfInvOut = 0.5f * invOut;
  aie::accum<accfloat, 16> zp;
  zp.from_vector(aie::broadcast<float, 16>(zeroPoint));
  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_MIN_ITERATION_COUNT(MN / 16)
  for (int i = 0; i < MN; i += 16) {
    aie::vector<int32_t, 16> a = aie::load_v<16>(in + i);
    aie::vector<bfloat16, 16> x =
        aie::mul(aie::to_float<bfloat16>(a, 0), s).to_vector<bfloat16>();
    aie::accum<accfloat, 16> xAcc;
    xAcc.from_vector(x);
    aie::vector<bfloat16, 16> bx2 =
        aie::mul(aie::mul(x, x).to_vector<bfloat16>(), b).to_vector<bfloat16>();
    // x + b x^3
    aie::vector<bfloat16, 16> inner = aie::mac(xAcc, bx2, x).to_vector<bfloat16>();
    aie::accum<accfloat, 16> u = aie::mul(inner, c);
    aie::vector<bfloat16, 16> t = aie::tanh<bfloat16>(u.to_vector<float>());
    aie::vector<bfloat16, 16> xh =
        aie::mul(x, aie::add(t, one)).to_vector<bfloat16>();
    aie::accum<accfloat, 16> y = aie::mac(zp, xh, halfInvOut);
    aie::store_v(out + i, aie::to_fixed<int8_t>(y.to_vector<float>(), 0));
  }
}

// The bf16 GELU epilogue of a bf16 matmul: an f32 accumulator tile to bf16,
// with the same tanh form computed in bf16.
template <int MN>
void gelu_bf16(const float *__restrict in, bfloat16 *__restrict out) {
  static_assert(MN % 16 == 0);
  // Round to nearest even into bf16, as the arith.truncf it replaces.
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  const bfloat16 c = 0.7978845608f, b = 0.044715f, one = 1.0f, half = 0.5f;
  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_MIN_ITERATION_COUNT(MN / 16)
  for (int i = 0; i < MN; i += 16) {
    aie::accum<accfloat, 16> xAcc;
    xAcc.from_vector(aie::load_v<16>(in + i));
    aie::vector<bfloat16, 16> x = xAcc.to_vector<bfloat16>();
    aie::vector<bfloat16, 16> bx2 =
        aie::mul(aie::mul(x, x).to_vector<bfloat16>(), b).to_vector<bfloat16>();
    // x + b x^3
    aie::vector<bfloat16, 16> inner = aie::mac(xAcc, bx2, x).to_vector<bfloat16>();
    aie::accum<accfloat, 16> u = aie::mul(inner, c);
    aie::vector<bfloat16, 16> t = aie::tanh<bfloat16>(u.to_vector<float>());
    aie::vector<bfloat16, 16> xh =
        aie::mul(x, aie::add(t, one)).to_vector<bfloat16>();
    aie::store_v(out + i, aie::mul(xh, half).to_vector<bfloat16>());
  }
}

// clang-format off
extern "C" {

#define gelu_named_c_func(name, M, N)                                                  \
  void name(const int32_t *in, int64_t offsetIn, float inScale, float invOut,          \
            float zeroPoint, int8_t *out, int64_t offsetOut) {                         \
    gelu_requant<M * N>(in + offsetIn, inScale, invOut, zeroPoint, out + offsetOut);   \
  }

// The compiler passes the functions a device calls as `UK_INSTANCES`, a list
// of `UK_INSTANCE(name, in, out, M, N)` with MLIR element type names.
#define gelu_instance_i32_i8(name, M, N) gelu_named_c_func(name, M, N)
#define gelu_instance_f32_bf16(name, M, N)                                             \
  void name(const float *in, int64_t offsetIn, bfloat16 *out, int64_t offsetOut) {     \
    gelu_bf16<M * N>(in + offsetIn, out + offsetOut);                                  \
  }
#define UK_INSTANCE(name, in, out, M, N) gelu_instance_##in##_##out(name, M, N)

#ifndef UK_INSTANCES
#error "UK_INSTANCES must list the functions to define"
#endif
UK_INSTANCES

}  // extern "C"
// clang-format on
