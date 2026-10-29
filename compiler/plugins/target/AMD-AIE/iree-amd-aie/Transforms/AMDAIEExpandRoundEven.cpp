// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Expands math.roundeven into integer operations on the float's bits before
// the conversion to LLVM.
//
// Peano has no instruction selection for llvm.roundeven on aie2p ("unable to
// legalize instruction ... G_INTRINSIC_ROUNDEVEN"), nor for any of the other
// float rounding intrinsics or llvm.copysign, which the upstream math
// expansion of roundeven relies on. Integer bit operations, shifts, compares
// and sitofp are supported, so the rounding is done on the significand:
//
//   e = biased exponent, m = significand with the implicit bit,
//   s = number of fraction bits of m (mantissaBits + bias - e)
//   e <  bias - 1  (|x| < 0.5):           +-0 with the sign of x
//   e >= mantissaBits + bias (integral, inf, NaN): x unchanged
//   otherwise: q = m >> s, rounded up when the dropped bits are above half or
//              exactly half with q odd; the result is sitofp(q) with the sign
//              of x (q fits in the significand, so this is exact).
//
// This is bit-exact with round-half-to-even (checked over all f32 and bf16
// bit patterns) and keeps the sign of zero. A math.roundeven typically comes
// from a quantization (round before clamp and cast) fused after a matmul.

#include "iree-amd-aie/Transforms/Passes.h"
#include "llvm/ADT/APFloat.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define DEBUG_TYPE "iree-amdaie-expand-round-even"

namespace mlir::iree_compiler::AMDAIE {

namespace {

struct ExpandRoundEven final : OpRewritePattern<math::RoundEvenOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(math::RoundEvenOp op,
                                PatternRewriter &rewriter) const override {
    Type type = op.getType();
    auto floatTy = dyn_cast<FloatType>(getElementTypeOrSelf(type));
    // IEEE binary layouts: sign, biased exponent, mantissa with an implicit
    // leading bit, all-ones exponent for inf/NaN.
    if (!isa_and_present<Float16Type, BFloat16Type, Float32Type, Float64Type>(
            floatTy))
      return rewriter.notifyMatchFailure(op, "not an IEEE binary float type");

    const llvm::fltSemantics &sem = floatTy.getFloatSemantics();
    int64_t width = floatTy.getWidth();
    int64_t mantissaBits = llvm::APFloat::semanticsPrecision(sem) - 1;
    int64_t bias = 1 - llvm::APFloat::semanticsMinExponent(sem);
    int64_t exponentBits = width - 1 - mantissaBits;

    Location loc = op.getLoc();
    auto intElemTy = rewriter.getIntegerType(width);
    Type intTy = intElemTy;
    if (auto shapedTy = dyn_cast<ShapedType>(type))
      intTy = shapedTy.clone(intElemTy);
    auto cst = [&](const APInt &value) -> Value {
      TypedAttr attr = rewriter.getIntegerAttr(intElemTy, value);
      if (auto shapedTy = dyn_cast<ShapedType>(intTy))
        attr = DenseElementsAttr::get(shapedTy, attr);
      return arith::ConstantOp::create(rewriter, loc, intTy, attr);
    };
    auto cstInt = [&](int64_t value) {
      return cst(APInt(width, value, /*isSigned=*/true));
    };

    Value bits = arith::BitcastOp::create(rewriter, loc, intTy, op.getOperand());
    Value exponent = arith::AndIOp::create(
        rewriter, loc,
        arith::ShRUIOp::create(rewriter, loc, bits, cstInt(mantissaBits)),
        cstInt((int64_t(1) << exponentBits) - 1));
    Value sign = arith::AndIOp::create(rewriter, loc, bits,
                                       cst(APInt::getSignMask(width)));
    Value significand = arith::OrIOp::create(
        rewriter, loc,
        arith::AndIOp::create(rewriter, loc, bits,
                              cst(APInt::getLowBitsSet(width, mantissaBits))),
        cst(APInt::getOneBitSet(width, mantissaBits)));

    // Rounding of the significand, valid for exponents in
    // [bias - 1, mantissaBits + bias), where 1 <= shift <= mantissaBits + 1.
    Value one = cstInt(1);
    Value shift = arith::SubIOp::create(
        rewriter, loc, cstInt(mantissaBits + bias), exponent);
    Value half = arith::ShLIOp::create(
        rewriter, loc, one, arith::SubIOp::create(rewriter, loc, shift, one));
    Value fractionMask = arith::SubIOp::create(
        rewriter, loc, arith::ShLIOp::create(rewriter, loc, one, shift), one);
    Value fraction =
        arith::AndIOp::create(rewriter, loc, significand, fractionMask);
    Value quotient = arith::ShRUIOp::create(rewriter, loc, significand, shift);
    Value aboveHalf = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::ugt, fraction, half);
    Value isHalf = arith::CmpIOp::create(rewriter, loc,
                                         arith::CmpIPredicate::eq, fraction, half);
    Value isOdd = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::ne,
        arith::AndIOp::create(rewriter, loc, quotient, one), cstInt(0));
    Value roundUp = arith::OrIOp::create(
        rewriter, loc, aboveHalf,
        arith::AndIOp::create(rewriter, loc, isHalf, isOdd));
    Value rounded = arith::AddIOp::create(
        rewriter, loc, quotient,
        arith::ExtUIOp::create(rewriter, loc, intTy, roundUp));
    Value roundedBits = arith::OrIOp::create(
        rewriter, loc,
        arith::BitcastOp::create(
            rewriter, loc, intTy,
            arith::SIToFPOp::create(rewriter, loc, type, rounded)),
        sign);

    Value belowHalf = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::ult, exponent, cstInt(bias - 1));
    Value integral = arith::CmpIOp::create(rewriter, loc,
                                           arith::CmpIPredicate::uge, exponent,
                                           cstInt(mantissaBits + bias));
    Value result = arith::SelectOp::create(
        rewriter, loc, integral, bits,
        arith::SelectOp::create(rewriter, loc, belowHalf, sign, roundedBits));
    rewriter.replaceOpWithNewOp<arith::BitcastOp>(op, type, result);
    return success();
  }
};

class AMDAIEExpandRoundEvenPass
    : public impl::AMDAIEExpandRoundEvenBase<AMDAIEExpandRoundEvenPass> {
 public:
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<ExpandRoundEven>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      return signalPassFailure();
  }
};

}  // namespace

std::unique_ptr<Pass> createAMDAIEExpandRoundEvenPass() {
  return std::make_unique<AMDAIEExpandRoundEvenPass>();
}

}  // namespace mlir::iree_compiler::AMDAIE
