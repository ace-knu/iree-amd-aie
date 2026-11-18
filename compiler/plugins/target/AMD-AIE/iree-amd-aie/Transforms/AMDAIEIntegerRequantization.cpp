// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Rewrites a constant-scale requantization tail in core code as integer
// arithmetic.
//
// A quantization fused after an integer contraction is, per element,
//
//   [s|u]itofp(acc) -> (* c | / c)* -> roundeven -> [+ zp] -> clamp(lo, hi)
//                   -> fpto[s|u]i
//
// with every c, zp, lo and hi a compile-time constant (the scales of the
// quantized model). On aie2p the core has no scalar float multiply, divide or
// conversion: each op is a soft-float library call, so the tail dominates the
// time of a contraction dispatch and the size of its program. Since the scale
// S (the product of the multipliers over the product of the divisors) is
// known, the tail becomes
//
//   q = round_half_even(acc * M / 2^n) + zp, clamped to [lo, hi]
//
// with M / 2^n the closest representation of S with a 31-bit M, computed in
// i64. That form is not bit-identical to the float one by construction (the
// float tail rounds after every op); it is the exact scale, rounded once.
// It is applied whenever it is safe to execute: S positive and finite, and
// acc * M unable to overflow i64 for any acc of its type.
//
// Only scalar tails are rewritten (the core's elementwise tails are scalar
// loops by the time they reach here); anything else is left to the float
// lowering.
//
// With `tagLift`, the constants that depend on S (M, n, 2^n - 1 and 2^(n-1))
// are marked amdaie.lift, so that AMDAIELiftCoreConstants moves them to data
// memory and same-shaped dispatches of different scales share core code.

#include <cmath>
#include <limits>

#include "iree-amd-aie/Transforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define DEBUG_TYPE "iree-amdaie-integer-requantization"

namespace mlir::iree_compiler::AMDAIE {

namespace {

/// `v` as a finite float constant.
static std::optional<double> getConstFloat(Value v) {
  APFloat apf(0.0);
  if (!matchPattern(v, m_ConstantFloat(&apf)) || !apf.isFinite())
    return std::nullopt;
  bool losesInfo = false;
  apf.convert(APFloat::IEEEdouble(), APFloat::rmNearestTiesToEven, &losesInfo);
  return apf.convertToDouble();
}

/// `v` as a float constant holding a whole number.
static std::optional<int64_t> getConstWhole(Value v) {
  std::optional<double> d = getConstFloat(v);
  if (!d || *d != std::round(*d) || std::abs(*d) > 1e18) return std::nullopt;
  return static_cast<int64_t>(*d);
}

/// For a binary op with one constant operand, the constant and the other
/// operand. `commutative` allows the constant on either side.
template <typename OpTy>
static bool matchConstOperand(Value v, bool commutative, Value &other,
                              Value &cst) {
  auto op = v.getDefiningOp<OpTy>();
  if (!op) return false;
  if (getConstFloat(op.getRhs())) {
    other = op.getLhs();
    cst = op.getRhs();
    return true;
  }
  if (commutative && getConstFloat(op.getLhs())) {
    other = op.getRhs();
    cst = op.getLhs();
    return true;
  }
  return false;
}

/// One side of a clamp: a float min (isMin) or max by a whole constant.
static bool matchClampSide(Value v, bool isMin, Value &inner, int64_t &bound) {
  Value cst;
  bool matched =
      isMin ? (matchConstOperand<arith::MinimumFOp>(v, true, inner, cst) ||
               matchConstOperand<arith::MinNumFOp>(v, true, inner, cst))
            : (matchConstOperand<arith::MaximumFOp>(v, true, inner, cst) ||
               matchConstOperand<arith::MaxNumFOp>(v, true, inner, cst));
  if (!matched) return false;
  std::optional<int64_t> b = getConstWhole(cst);
  if (!b) return false;
  bound = *b;
  return true;
}

/// M and n with M / 2^n closest to `scale`, M below 2^31. Fails if `scale` is
/// not positive and finite or no shift in [1, 62] represents it.
static bool chooseMultiplierAndShift(double scale, int64_t &multiplier,
                                     int64_t &shift) {
  if (!(scale > 0.0) || !std::isfinite(scale)) return false;
  int64_t n = 0;
  while (n < 62 && std::ldexp(scale, n) < static_cast<double>(1u << 30)) ++n;
  int64_t m = std::llround(std::ldexp(scale, n));
  if (m >= (int64_t{1} << 31)) {
    m >>= 1;
    --n;
  }
  if (n < 1 || n > 62 || m <= 0) return false;
  multiplier = m;
  shift = n;
  return true;
}

struct RequantToInteger : public RewritePattern {
  RequantToInteger(MLIRContext *context, bool tagLift)
      : RewritePattern(MatchAnyOpTypeTag(), /*benefit=*/1, context),
        tagLift(tagLift) {}
  bool tagLift;

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    if (!isa<arith::FPToSIOp, arith::FPToUIOp>(op)) return failure();
    auto outTy = dyn_cast<IntegerType>(op->getResult(0).getType());
    if (!outTy || outTy.getWidth() > 32)
      return rewriter.notifyMatchFailure(op, "not a scalar narrow integer");

    // clamp, in either order
    Value cur = op->getOperand(0), inner;
    int64_t lo, hi;
    if (matchClampSide(cur, /*isMin=*/true, inner, hi) &&
        matchClampSide(inner, /*isMin=*/false, cur, lo)) {
    } else if (matchClampSide(cur, /*isMin=*/false, inner, lo) &&
               matchClampSide(inner, /*isMin=*/true, cur, hi)) {
    } else {
      return rewriter.notifyMatchFailure(op, "no constant clamp");
    }
    if (lo > hi) return rewriter.notifyMatchFailure(op, "empty clamp");

    // optional zero point
    int64_t zeroPoint = 0;
    Value cst;
    if (matchConstOperand<arith::AddFOp>(cur, true, inner, cst)) {
      std::optional<int64_t> zp = getConstWhole(cst);
      if (!zp) return rewriter.notifyMatchFailure(op, "zero point not whole");
      zeroPoint = *zp;
      cur = inner;
    }

    auto round = cur.getDefiningOp<math::RoundEvenOp>();
    if (!round) return rewriter.notifyMatchFailure(op, "no roundeven");
    cur = round.getOperand();

    // scale: any chain of constant multipliers and divisors
    double scale = 1.0;
    while (true) {
      if (matchConstOperand<arith::MulFOp>(cur, true, inner, cst)) {
        scale *= *getConstFloat(cst);
      } else if (matchConstOperand<arith::DivFOp>(cur, false, inner, cst)) {
        scale /= *getConstFloat(cst);
      } else {
        break;
      }
      cur = inner;
    }

    Value acc;
    bool accSigned;
    if (auto c = cur.getDefiningOp<arith::SIToFPOp>()) {
      acc = c.getIn();
      accSigned = true;
    } else if (auto c = cur.getDefiningOp<arith::UIToFPOp>()) {
      acc = c.getIn();
      accSigned = false;
    } else {
      return rewriter.notifyMatchFailure(op, "does not start at an integer");
    }
    auto accTy = dyn_cast<IntegerType>(acc.getType());
    if (!accTy || accTy.getWidth() > 32)
      return rewriter.notifyMatchFailure(op, "accumulator wider than i32");

    int64_t multiplier, shift;
    if (!chooseMultiplierAndShift(scale, multiplier, shift))
      return rewriter.notifyMatchFailure(op, "scale not representable");
    unsigned w = accTy.getWidth();
    int64_t maxAbsAcc = accSigned ? (int64_t{1} << (w - 1))
                                  : (int64_t{1} << w) - 1;
    if (maxAbsAcc > std::numeric_limits<int64_t>::max() / multiplier)
      return rewriter.notifyMatchFailure(op, "acc * multiplier may overflow");

    Location loc = op->getLoc();
    Type i64 = rewriter.getI64Type();
    auto c64 = [&](int64_t v) -> Value {
      return rewriter.create<arith::ConstantIntOp>(loc, i64, v);
    };
    // A constant that depends on the scale, marked for lifting.
    auto scaleC64 = [&](int64_t v) -> Value {
      Value c = c64(v);
      if (tagLift)
        c.getDefiningOp()->setAttr("amdaie.lift", rewriter.getUnitAttr());
      return c;
    };
    Value wide = accSigned ? rewriter.create<arith::ExtSIOp>(loc, i64, acc)
                                 .getResult()
                           : rewriter.create<arith::ExtUIOp>(loc, i64, acc)
                                 .getResult();
    Value product =
        rewriter.create<arith::MulIOp>(loc, wide, scaleC64(multiplier));
    // The arithmetic shift floors, so the remainder is in [0, 2^n) for either
    // sign and round-half-to-even reads the same way for both.
    Value quotient =
        rewriter.create<arith::ShRSIOp>(loc, product, scaleC64(shift));
    Value remainder = rewriter.create<arith::AndIOp>(
        loc, product, scaleC64((int64_t{1} << shift) - 1));
    Value half = scaleC64(int64_t{1} << (shift - 1));
    Value pastHalf = rewriter.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::sgt, remainder, half);
    Value atHalf = rewriter.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::eq, remainder, half);
    Value odd = rewriter.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::ne,
        rewriter.create<arith::AndIOp>(loc, quotient, c64(1)), c64(0));
    Value roundUp = rewriter.create<arith::OrIOp>(
        loc, pastHalf, rewriter.create<arith::AndIOp>(loc, atHalf, odd));
    Value q = rewriter.create<arith::SelectOp>(
        loc, roundUp, rewriter.create<arith::AddIOp>(loc, quotient, c64(1)),
        quotient);
    if (zeroPoint != 0)
      q = rewriter.create<arith::AddIOp>(loc, q, c64(zeroPoint));
    q = rewriter.create<arith::MaxSIOp>(loc, q, c64(lo));
    q = rewriter.create<arith::MinSIOp>(loc, q, c64(hi));
    rewriter.replaceOpWithNewOp<arith::TruncIOp>(op, outTy, q);
    return success();
  }
};

class AMDAIEIntegerRequantizationPass
    : public impl::AMDAIEIntegerRequantizationBase<
          AMDAIEIntegerRequantizationPass> {
 public:
  AMDAIEIntegerRequantizationPass() = default;
  AMDAIEIntegerRequantizationPass(
      const AMDAIEIntegerRequantizationOptions &options)
      : AMDAIEIntegerRequantizationBase(options) {}

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<RequantToInteger>(&getContext(), tagLift);
    // Before AMDAIELiftCoreConstants (tagLift), nothing may be folded: a fold
    // of an op on a marked constant (e.g. a vector.broadcast of
    // AMDAIEVectorizeRequantization's multiplier) would put the value back
    // into the code unmarked.
    GreedyRewriteConfig config;
    config.enableFolding(!tagLift).enableConstantCSE(!tagLift);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     config)))
      return signalPassFailure();
  }
};

}  // namespace

std::unique_ptr<Pass> createAMDAIEIntegerRequantizationPass(
    AMDAIEIntegerRequantizationOptions options) {
  return std::make_unique<AMDAIEIntegerRequantizationPass>(options);
}

}  // namespace mlir::iree_compiler::AMDAIE
