// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Expands the floating-point min/max ops (arith.minimumf, maximumf, minnumf,
// maxnumf) into compare + select before the conversion to LLVM.
//
// Peano has no instruction selection for the LLVM float min/max intrinsics
// these ops lower to (llvm.minimum/maximum/minnum/maxnum, scalar or vector:
// "unable to legalize instruction ... G_FMINIMUM"), while fcmp + select is
// supported. The 512-bit vector min/max ops are converted to AIEVec earlier
// and are not affected; this handles what is left, e.g. a scalar clamp in a
// requantization fused after a matmul.
//
// The expansion follows upstream arith-expand (which also expands integer
// min/max and ceil/floor division, so it is not used as a whole):
//   minimumf/maximumf: NaN if either operand is NaN;
//   minnumf/maxnumf:   the other operand if one is NaN.
// Like upstream, -0.0 and +0.0 compare equal (either may be returned).

#include "iree-amd-aie/Transforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define DEBUG_TYPE "iree-amdaie-expand-float-min-max"

namespace mlir::iree_compiler::AMDAIE {

namespace {

/// minimumf/maximumf: `isNaN(rhs) ? rhs : (lhs <pred> rhs ? lhs : rhs)` with an
/// unordered predicate, so a NaN lhs is selected by the first compare.
template <typename OpTy, arith::CmpFPredicate pred>
struct ExpandMinimumMaximumF final : OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;
  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value lhs = op.getLhs(), rhs = op.getRhs();
    Value cmp = arith::CmpFOp::create(rewriter, loc, pred, lhs, rhs);
    Value select = arith::SelectOp::create(rewriter, loc, cmp, lhs, rhs);
    Value rhsIsNaN = arith::CmpFOp::create(
        rewriter, loc, arith::CmpFPredicate::UNO, rhs, rhs);
    rewriter.replaceOpWithNewOp<arith::SelectOp>(op, rhsIsNaN, rhs, select);
    return success();
  }
};

/// minnumf/maxnumf: `isNaN(lhs) ? rhs : (lhs <pred> rhs ? lhs : rhs)`; a NaN
/// rhs fails the unordered compare's alternative and lhs is kept.
template <typename OpTy, arith::CmpFPredicate pred>
struct ExpandMinNumMaxNumF final : OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;
  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value lhs = op.getLhs(), rhs = op.getRhs();
    Value cmp = arith::CmpFOp::create(rewriter, loc, pred, lhs, rhs);
    Value select = arith::SelectOp::create(rewriter, loc, cmp, lhs, rhs);
    Value lhsIsNaN = arith::CmpFOp::create(
        rewriter, loc, arith::CmpFPredicate::UNO, lhs, lhs);
    rewriter.replaceOpWithNewOp<arith::SelectOp>(op, lhsIsNaN, rhs, select);
    return success();
  }
};

class AMDAIEExpandFloatMinMaxPass
    : public impl::AMDAIEExpandFloatMinMaxBase<AMDAIEExpandFloatMinMaxPass> {
 public:
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<
        ExpandMinimumMaximumF<arith::MinimumFOp, arith::CmpFPredicate::ULT>,
        ExpandMinimumMaximumF<arith::MaximumFOp, arith::CmpFPredicate::UGT>,
        ExpandMinNumMaxNumF<arith::MinNumFOp, arith::CmpFPredicate::ULT>,
        ExpandMinNumMaxNumF<arith::MaxNumFOp, arith::CmpFPredicate::UGT>>(
        &getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      return signalPassFailure();
  }
};

}  // namespace

std::unique_ptr<Pass> createAMDAIEExpandFloatMinMaxPass() {
  return std::make_unique<AMDAIEExpandFloatMinMaxPass>();
}

}  // namespace mlir::iree_compiler::AMDAIE
