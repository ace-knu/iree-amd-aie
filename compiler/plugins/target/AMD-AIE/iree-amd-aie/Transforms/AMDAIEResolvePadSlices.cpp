// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Resolve the slices of a constant pad of a contraction operand once the
// reduction loop is peeled, so that the pad never reaches the data movement.
//
// A K-folded contraction reads `pad(x, high = [.., P], value = c)` (the bias
// rows of the weight are multiplied by those padded columns). Tiled along K,
// every K tile of that operand lies either entirely in `x` or entirely in the
// padding, as the K tile divides the unpadded K. Then:
//   - a slice of the pad within `x` becomes the same slice of `x`, so the
//     tiles read from memory are the plain operand and every DMA keeps its
//     uniform pattern;
//   - a slice within the padding becomes a fill with `c`, and a pack of such a
//     fill becomes a fill of the pack's destination. A fill of a local (L1)
//     buffer that DMAs also write gets a buffer of its own, which the core
//     fills: the padded K tile (the peeled last iteration) costs one more
//     matmul step on the core and no data movement.
// Slice bounds are proved from the loop bounds (ValueBoundsOpInterface), so
// this runs after AMDAIEPeelForLoop, where the first and last K iterations are
// separate from the loop. A slice that straddles source and padding is left
// alone, and the dispatch then fails to lower as before.

#include "iree-amd-aie/Transforms/Passes.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Transforms/RegionUtils.h"

#define DEBUG_TYPE "iree-amdaie-resolve-pad-slices"

namespace mlir::iree_compiler::AMDAIE {

namespace {

/// The pad at the root of a chain of unit-stride, rank-preserving
/// extract_slice ops ending in `sliceOp`, with the offsets of `sliceOp` into
/// it; nullopt if the chain does not end in a static constant high pad.
struct PadSlice {
  tensor::PadOp padOp;
  SmallVector<OpFoldResult> offsets;
  TypedAttr padValue;
};

static std::optional<PadSlice> getPadSlice(RewriterBase &rewriter,
                                           tensor::ExtractSliceOp sliceOp) {
  SmallVector<tensor::ExtractSliceOp> chain;
  Value source = sliceOp.getResult();
  while (auto slice = source.getDefiningOp<tensor::ExtractSliceOp>()) {
    if (!slice.hasUnitStride() ||
        slice.getSourceType().getRank() != slice.getType().getRank())
      return std::nullopt;
    chain.push_back(slice);
    source = slice.getSource();
  }
  auto padOp = source.getDefiningOp<tensor::PadOp>();
  if (!padOp || !padOp.getSourceType().hasStaticShape() ||
      !padOp.getResultType().hasStaticShape() ||
      !llvm::all_of(padOp.getMixedLowPad(), isZeroInteger))
    return std::nullopt;
  Value padValue = padOp.getConstantPaddingValue();
  TypedAttr padAttr;
  if (!padValue || !matchPattern(padValue, m_Constant(&padAttr)))
    return std::nullopt;

  // Sum the offsets along the chain, from the pad outwards.
  Location loc = sliceOp.getLoc();
  int64_t rank = sliceOp.getType().getRank();
  SmallVector<OpFoldResult> offsets(rank, rewriter.getIndexAttr(0));
  AffineExpr d0, d1;
  bindDims(rewriter.getContext(), d0, d1);
  for (tensor::ExtractSliceOp slice : llvm::reverse(chain)) {
    for (auto [i, offset] : llvm::enumerate(slice.getMixedOffsets())) {
      offsets[i] = affine::makeComposedFoldedAffineApply(
          rewriter, loc, d0 + d1, {offsets[i], offset});
    }
  }
  return PadSlice{padOp, offsets, padAttr};
}

enum class SliceKind { Source, Padding, Mixed };

/// Whether every element of a slice at `offsets` of static `sizes` lies in the
/// source of `padOp` or every element lies in its (high) padding.
static SliceKind classify(tensor::PadOp padOp, ArrayRef<OpFoldResult> offsets,
                          ArrayRef<int64_t> sizes) {
  ArrayRef<int64_t> sourceShape = padOp.getSourceType().getShape();
  bool inSource = true;
  for (auto [offset, size, extent] :
       llvm::zip_equal(offsets, sizes, sourceShape)) {
    FailureOr<int64_t> lb = ValueBoundsConstraintSet::computeConstantBound(
        presburger::BoundType::LB, offset);
    FailureOr<int64_t> ub = ValueBoundsConstraintSet::computeConstantBound(
        presburger::BoundType::UB, offset, /*stopCondition=*/nullptr,
        /*closedUB=*/true);
    if (succeeded(lb) && *lb >= extent) return SliceKind::Padding;
    if (failed(ub) || *ub + size > extent) inSource = false;
  }
  return inSource ? SliceKind::Source : SliceKind::Mixed;
}

/// The constant of the fill that `value` is a (sliced) result of.
static std::optional<Value> getFillValue(Value value) {
  while (auto slice = value.getDefiningOp<tensor::ExtractSliceOp>())
    value = slice.getSource();
  auto fillOp = value.getDefiningOp<linalg::FillOp>();
  if (!fillOp || !matchPattern(fillOp.value(), m_Constant()))
    return std::nullopt;
  return fillOp.value();
}

/// Erase `ops` and the ops that only fed them, as long as they are dead.
static void eraseDeadOps(RewriterBase &rewriter,
                         SmallVector<Operation *> worklist) {
  while (!worklist.empty()) {
    Operation *op = worklist.pop_back_val();
    bool removable = isPure(op) || isa<linalg::FillOp, linalg::PackOp>(op);
    if (!op->use_empty() || !removable) continue;
    for (Value operand : op->getOperands())
      if (Operation *def = operand.getDefiningOp()) worklist.push_back(def);
    rewriter.eraseOp(op);
  }
}

class AMDAIEResolvePadSlicesPass
    : public impl::AMDAIEResolvePadSlicesBase<AMDAIEResolvePadSlicesPass> {
 public:
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<affine::AffineDialect, linalg::LinalgDialect,
                    tensor::TensorDialect>();
  }
  void runOnOperation() override;
};

void AMDAIEResolvePadSlicesPass::runOnOperation() {
  Operation *funcOp = getOperation();
  IRRewriter rewriter(&getContext());
  SmallVector<Operation *> dead;

  // 1. Slices of a pad: a slice of its source, or a fill.
  SmallVector<tensor::ExtractSliceOp> sliceOps;
  funcOp->walk([&](tensor::ExtractSliceOp op) { sliceOps.push_back(op); });
  for (tensor::ExtractSliceOp sliceOp : sliceOps) {
    if (!sliceOp.getType().hasStaticShape()) continue;
    rewriter.setInsertionPoint(sliceOp);
    std::optional<PadSlice> padSlice = getPadSlice(rewriter, sliceOp);
    if (!padSlice) continue;
    ArrayRef<int64_t> sizes = sliceOp.getType().getShape();
    SliceKind kind = classify(padSlice->padOp, padSlice->offsets, sizes);
    LLVM_DEBUG(llvm::dbgs() << "slice " << sliceOp << ": "
                            << static_cast<int>(kind) << "\n");
    Value replacement;
    if (kind == SliceKind::Source) {
      SmallVector<OpFoldResult> strides(sizes.size(),
                                        rewriter.getIndexAttr(1));
      replacement = rewriter.create<tensor::ExtractSliceOp>(
          sliceOp.getLoc(), sliceOp.getType(), padSlice->padOp.getSource(),
          padSlice->offsets, sliceOp.getMixedSizes(), strides);
    } else if (kind == SliceKind::Padding) {
      Value empty = rewriter.create<tensor::EmptyOp>(
          sliceOp.getLoc(), sizes, sliceOp.getType().getElementType());
      Value value = rewriter.create<arith::ConstantOp>(sliceOp.getLoc(),
                                                       padSlice->padValue);
      replacement =
          rewriter.create<linalg::FillOp>(sliceOp.getLoc(), value, empty)
              .getResult(0);
    } else {
      continue;
    }
    Operation *source = sliceOp.getSource().getDefiningOp();
    rewriter.replaceOp(sliceOp, replacement);
    dead.push_back(source);
  }

  // 2. A pack of a fill is a fill of the pack's destination (outer packs
  // first, as an inner pack reads the result of an outer one).
  SmallVector<linalg::FillOp> packFills;
  bool changed = true;
  while (changed) {
    changed = false;
    funcOp->walk([&](linalg::PackOp packOp) {
      std::optional<Value> value = getFillValue(packOp.getSource());
      if (!value) return WalkResult::advance();
      if (Value paddingValue = packOp.getPaddingValue();
          paddingValue && paddingValue != *value)
        return WalkResult::advance();
      rewriter.setInsertionPoint(packOp);
      auto fillOp = rewriter.create<linalg::FillOp>(packOp.getLoc(), *value,
                                                    packOp.getDest());
      dead.push_back(packOp.getSource().getDefiningOp());
      rewriter.replaceOp(packOp, fillOp.getResult(0));
      packFills.push_back(fillOp);
      changed = true;
      return WalkResult::interrupt();
    });
  }

  // 3. A fill of a local buffer that is also written otherwise (a DMA
  // destination) fills a buffer of its own instead.
  for (linalg::FillOp fillOp : packFills) {
    if (fillOp->use_empty()) continue;
    auto toTensorOp = fillOp.getOutputs()[0]
                          .getDefiningOp<bufferization::ToTensorOp>();
    if (!toTensorOp) continue;
    auto allocOp = toTensorOp.getBuffer().getDefiningOp<memref::AllocOp>();
    if (!allocOp) continue;
    auto memSpace =
        dyn_cast_if_present<IntegerAttr>(allocOp.getType().getMemorySpace());
    if (!memSpace || memSpace.getInt() != 2) continue;
    rewriter.setInsertionPoint(allocOp);
    auto newAlloc = cast<memref::AllocOp>(rewriter.clone(*allocOp));
    for (Operation *user : allocOp->getUsers()) {
      if (auto deallocOp = dyn_cast<memref::DeallocOp>(user)) {
        rewriter.setInsertionPoint(deallocOp);
        rewriter.create<memref::DeallocOp>(deallocOp.getLoc(), newAlloc);
      }
    }
    rewriter.setInsertionPoint(fillOp);
    auto newToTensor =
        cast<bufferization::ToTensorOp>(rewriter.clone(*toTensorOp));
    newToTensor->setOperand(0, newAlloc);
    rewriter.modifyOpInPlace(fillOp, [&] {
      fillOp.getOutputsMutable()[0].set(newToTensor.getResult());
    });
    dead.push_back(toTensorOp);
  }

  eraseDeadOps(rewriter, dead);
}

}  // namespace

std::unique_ptr<Pass> createAMDAIEResolvePadSlicesPass() {
  return std::make_unique<AMDAIEResolvePadSlicesPass>();
}

}  // namespace mlir::iree_compiler::AMDAIE
