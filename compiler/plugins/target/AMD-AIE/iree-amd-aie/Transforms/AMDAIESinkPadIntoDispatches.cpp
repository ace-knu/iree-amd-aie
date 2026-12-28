// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Moves a constant pad that forms a dispatch of its own into the NPU dispatches
// that read its result, so that the padded tensor never exists in memory.
//
// AMDAIEFoldBiasIntoReduction with `in-dispatch-pad` pads a contraction's
// activation with ones along K right before the contraction. Dispatch region
// formation fuses a pad into its producer's dispatch only (and only when
// tagged), so this one becomes a host dispatch that copies the activation:
//   %p = flow.dispatch @pad(%x)          load x -> tensor.pad -> store
//   %q = flow.tensor.reshape %p          (any reshapes keeping the padded dim)
//   flow.dispatch @contraction(%q, ...)  on amd-aie
// The contraction then reads `x` (reshaped the same way) instead, its binding
// shrinks to the unpadded shape, and the pad is redone inside its executable
// right after the load. The pad dispatch goes when nothing else reads it.
// AMDAIEResolvePadSlices later turns the padded K tile into a fill on the
// core.
//
// Only the last dim may be padded, and the reshapes must keep it (same size,
// last); a consumer executable shared by several dispatches is left alone.

#include "iree-amd-aie/Transforms/AMDAIEDispatchRewriteUtils.h"
#include "iree-amd-aie/Transforms/Passes.h"
#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "llvm/ADT/SetVector.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Utils/Utils.h"
#include "mlir/IR/Matchers.h"

#define DEBUG_TYPE "iree-amdaie-sink-pad-into-dispatches"

namespace mlir::iree_compiler::AMDAIE {

namespace {

/// A dispatch whose executable only pads its single input: the pad op and the
/// padded amount of its last dim.
struct PadDispatch {
  tensor::PadOp padOp;
  int64_t padding;
};

static std::optional<PadDispatch> matchPadDispatch(
    IREE::Flow::DispatchOp dispatch, ModuleOp module) {
  if (dispatch.getArguments().size() != 1 || dispatch.getNumResults() != 1 ||
      dispatch.getTiedResultOperandIndex(0))
    return std::nullopt;
  func::FuncOp func = getDispatchFunc(dispatch, module);
  if (!func || func.getNumArguments() != 2) return std::nullopt;
  tensor::PadOp padOp;
  int numOps = 0;
  func.walk([&](Operation *op) {
    if (isa<func::ReturnOp, arith::ConstantOp, tensor::YieldOp>(op) ||
        op->getParentOfType<tensor::PadOp>())
      return;
    if (auto pad = dyn_cast<tensor::PadOp>(op)) padOp = pad;
    ++numOps;
  });
  // load, pad, store (and func itself).
  if (!padOp || numOps != 4) return std::nullopt;
  auto load =
      padOp.getSource().getDefiningOp<IREE::TensorExt::DispatchTensorLoadOp>();
  if (!load || !getFullTensorLoad(load.getResult()) ||
      load.getSource() != func.getArgument(0))
    return std::nullopt;
  if (!padOp.getResultType().hasStaticShape() ||
      !llvm::all_of(padOp.getMixedLowPad(), isZeroInteger) ||
      !padOp.getConstantPaddingValue())
    return std::nullopt;
  SmallVector<int64_t> high = llvm::to_vector(padOp.getStaticHigh());
  int64_t rank = high.size();
  for (int64_t i = 0; i + 1 < rank; ++i)
    if (high[i] != 0) return std::nullopt;
  if (high.back() <= 0) return std::nullopt;
  return PadDispatch{padOp, high.back()};
}

/// The NPU dispatch operand `use` leads to through reshapes keeping the last
/// dim, with the reshapes on the way (outermost first).
struct PadUse {
  IREE::Flow::DispatchOp consumer;
  unsigned operandIdx;
  SmallVector<IREE::Flow::TensorReshapeOp> reshapes;
};

static bool collectUses(Value value, int64_t lastDim,
                        SmallVector<IREE::Flow::TensorReshapeOp> reshapes,
                        ModuleOp module, SmallVector<PadUse> &uses) {
  for (OpOperand &use : value.getUses()) {
    Operation *owner = use.getOwner();
    if (auto reshape = dyn_cast<IREE::Flow::TensorReshapeOp>(owner)) {
      auto type = cast<RankedTensorType>(reshape.getResult().getType());
      if (!type.hasStaticShape() || type.getShape().back() != lastDim)
        return false;
      SmallVector<IREE::Flow::TensorReshapeOp> chain = reshapes;
      chain.push_back(reshape);
      if (!collectUses(reshape.getResult(), lastDim, chain, module, uses))
        return false;
      continue;
    }
    auto consumer = dyn_cast<IREE::Flow::DispatchOp>(owner);
    if (!consumer || !getDispatchTarget(consumer, module)) return false;
    unsigned idx = use.getOperandNumber() -
                   consumer.getArguments().getBeginOperandIndex();
    for (unsigned i = 0, e = consumer.getNumResults(); i < e; ++i)
      if (consumer.getTiedResultOperandIndex(i)) return false;
    uses.push_back({consumer, idx, reshapes});
  }
  return true;
}

class AMDAIESinkPadIntoDispatchesPass
    : public impl::AMDAIESinkPadIntoDispatchesBase<
          AMDAIESinkPadIntoDispatchesPass> {
 public:
  void runOnOperation() override;
};

void AMDAIESinkPadIntoDispatchesPass::runOnOperation() {
  ModuleOp module = getOperation();
  IRRewriter rewriter(module.getContext());

  SmallVector<IREE::Flow::DispatchOp> dispatches;
  module.walk([&](IREE::Flow::DispatchOp d) { dispatches.push_back(d); });

  // How many dispatches call each entry point.
  llvm::DenseMap<Attribute, int> callers;
  for (IREE::Flow::DispatchOp d : dispatches)
    for (SymbolRefAttr ref : d.getEntryPointRefs()) ++callers[ref];

  for (IREE::Flow::DispatchOp padDispatch : dispatches) {
    std::optional<PadDispatch> pad = matchPadDispatch(padDispatch, module);
    if (!pad) continue;
    auto paddedType =
        cast<RankedTensorType>(padDispatch.getResult(0).getType());
    int64_t lastDim = paddedType.getShape().back();
    SmallVector<PadUse> uses;
    if (!collectUses(padDispatch.getResult(0), lastDim, {}, module, uses) ||
        uses.empty())
      continue;

    // Every consumer reads the operand with one full-tensor load.
    struct Rewrite {
      PadUse use;
      func::FuncOp func;
      IREE::TensorExt::DispatchTensorLoadOp load;
    };
    SmallVector<Rewrite> rewrites;
    bool ok = true;
    for (PadUse &use : uses) {
      func::FuncOp func = getDispatchFunc(use.consumer, module);
      SmallVector<SymbolRefAttr> refs =
          llvm::to_vector(use.consumer.getEntryPointRefs());
      if (!func || refs.size() != 1 || callers[refs.front()] != 1) {
        ok = false;
        break;
      }
      BlockArgument arg = func.getArgument(use.operandIdx);
      IREE::TensorExt::DispatchTensorLoadOp load;
      for (Operation *user : arg.getUsers()) {
        auto l = dyn_cast<IREE::TensorExt::DispatchTensorLoadOp>(user);
        if (!l || !getFullTensorLoad(l.getResult()) || load) {
          load = nullptr;
          break;
        }
        load = l;
      }
      if (!load) {
        ok = false;
        break;
      }
      rewrites.push_back({use, func, load});
    }
    if (!ok) continue;

    Value source = padDispatch.getArguments()[0];
    Value padValue = pad->padOp.getConstantPaddingValue();
    TypedAttr padAttr;
    if (!matchPattern(padValue, m_Constant(&padAttr))) continue;

    for (Rewrite &r : rewrites) {
      // The executable: a smaller binding, padded right after its load.
      auto loadType = cast<RankedTensorType>(r.load.getType());
      SmallVector<int64_t> shape(loadType.getShape());
      shape.back() -= pad->padding;
      BlockArgument arg = r.func.getArgument(r.use.operandIdx);
      growBinding(rewriter, arg, r.load, shape);
      auto newLoad = cast<IREE::TensorExt::DispatchTensorLoadOp>(
          *arg.getUsers().begin());
      rewriter.setInsertionPointAfter(newLoad);
      Value value =
          rewriter.create<arith::ConstantOp>(newLoad.getLoc(), padAttr);
      tensor::PadOp newPad =
          tensor::createPadHighOp(loadType, newLoad.getResult(), value,
                                  /*nofold=*/false, newLoad.getLoc(), rewriter);
      rewriter.replaceAllUsesExcept(newLoad.getResult(), newPad.getResult(),
                                    newPad);
      SmallVector<Type> argTypes(llvm::map_range(
          r.func.getArguments(), [](BlockArgument a) { return a.getType(); }));
      r.func.setType(rewriter.getFunctionType(argTypes, /*results=*/{}));

      // The call site: the unpadded tensor, reshaped like the padded one.
      rewriter.setInsertionPoint(r.use.consumer);
      Value operand = source;
      auto operandType = cast<RankedTensorType>(
          r.use.consumer.getArguments()[r.use.operandIdx].getType());
      SmallVector<int64_t> operandShape(operandType.getShape());
      operandShape.back() -= pad->padding;
      auto newType =
          RankedTensorType::get(operandShape, operandType.getElementType());
      if (cast<RankedTensorType>(source.getType()) != newType) {
        auto reshape = IREE::Flow::TensorReshapeOp::create(
            rewriter, r.use.consumer.getLoc(), newType, source, ValueRange{},
            ValueRange{});
        if (!r.use.reshapes.empty())
          reshape->setAttrs(r.use.reshapes.back()->getDiscardableAttrDictionary());
        operand = reshape.getResult();
      }
      rewriter.modifyOpInPlace(r.use.consumer, [&] {
        r.use.consumer.getArgumentsMutable()[r.use.operandIdx].set(operand);
      });
    }

    // The pad dispatch and its reshapes, now unread.
    llvm::SetVector<Operation *> dead;
    for (Rewrite &r : rewrites)
      for (IREE::Flow::TensorReshapeOp reshape : llvm::reverse(r.use.reshapes))
        dead.insert(reshape);
    dead.insert(padDispatch);
    for (Operation *op : dead)
      if (op->use_empty()) rewriter.eraseOp(op);
  }
}

}  // namespace

std::unique_ptr<Pass> createAMDAIESinkPadIntoDispatchesPass() {
  return std::make_unique<AMDAIESinkPadIntoDispatchesPass>();
}

}  // namespace mlir::iree_compiler::AMDAIE
