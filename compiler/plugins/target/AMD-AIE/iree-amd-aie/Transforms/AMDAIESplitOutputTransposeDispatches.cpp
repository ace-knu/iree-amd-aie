// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Moves the output transpose of NPU contraction and conv dispatches out to a
// host dispatch, at the Flow dispatch boundary and ahead of the passes that
// rewrite those dispatches further (AMDAIENormalizeConvDispatches,
// AMDAIEFoldBiasIntoContractionDispatches, AMDAIEChunkConvDispatches,
// AMDAIEPadContractionDispatches).
//
// The channels-last preprocessing runs a conv in NHWC between two transposes.
// Between two convs, or a conv and a pooling, they cancel; when the conv's
// result is the graph's (or goes to an op the transpose cannot move through),
// IREE fuses the NHWC -> NCHW transpose into the conv dispatch, as the output
// map of the elementwise consumer that also holds the bias add and the ReLU:
//
//   %conv = linalg.generic ... -> tensor<28x28x64xf32>          // H, W, C
//   %out = linalg.generic {maps = [(d0, d1, d2) -> (d0, d1, d2),  // %conv
//                                  (d0, d1, d2) -> (d2),          // bias
//                                  (d0, d1, d2) -> (d2, d0, d1)]} // C, H, W
//   store %out -> tensor<64x28x28xf32>
//
// A 1x1 conv run as a matmul gets the same ([M, N] -> [N, M]). The NPU
// pipelines take an epilogue whose maps are identities only: the core writes
// its accumulator tile in the order it holds it. So the consumer is rewritten
// to keep its loops in the order of the contraction's result (its output map
// becomes the identity, every input map is renamed the same way) and the
// dispatch stores that layout; a host dispatch then lays the result out as
// before (`createRelayoutDispatch`). The later passes see the plain form, with
// the bias add still in the consumer for the bias fold.
//
// Only a consumer that is elementwise (parallel loops, projected-permutation
// maps), whose result is the dispatch's one full store and whose init it does
// not read, is moved. A second reader of the contraction result, a residual
// add or a partial store stay as they are, and the strategy reports them.

#include "iree-amd-aie/Transforms/AMDAIEDispatchRewriteUtils.h"
#include "iree-amd-aie/Transforms/Passes.h"
#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtTypes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineMap.h"

#define DEBUG_TYPE "iree-amdaie-split-output-transpose-dispatches"

namespace mlir::iree_compiler::AMDAIE {

namespace {

using IREE::TensorExt::DispatchTensorStoreOp;
using IREE::TensorExt::DispatchTensorType;

/// A contraction or a conv: a linalg op with a reduction loop whose payload
/// multiplies (a max pooling has a reduction loop too, but no product).
static bool isContractionOrConv(Operation *op) {
  auto linalgOp = dyn_cast_if_present<linalg::LinalgOp>(op);
  if (!linalgOp || linalgOp.getNumReductionLoops() == 0) return false;
  bool multiplies = false;
  linalgOp->walk([&](Operation *inner) {
    if (isa<arith::MulFOp, arith::MulIOp>(inner)) multiplies = true;
  });
  return multiplies;
}

/// The elementwise consumer of a contraction result that writes the
/// dispatch's output transposed, as described at the top of this file.
struct TransposedOutput {
  linalg::GenericOp epilogue;
  OpOperand *root;  // the epilogue input that is the contraction's result
  DispatchTensorStoreOp store;
  BlockArgument outArg;
};

static std::optional<TransposedOutput> matchTransposedOutput(
    func::FuncOp func) {
  SmallVector<DispatchTensorStoreOp> stores;
  func.walk([&](DispatchTensorStoreOp s) { stores.push_back(s); });
  if (stores.size() != 1) return std::nullopt;
  DispatchTensorStoreOp store = stores.front();
  auto outArg = dyn_cast<BlockArgument>(store.getTarget());
  if (!outArg) return std::nullopt;
  // The store writes the whole binding.
  auto valueType = dyn_cast<RankedTensorType>(store.getValue().getType());
  auto dtt = cast<DispatchTensorType>(outArg.getType());
  if (!valueType || !valueType.hasStaticShape() ||
      valueType.getShape() != dtt.asRankedTensorType().getShape() ||
      !llvm::all_of(store.getStaticOffsets(),
                    [](int64_t o) { return o == 0; }) ||
      !llvm::all_of(store.getStaticStrides(),
                    [](int64_t s) { return s == 1; }))
    return std::nullopt;

  auto epilogue = store.getValue().getDefiningOp<linalg::GenericOp>();
  if (!epilogue || !linalg::isElementwise(epilogue) ||
      epilogue.getNumDpsInits() != 1 || !epilogue->getResult(0).hasOneUse())
    return std::nullopt;
  OpOperand *init = epilogue.getDpsInitOperand(0);
  if (epilogue.payloadUsesValueFromOperand(init) ||
      !init->get().getDefiningOp<tensor::EmptyOp>())
    return std::nullopt;
  AffineMap outMap = epilogue.getMatchingIndexingMap(init);
  if (!outMap.isPermutation()) return std::nullopt;

  OpOperand *root = nullptr;
  for (OpOperand *input : epilogue.getDpsInputOperands()) {
    if (!isContractionOrConv(input->get().getDefiningOp())) continue;
    if (root) return std::nullopt;  // two contraction results
    root = input;
  }
  if (!root || !root->get().hasOneUse()) return std::nullopt;
  AffineMap rootMap = epilogue.getMatchingIndexingMap(root);
  // Nothing to move when the consumer already writes the contraction's
  // layout (a plain ReLU, a bias add).
  if (!rootMap.isPermutation() || rootMap == outMap) return std::nullopt;
  return TransposedOutput{epilogue, root, store, outArg};
}

/// Rewrites the executable side: the epilogue's loops follow the contraction
/// result (its maps renamed by the inverse of the root map, the output map
/// becomes the identity), its init and result take the contraction result's
/// shape, and the output binding and store follow. Returns the map from the
/// dispatch's original result dims to the new result dims, for the host
/// relayout.
static AffineMap untransposeOutput(IRRewriter &rewriter, func::FuncOp func,
                                   TransposedOutput &t) {
  linalg::GenericOp epilogue = t.epilogue;
  OpOperand *init = epilogue.getDpsInitOperand(0);
  AffineMap rootMap = epilogue.getMatchingIndexingMap(t.root);
  AffineMap outMap = epilogue.getMatchingIndexingMap(init);
  AffineMap rename = inversePermutation(rootMap);  // root dims -> old loops

  SmallVector<AffineMap> maps;
  for (OpOperand &operand : epilogue->getOpOperands()) {
    maps.push_back(&operand == init
                       ? AffineMap::getMultiDimIdentityMap(
                             rootMap.getNumResults(), rewriter.getContext())
                       : epilogue.getMatchingIndexingMap(&operand).compose(
                             rename));
  }
  // All loops are parallel, so renaming them keeps the iterator types.
  epilogue.setIndexingMapsAttr(rewriter.getAffineMapArrayAttr(maps));

  auto rootType = cast<RankedTensorType>(t.root->get().getType());
  auto oldType = cast<RankedTensorType>(epilogue->getResult(0).getType());
  auto newType =
      RankedTensorType::get(rootType.getShape(), oldType.getElementType());
  auto empty = init->get().getDefiningOp<tensor::EmptyOp>();
  rewriter.setInsertionPoint(epilogue);
  Value newEmpty = tensor::EmptyOp::create(rewriter, empty.getLoc(),
                                           newType.getShape(),
                                           newType.getElementType());
  epilogue.setDpsInitOperand(0, newEmpty);
  epilogue->getResult(0).setType(newType);
  if (empty.use_empty()) rewriter.eraseOp(empty);

  auto dtt = cast<DispatchTensorType>(t.outArg.getType());
  t.outArg.setType(DispatchTensorType::get(dtt.getAccess(), newType));
  rewriter.setInsertionPoint(t.store);
  DispatchTensorStoreOp::create(rewriter, t.store.getLoc(),
                                epilogue->getResult(0), t.outArg,
                                /*targetDynamicDims=*/ValueRange{});
  rewriter.eraseOp(t.store);
  SmallVector<Type> argTypes(llvm::map_range(
      func.getArguments(), [](BlockArgument a) { return a.getType(); }));
  func.setType(rewriter.getFunctionType(argTypes, /*results=*/{}));

  // Original result index j = outMap(l), new result index r = rootMap(l).
  return rootMap.compose(inversePermutation(outMap));
}

class AMDAIESplitOutputTransposeDispatchesPass
    : public impl::AMDAIESplitOutputTransposeDispatchesBase<
          AMDAIESplitOutputTransposeDispatchesPass> {
 public:
  void runOnOperation() override;
};

void AMDAIESplitOutputTransposeDispatchesPass::runOnOperation() {
  ModuleOp module = getOperation();
  IRRewriter rewriter(module.getContext());
  IREE::HAL::DeviceAffinityAttr hostAffinity = getHostAffinity(module);
  if (!hostAffinity) return;  // the transpose needs a host to run on
  int counter = firstFreeHelperIndex(module);

  // The callers of each executable func, which all get the relayout once
  // the executable is rewritten.
  llvm::MapVector<Operation *, SmallVector<IREE::Flow::DispatchOp>> callers;
  DenseSet<Operation *> onNpu;
  module.walk([&](IREE::Flow::DispatchOp dispatch) {
    func::FuncOp func = getDispatchFunc(dispatch, module);
    if (!func) return;
    callers[func.getOperation()].push_back(dispatch);
    if (getDispatchTarget(dispatch, module)) onNpu.insert(func.getOperation());
  });

  for (auto &[funcOp, dispatches] : callers) {
    if (!onNpu.contains(funcOp)) continue;
    auto func = cast<func::FuncOp>(funcOp);
    std::optional<TransposedOutput> t = matchTransposedOutput(func);
    if (!t) continue;
    // Each caller's one result must be a plain (untied, static) tensor.
    if (!llvm::all_of(dispatches, [](IREE::Flow::DispatchOp d) {
          return d->getNumResults() == 1 && !d.getTiedResultOperand(
                                                d->getResult(0)) &&
                 cast<RankedTensorType>(d->getResult(0).getType())
                     .hasStaticShape();
        }))
      continue;

    AffineMap srcMap = untransposeOutput(rewriter, func, *t);
    auto newType = cast<RankedTensorType>(t->epilogue->getResult(0).getType());
    for (IREE::Flow::DispatchOp dispatch : dispatches) {
      Value result = dispatch->getResult(0);
      auto oldType = cast<RankedTensorType>(result.getType());
      result.setType(newType);
      rewriter.setInsertionPointAfter(dispatch);
      Value relaid = createRelayoutDispatch(rewriter, module, result,
                                            oldType.getShape(), srcMap,
                                            hostAffinity, counter);
      result.replaceAllUsesExcept(relaid, relaid.getDefiningOp());
    }
  }
}

}  // namespace

std::unique_ptr<Pass> createAMDAIESplitOutputTransposeDispatchesPass() {
  return std::make_unique<AMDAIESplitOutputTransposeDispatchesPass>();
}

}  // namespace mlir::iree_compiler::AMDAIE
