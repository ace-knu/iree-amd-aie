// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Gives a 1-D vector-matrix product on the NPU its unit M dim back, at the
// Flow dispatch boundary and ahead of the passes that rewrite contraction
// dispatches further (AMDAIEFoldBiasIntoContractionDispatches,
// AMDAIEPadContractionDispatches), so it reaches the GEMV pipeline as the
// [1, K] x [N, K] matmul an M == 1 Gemm is.
//
// IREE folds every unit dim of a contraction away. A conv whose output is 1x1
// and whose window covers its whole input (`pads = "valid"`, KH x KW = H x W)
// is a dot product per output channel over the flattened input, and with a
// batch of one it arrives as
//
//   %y = linalg.generic {maps = [(d0, d1) -> (d1),        // x [K]
//                                (d0, d1) -> (d0, d1),    // W [N, K]
//                                (d0, d1) -> (d0)],       // y [N]
//                        iterators = [parallel, reduction]}
//   %out = linalg.generic {bias add, ReLU: [N] -> [N]}
//   store %out -> tensor<N>
//
// which no NPU pipeline takes (they want 2-D operands). The executable is
// rewritten with M put back as loop 0: the vector binding becomes [1, K], the
// product a 3-loop matmul (vector first, as `getMatmulLoops` wants; a named
// `linalg.matmul` when its payload is a plain one), the elementwise ops after it [1, N] (their other operands, as the
// bias, read through the same maps with M ignored), and the output binding
// [1, N]. The callers reshape their vector operand and result (metadata only,
// `flow.tensor.reshape`). Only the IR changes; no data moves.
//
// Only a product whose vector comes from a full load of its own binding, and
// whose result reaches the dispatch's one full store through elementwise ops
// only, is rewritten.

#include "iree-amd-aie/Transforms/AMDAIEDispatchRewriteUtils.h"
#include "iree-amd-aie/Transforms/Passes.h"
#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtTypes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/IRMapping.h"

#define DEBUG_TYPE "iree-amdaie-expand-vecmat-dispatches"

namespace mlir::iree_compiler::AMDAIE {

namespace {

using IREE::TensorExt::DispatchTensorLoadOp;
using IREE::TensorExt::DispatchTensorStoreOp;
using IREE::TensorExt::DispatchTensorType;

/// The 1-D vector-matrix product of a dispatch, as described at the top of
/// this file.
struct Vecmat {
  linalg::GenericOp product;
  unsigned vecInput;  // index of the [K] input (the other one is [N, K])
  DispatchTensorLoadOp vecLoad;
  BlockArgument vecArg;
  SmallVector<linalg::GenericOp> epilogue;  // product -> ... -> store
  DispatchTensorStoreOp store;
  BlockArgument outArg;
};

static bool multiplies(linalg::GenericOp op) {
  bool found = false;
  op->walk([&](Operation *inner) {
    if (isa<arith::MulFOp, arith::MulIOp>(inner)) found = true;
  });
  return found;
}

/// An elementwise generic over one 1-D loop with a single init that it does
/// not read, `value` one of its inputs read through the identity.
static bool isRank1EpilogueOf(linalg::GenericOp op, Value value) {
  if (!linalg::isElementwise(op) || op.getNumLoops() != 1 ||
      op.getNumDpsInits() != 1 ||
      op.payloadUsesValueFromOperand(op.getDpsInitOperand(0)) ||
      !op.getDpsInits()[0].getDefiningOp<tensor::EmptyOp>())
    return false;
  for (OpOperand *input : op.getDpsInputOperands())
    if (input->get() == value && op.getMatchingIndexingMap(input).isIdentity())
      return true;
  return false;
}

static std::optional<Vecmat> matchVecmat(func::FuncOp func) {
  SmallVector<DispatchTensorStoreOp> stores;
  func.walk([&](DispatchTensorStoreOp s) { stores.push_back(s); });
  if (stores.size() != 1) return std::nullopt;
  DispatchTensorStoreOp store = stores.front();
  auto outArg = dyn_cast<BlockArgument>(store.getTarget());
  auto valueType = dyn_cast<RankedTensorType>(store.getValue().getType());
  if (!outArg || !valueType || valueType.getRank() != 1 ||
      !valueType.hasStaticShape() ||
      valueType.getShape() !=
          cast<DispatchTensorType>(outArg.getType())
              .asRankedTensorType()
              .getShape() ||
      store.getStaticOffsets()[0] != 0 || store.getStaticStrides()[0] != 1)
    return std::nullopt;

  // Walk back from the store through elementwise ops to the product.
  SmallVector<linalg::GenericOp> epilogue;
  Value v = store.getValue();
  linalg::GenericOp product;
  while (auto op = v.getDefiningOp<linalg::GenericOp>()) {
    if (!v.hasOneUse()) return std::nullopt;
    if (op.getNumReductionLoops() == 1) {
      product = op;
      break;
    }
    // The chain continues through the one input that comes from a generic
    // in this func; the others (a bias) are read as they are.
    Value next;
    for (Value input : op.getDpsInputs()) {
      if (!input.getDefiningOp<linalg::GenericOp>()) continue;
      if (next) return std::nullopt;
      next = input;
    }
    if (!next || !isRank1EpilogueOf(op, next)) return std::nullopt;
    epilogue.insert(epilogue.begin(), op);
    v = next;
  }
  if (!product || product.getNumLoops() != 2 ||
      product.getNumDpsInputs() != 2 || product.getNumDpsInits() != 1 ||
      !multiplies(product) ||
      !cast<RankedTensorType>(product->getResult(0).getType())
           .hasStaticShape())
    return std::nullopt;

  MLIRContext *ctx = func.getContext();
  unsigned nDim = product.getIteratorTypesArray()[0] ==
                          utils::IteratorType::parallel
                      ? 0
                      : 1;
  unsigned kDim = 1 - nDim;
  AffineExpr n = getAffineDimExpr(nDim, ctx), k = getAffineDimExpr(kDim, ctx);
  if (product.getMatchingIndexingMap(product.getDpsInitOperand(0)) !=
      AffineMap::get(2, 0, {n}, ctx))
    return std::nullopt;
  std::optional<unsigned> vecInput;
  for (unsigned i = 0; i < 2; ++i) {
    AffineMap map = product.getMatchingIndexingMap(
        product.getDpsInputOperand(i));
    if (map == AffineMap::get(2, 0, {k}, ctx)) {
      vecInput = i;
    } else if (map != AffineMap::get(2, 0, {n, k}, ctx) &&
               map != AffineMap::get(2, 0, {k, n}, ctx)) {
      return std::nullopt;
    }
  }
  if (!vecInput) return std::nullopt;

  Value vec = product.getDpsInputs()[*vecInput];
  DispatchTensorLoadOp vecLoad = getFullTensorLoad(vec);
  if (!vecLoad || !vec.hasOneUse()) return std::nullopt;
  auto vecArg = dyn_cast<BlockArgument>(vecLoad.getSource());
  if (!vecArg || !vecArg.hasOneUse()) return std::nullopt;
  return Vecmat{product, *vecInput, vecLoad, vecArg,
                epilogue, store,   outArg};
}

/// Returns `map` over the loops with M (new loop 0) put in front, with `m`
/// added as its first result when `withM`.
static AffineMap addMLoop(AffineMap map, bool withM) {
  AffineMap shifted = map.shiftDims(1);
  if (!withM) return shifted;
  return shifted.insertResult(getAffineDimExpr(0, map.getContext()), 0);
}

static RankedTensorType withUnitM(Type type) {
  auto t = cast<RankedTensorType>(type);
  SmallVector<int64_t> shape{1};
  llvm::append_range(shape, t.getShape());
  return RankedTensorType::get(shape, t.getElementType());
}

/// Returns a [1, N] init for a [N] `init`: a fresh `tensor.empty`, filled
/// again when `init` was a fill. Null for any other init.
static Value expandInit(IRRewriter &rewriter, Value init) {
  Location loc = init.getLoc();
  auto type = withUnitM(init.getType());
  if (auto fill = init.getDefiningOp<linalg::FillOp>()) {
    if (!fill.getOutputs()[0].getDefiningOp<tensor::EmptyOp>()) return {};
    Value empty = tensor::EmptyOp::create(rewriter, loc, type.getShape(),
                                          type.getElementType());
    return linalg::FillOp::create(rewriter, loc, fill.getInputs(), empty)
        .getResult(0);
  }
  if (init.getDefiningOp<tensor::EmptyOp>())
    return tensor::EmptyOp::create(rewriter, loc, type.getShape(),
                                   type.getElementType());
  return {};
}

/// Erases `init` when nothing reads it any more: a `tensor.empty`, or a
/// fill of one.
static void eraseDeadInit(IRRewriter &rewriter, Value init) {
  Operation *op = init.getDefiningOp();
  if (!op || !op->use_empty()) return;
  if (auto fill = dyn_cast<linalg::FillOp>(op)) {
    Value empty = fill.getOutputs()[0];
    rewriter.eraseOp(fill);
    eraseDeadInit(rewriter, empty);
  } else if (isa<tensor::EmptyOp>(op)) {
    rewriter.eraseOp(op);
  }
}

static void setBindingType(BlockArgument arg, RankedTensorType type) {
  auto dtt = cast<DispatchTensorType>(arg.getType());
  arg.setType(DispatchTensorType::get(dtt.getAccess(), type));
}

/// Rewrites the executable side as described at the top of this file.
/// Returns failure, with nothing changed, when the product's init is not an
/// (optionally filled) `tensor.empty`.
static LogicalResult expandExecutable(IRRewriter &rewriter, func::FuncOp func,
                                      Vecmat &v) {
  linalg::GenericOp product = v.product;
  rewriter.setInsertionPoint(product);
  Value init = expandInit(rewriter, product.getDpsInits()[0]);
  if (!init) return failure();

  // The vector binding and its load become [1, K].
  auto vecType = withUnitM(v.vecLoad.getType());
  setBindingType(v.vecArg, vecType);
  rewriter.setInsertionPoint(v.vecLoad);
  Value vec = DispatchTensorLoadOp::create(rewriter, v.vecLoad.getLoc(),
                                           vecType, v.vecArg,
                                           /*sourceDims=*/ValueRange{});

  // The product, vector first, over (m, n, k) in the old loops' order.
  unsigned matInput = 1 - v.vecInput;
  SmallVector<AffineMap> maps = product.getIndexingMapsArray();
  SmallVector<utils::IteratorType> iterators{utils::IteratorType::parallel};
  llvm::append_range(iterators, product.getIteratorTypesArray());
  Block *body = product.getBlock();
  rewriter.setInsertionPoint(product);
  auto newProduct = linalg::GenericOp::create(
      rewriter, product.getLoc(), TypeRange{init.getType()},
      ValueRange{vec, product.getDpsInputs()[matInput]}, ValueRange{init},
      ArrayRef<AffineMap>{addMLoop(maps[v.vecInput], /*withM=*/true),
                          addMLoop(maps[matInput], /*withM=*/false),
                          addMLoop(maps[2], /*withM=*/true)},
      iterators, [&](OpBuilder &b, Location loc, ValueRange args) {
        IRMapping mapping;
        mapping.map(body->getArgument(v.vecInput), args[0]);
        mapping.map(body->getArgument(matInput), args[1]);
        mapping.map(body->getArgument(2), args[2]);
        for (Operation &inner : body->getOperations()) {
          Operation *cloned = b.clone(inner, mapping);
          // The matmul body matcher wants the LHS factor first.
          if (v.vecInput == 1 && isa<arith::MulFOp, arith::MulIOp>(cloned))
            cloned->setOperands({cloned->getOperand(1), cloned->getOperand(0)});
        }
      });

  // As the named `linalg.matmul` an M == 1 Gemm is, when the payload is a
  // plain one (casts of the inputs, a product, its sum): the GEMV pipeline's
  // matvec ukernel matches that op.
  Operation *newProductOp = newProduct;
  if (FailureOr<linalg::LinalgOp> named =
          linalg::specializeGenericOp(rewriter, newProduct);
      succeeded(named))
    newProductOp = *named;

  // Each elementwise op after it: one more parallel loop in front, which the
  // chain value and the init read and every other operand ignores.
  Value prev = product->getResult(0), next = newProductOp->getResult(0);
  SmallVector<Operation *> dead{product};
  for (linalg::GenericOp op : v.epilogue) {
    rewriter.setInsertionPoint(op);
    SmallVector<Value> inputs;
    SmallVector<AffineMap> newMaps;
    for (OpOperand *input : op.getDpsInputOperands()) {
      bool isChain = input->get() == prev;
      inputs.push_back(isChain ? next : input->get());
      newMaps.push_back(addMLoop(op.getMatchingIndexingMap(input), isChain));
    }
    Value newInit = expandInit(rewriter, op.getDpsInits()[0]);
    newMaps.push_back(
        addMLoop(op.getMatchingIndexingMap(op.getDpsInitOperand(0)), true));
    SmallVector<utils::IteratorType> opIterators(
        2, utils::IteratorType::parallel);
    auto newOp = linalg::GenericOp::create(
        rewriter, op.getLoc(), TypeRange{newInit.getType()}, inputs,
        ValueRange{newInit}, newMaps, opIterators);
    rewriter.inlineRegionBefore(op.getRegion(), newOp.getRegion(),
                                newOp.getRegion().begin());
    prev = op->getResult(0);
    next = newOp->getResult(0);
    dead.push_back(op);
  }

  // The output binding and its store become [1, N].
  setBindingType(v.outArg, cast<RankedTensorType>(next.getType()));
  rewriter.setInsertionPoint(v.store);
  DispatchTensorStoreOp::create(rewriter, v.store.getLoc(), next, v.outArg,
                                /*targetDynamicDims=*/ValueRange{});
  rewriter.eraseOp(v.store);
  for (Operation *op : llvm::reverse(dead)) {
    SmallVector<Value> inits(cast<linalg::GenericOp>(op).getDpsInits());
    rewriter.eraseOp(op);
    for (Value i : inits) eraseDeadInit(rewriter, i);
  }
  rewriter.eraseOp(v.vecLoad);

  SmallVector<Type> argTypes(llvm::map_range(
      func.getArguments(), [](BlockArgument a) { return a.getType(); }));
  func.setType(rewriter.getFunctionType(argTypes, /*results=*/{}));
  return success();
}

class AMDAIEExpandVecmatDispatchesPass
    : public impl::AMDAIEExpandVecmatDispatchesBase<
          AMDAIEExpandVecmatDispatchesPass> {
 public:
  void runOnOperation() override;
};

void AMDAIEExpandVecmatDispatchesPass::runOnOperation() {
  ModuleOp module = getOperation();
  IRRewriter rewriter(module.getContext());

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
    std::optional<Vecmat> v = matchVecmat(func);
    if (!v) continue;
    // Bindings are the dispatch's tensor operands then its results, so the
    // vector binding is operand `vecArg`'s index and the output binding is
    // the one result. Each caller's must be plain (untied, static) tensors.
    unsigned vecIndex = v->vecArg.getArgNumber();
    if (!llvm::all_of(dispatches, [&](IREE::Flow::DispatchOp d) {
          return d->getNumResults() == 1 &&
                 !d.getTiedResultOperand(d->getResult(0)) &&
                 d.getArguments().size() > vecIndex &&
                 d.getArgumentDims().empty() && d.getResultDims().empty() &&
                 v->outArg.getArgNumber() == d.getArguments().size();
        }))
      continue;
    if (failed(expandExecutable(rewriter, func, *v))) continue;

    for (IREE::Flow::DispatchOp dispatch : dispatches) {
      Location loc = dispatch.getLoc();
      rewriter.setInsertionPoint(dispatch);
      OpOperand &vecOperand = dispatch.getArgumentsMutable()[vecIndex];
      Value vec = IREE::Flow::TensorReshapeOp::create(
          rewriter, loc, withUnitM(vecOperand.get().getType()),
          vecOperand.get(), /*source_dims=*/ValueRange{},
          /*result_dims=*/ValueRange{});
      vecOperand.set(vec);

      Value result = dispatch->getResult(0);
      Type oldType = result.getType();
      result.setType(withUnitM(oldType));
      rewriter.setInsertionPointAfter(dispatch);
      auto back = IREE::Flow::TensorReshapeOp::create(
          rewriter, loc, oldType, result, /*source_dims=*/ValueRange{},
          /*result_dims=*/ValueRange{});
      result.replaceAllUsesExcept(back, back);
    }
  }
}

}  // namespace

std::unique_ptr<Pass> createAMDAIEExpandVecmatDispatchesPass() {
  return std::make_unique<AMDAIEExpandVecmatDispatchesPass>();
}

}  // namespace mlir::iree_compiler::AMDAIE
