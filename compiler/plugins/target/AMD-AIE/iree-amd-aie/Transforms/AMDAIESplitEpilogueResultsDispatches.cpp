// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Moves the extra results of an NPU contraction or conv dispatch's epilogue
// out to host dispatches, at the Flow dispatch boundary and ahead of the
// passes that rewrite those dispatches further
// (AMDAIESplitOutputTransposeDispatches, AMDAIESplitResidualDispatches and
// the rest).
//
// When a conv's activation is read by two consumers that want it in different
// element types (a ResNet block input, read by the next 3x3 conv through an
// f32 pad and by the 1x1 projection directly in bf16), IREE gives the conv's
// epilogue one result per type and the dispatch stores both:
//
//   %out:2 = linalg.generic ins(%conv) outs(%e0, %e1) {
//     %a = arith.addf %in, %bias
//     %r = relu(%a)
//     %t = arith.truncf %r : f32 to bf16
//     linalg.yield %r, %t
//   }
//   store %out#0 -> binding 2 ; store %out#1 -> binding 3
//
// The NPU pipelines write one output, the accumulator tile through a unary
// epilogue. So the dispatch keeps one result, the one every other result is
// computed from (here %r), and stores only it; a host dispatch per other
// result recomputes that result from it (`results_executable_<i>`: here the
// truncf). The callers get a new dispatch op with the one result.
//
// The other results may be computed from the kept one only (and constants):
// a result that reads the conv or an input on its own is left as it is, and
// the strategy reports it. The epilogue must be elementwise, read the
// contraction result, write each result to one full store and not read its
// inits.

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
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define DEBUG_TYPE "iree-amdaie-split-epilogue-results-dispatches"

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

/// Whether `store` writes the whole of its binding.
static bool isFullStore(DispatchTensorStoreOp store) {
  auto arg = dyn_cast<BlockArgument>(store.getTarget());
  auto valueType = dyn_cast<RankedTensorType>(store.getValue().getType());
  if (!arg || !valueType || !valueType.hasStaticShape()) return false;
  auto dtt = cast<DispatchTensorType>(arg.getType());
  return valueType.getShape() == dtt.asRankedTensorType().getShape() &&
         llvm::all_of(store.getStaticOffsets(),
                      [](int64_t o) { return o == 0; }) &&
         llvm::all_of(store.getStaticStrides(),
                      [](int64_t s) { return s == 1; });
}

/// The payload ops `v` is computed from, stopping at `stop`, in block order.
/// Fails if they read a block argument other than `stop`, or a value from
/// above the payload that is not a constant.
static FailureOr<SmallVector<Operation *>> sliceFrom(Block *body, Value v,
                                                     Value stop) {
  DenseSet<Value> needed = {v};
  SmallVector<Operation *> slice;
  for (Operation &op : llvm::reverse(body->without_terminator())) {
    if (llvm::none_of(op.getResults(),
                      [&](Value r) { return needed.contains(r); }))
      continue;
    if (op.getNumRegions() != 0) return failure();
    slice.push_back(&op);
    for (Value operand : op.getOperands()) {
      if (operand == stop) continue;
      if (isa<BlockArgument>(operand) && operand.getParentBlock() == body)
        return failure();
      if (operand.getParentBlock() != body) {
        if (!operand.getDefiningOp<arith::ConstantOp>()) return failure();
        continue;
      }
      needed.insert(operand);
    }
  }
  // `v` itself must be reached from `stop` (or be it).
  if (v != stop && slice.empty()) return failure();
  std::reverse(slice.begin(), slice.end());
  return slice;
}

/// The epilogue to split, as described at the top of this file.
struct MultiResult {
  linalg::GenericOp epilogue;
  unsigned kept;                              // the result the NPU stores
  SmallVector<DispatchTensorStoreOp> stores;  // per result
  // per other result: the ops computing it from the kept yielded value
  DenseMap<unsigned, SmallVector<Operation *>> slices;
};

static std::optional<MultiResult> matchMultiResult(func::FuncOp func) {
  SmallVector<DispatchTensorStoreOp> stores;
  func.walk([&](DispatchTensorStoreOp s) { stores.push_back(s); });
  if (stores.size() < 2) return std::nullopt;
  auto epilogue =
      stores.front().getValue().getDefiningOp<linalg::GenericOp>();
  if (!epilogue || !linalg::isElementwise(epilogue) ||
      epilogue.getNumDpsInits() != stores.size())
    return std::nullopt;
  MultiResult m;
  m.epilogue = epilogue;
  m.kept = 0;
  m.stores.resize(stores.size());
  for (DispatchTensorStoreOp store : stores) {
    auto result = dyn_cast<OpResult>(store.getValue());
    if (!result || result.getOwner() != epilogue || !result.hasOneUse() ||
        !isFullStore(store) || m.stores[result.getResultNumber()])
      return std::nullopt;
    m.stores[result.getResultNumber()] = store;
  }
  for (OpOperand &init : epilogue.getDpsInitsMutable())
    if (epilogue.payloadUsesValueFromOperand(&init) ||
        !init.get().getDefiningOp<tensor::EmptyOp>())
      return std::nullopt;
  if (llvm::none_of(epilogue.getDpsInputOperands(), [](OpOperand *input) {
        return isContractionOrConv(input->get().getDefiningOp());
      }))
    return std::nullopt;

  // The first result every other one is computed from alone.
  Block *body = epilogue.getBody();
  auto yield = cast<linalg::YieldOp>(body->getTerminator());
  for (unsigned k = 0, e = yield.getNumOperands(); k < e; ++k) {
    m.kept = k;
    m.slices.clear();
    bool ok = true;
    for (unsigned j = 0; j < e && ok; ++j) {
      if (j == k) continue;
      FailureOr<SmallVector<Operation *>> slice =
          sliceFrom(body, yield.getOperand(j), yield.getOperand(k));
      if (failed(slice)) ok = false;
      else m.slices[j] = std::move(*slice);
    }
    if (ok) return m;
  }
  return std::nullopt;
}

/// Creates the host executable (`results_executable_<i>`) computing result
/// `j` from the kept result: a generic over the epilogue's loops reading the
/// kept result through its output map and writing result `j` through its own.
static IREE::Flow::ExecutableExportOp createResultExecutable(
    IRRewriter &rewriter, ModuleOp module, const MultiResult &m, unsigned j,
    int &counter) {
  linalg::GenericOp epilogue = m.epilogue;
  Location loc = epilogue.getLoc();
  auto srcType =
      cast<RankedTensorType>(epilogue->getResult(m.kept).getType());
  auto dstType = cast<RankedTensorType>(epilogue->getResult(j).getType());
  SmallVector<Type> bindings = {
      DispatchTensorType::get(IREE::TensorExt::TensorAccess::ReadOnly,
                              srcType),
      DispatchTensorType::get(IREE::TensorExt::TensorAccess::WriteOnly,
                              dstType)};
  std::string idx = std::to_string(counter++);
  auto funcOp = func::FuncOp::create(loc, "results_dispatch_" + idx,
                                     rewriter.getFunctionType(bindings, {}));
  funcOp.setPublic();
  Block *entry = funcOp.addEntryBlock();
  OpBuilder fb = OpBuilder::atBlockBegin(entry);
  Value src = IREE::TensorExt::DispatchTensorLoadOp::create(
      fb, loc, srcType, entry->getArgument(0),
      /*sourceDynamicDims=*/ValueRange{});
  Value empty = tensor::EmptyOp::create(fb, loc, dstType.getShape(),
                                        dstType.getElementType());
  SmallVector<AffineMap> maps = {
      epilogue.getMatchingIndexingMap(epilogue.getDpsInitOperand(m.kept)),
      epilogue.getMatchingIndexingMap(epilogue.getDpsInitOperand(j))};
  Block *oldBody = epilogue.getBody();
  Value keptValue = oldBody->getTerminator()->getOperand(m.kept);
  Value resultValue = oldBody->getTerminator()->getOperand(j);
  const SmallVector<Operation *> &slice = m.slices.at(j);
  auto generic = linalg::GenericOp::create(
      fb, loc, TypeRange{dstType}, ValueRange{src}, ValueRange{empty}, maps,
      epilogue.getIteratorTypesArray(),
      [&](OpBuilder &b, Location l, ValueRange args) {
        IRMapping mapping;
        mapping.map(keptValue, args[0]);
        for (Operation *op : slice) {
          for (Value v : op->getOperands()) {
            if (mapping.contains(v) || v.getParentBlock() == oldBody)
              continue;
            // a constant from above the epilogue
            mapping.map(v, b.clone(*v.getDefiningOp())->getResult(0));
          }
          b.clone(*op, mapping);
        }
        linalg::YieldOp::create(b, l, mapping.lookupOrDefault(resultValue));
      });
  IREE::TensorExt::DispatchTensorStoreOp::create(
      fb, loc, generic.getResult(0), entry->getArgument(1),
      /*targetDynamicDims=*/ValueRange{});
  func::ReturnOp::create(fb, loc);
  return createExecutable(module, funcOp, "results_executable_" + idx);
}

/// Rewrites the executable side: an epilogue with the kept result only (the
/// same inputs and payload, the other yields dropped), its store, and the
/// other results' stores and bindings erased.
static void keepOneResult(IRRewriter &rewriter, func::FuncOp func,
                          MultiResult &m) {
  linalg::GenericOp epilogue = m.epilogue;
  OpOperand *keptInit = epilogue.getDpsInitOperand(m.kept);
  SmallVector<Value> inputs = epilogue.getDpsInputs();
  SmallVector<AffineMap> maps;
  for (OpOperand *input : epilogue.getDpsInputOperands())
    maps.push_back(epilogue.getMatchingIndexingMap(input));
  maps.push_back(epilogue.getMatchingIndexingMap(keptInit));
  Type keptType = epilogue->getResult(m.kept).getType();

  rewriter.setInsertionPoint(epilogue);
  Block *oldBody = epilogue.getBody();
  auto kept = linalg::GenericOp::create(
      rewriter, epilogue.getLoc(), TypeRange{keptType}, inputs,
      ValueRange{keptInit->get()}, maps, epilogue.getIteratorTypesArray(),
      [&](OpBuilder &b, Location l, ValueRange args) {
        IRMapping mapping;
        for (auto [i, input] : llvm::enumerate(epilogue.getDpsInputOperands()))
          mapping.map(epilogue.getMatchingBlockArgument(input), args[i]);
        for (Operation &op : oldBody->without_terminator())
          b.clone(op, mapping);
        linalg::YieldOp::create(
            b, l,
            mapping.lookupOrDefault(
                oldBody->getTerminator()->getOperand(m.kept)));
      });
  // Ops only the dropped results read stay as dead payload ops; drop them.
  Block *newBody = kept.getBody();
  SmallVector<Operation *> payload;
  for (Operation &op : newBody->without_terminator()) payload.push_back(&op);
  for (Operation *op : llvm::reverse(payload))
    if (op->use_empty() && isPure(op)) rewriter.eraseOp(op);

  SmallVector<unsigned> erasedArgs;
  for (auto [j, store] : llvm::enumerate(m.stores)) {
    if (j == m.kept) {
      rewriter.modifyOpInPlace(store, [&] {
        store.getValueMutable().assign(kept.getResult(0));
      });
      continue;
    }
    erasedArgs.push_back(cast<BlockArgument>(store.getTarget()).getArgNumber());
    rewriter.eraseOp(store);
  }
  SmallVector<Operation *> inits;
  for (Value init : epilogue.getDpsInits())
    inits.push_back(init.getDefiningOp());
  rewriter.eraseOp(epilogue);
  for (Operation *init : inits)
    if (init->use_empty()) rewriter.eraseOp(init);
  llvm::sort(erasedArgs);
  for (unsigned argNo : llvm::reverse(erasedArgs))
    (void)func.eraseArgument(argNo);
}

class AMDAIESplitEpilogueResultsDispatchesPass
    : public impl::AMDAIESplitEpilogueResultsDispatchesBase<
          AMDAIESplitEpilogueResultsDispatchesPass> {
 public:
  void runOnOperation() override;
};

void AMDAIESplitEpilogueResultsDispatchesPass::runOnOperation() {
  ModuleOp module = getOperation();
  IRRewriter rewriter(module.getContext());
  IREE::HAL::DeviceAffinityAttr hostAffinity = getHostAffinity(module);
  if (!hostAffinity) return;  // the other results need a host to run on
  int counter = firstFreeHelperIndex(module);

  llvm::MapVector<Operation *, SmallVector<IREE::Flow::DispatchOp>> callers;
  DenseSet<Operation *> onNpu, offNpu;
  module.walk([&](IREE::Flow::DispatchOp dispatch) {
    func::FuncOp func = getDispatchFunc(dispatch, module);
    if (!func) return;
    callers[func.getOperation()].push_back(dispatch);
    (getDispatchTarget(dispatch, module) ? onNpu : offNpu)
        .insert(func.getOperation());
  });

  for (auto &[funcOp, dispatches] : callers) {
    if (!onNpu.contains(funcOp) || offNpu.contains(funcOp)) continue;
    auto func = cast<func::FuncOp>(funcOp);
    std::optional<MultiResult> m = matchMultiResult(func);
    if (!m) continue;
    // Each caller's results are plain (untied, static) tensors, one per
    // store, bound after the operands in result order.
    unsigned numResults = m->stores.size();
    unsigned numOperands = func.getNumArguments() - numResults;
    bool bindingsInOrder = true;
    for (auto [j, store] : llvm::enumerate(m->stores))
      if (cast<BlockArgument>(store.getTarget()).getArgNumber() !=
          numOperands + j)
        bindingsInOrder = false;
    if (!bindingsInOrder ||
        !llvm::all_of(dispatches, [&](IREE::Flow::DispatchOp d) {
          return d->getNumResults() == numResults &&
                 d.getArguments().size() == numOperands &&
                 llvm::all_of(d->getResults(), [&](Value r) {
                   return !d.getTiedResultOperand(r) &&
                          cast<RankedTensorType>(r.getType()).hasStaticShape();
                 });
        }))
      continue;

    SmallVector<std::pair<unsigned, IREE::Flow::ExecutableExportOp>> hosts;
    for (unsigned j = 0; j < numResults; ++j)
      if (j != m->kept)
        hosts.push_back(
            {j, createResultExecutable(rewriter, module, *m, j, counter)});
    keepOneResult(rewriter, func, *m);

    for (IREE::Flow::DispatchOp dispatch : dispatches) {
      rewriter.setInsertionPoint(dispatch);
      Value keptResult = dispatch->getResult(m->kept);
      auto entryPoint = cast<SymbolRefAttr>(dispatch.getEntryPoints()[0]);
      auto single = IREE::Flow::DispatchOp::create(
          rewriter, dispatch.getLoc(), entryPoint, dispatch.getWorkload(),
          TypeRange{keptResult.getType()}, /*resultDims=*/ValueRange{},
          dispatch.getArguments(), dispatch.getArgumentDims(),
          /*tiedOperands=*/ArrayAttr{});
      for (NamedAttribute attr : dispatch->getDiscardableAttrs())
        single->setAttr(attr.getName(), attr.getValue());
      rewriter.replaceAllUsesWith(keptResult, single.getResult(0));
      for (auto [j, exportOp] : hosts) {
        Value old = dispatch->getResult(j);
        auto host = IREE::Flow::DispatchOp::create(
            rewriter, dispatch.getLoc(), exportOp, /*workload=*/ValueRange{},
            TypeRange{old.getType()}, /*result_dims=*/ValueRange{},
            ValueRange{single.getResult(0)}, /*argument_dims=*/ValueRange{},
            /*tied_operands=*/ArrayAttr{});
        host->setAttr("stream.affinity", hostAffinity);
        rewriter.replaceAllUsesWith(old, host.getResult(0));
      }
      rewriter.eraseOp(dispatch);
    }
  }
}

}  // namespace

std::unique_ptr<Pass> createAMDAIESplitEpilogueResultsDispatchesPass() {
  return std::make_unique<AMDAIESplitEpilogueResultsDispatchesPass>();
}

}  // namespace mlir::iree_compiler::AMDAIE
