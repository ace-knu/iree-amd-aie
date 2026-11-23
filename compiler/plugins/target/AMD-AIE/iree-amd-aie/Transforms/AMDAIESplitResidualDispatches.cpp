// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Moves the residual add fused into an NPU contraction or conv dispatch out to
// a host dispatch, at the Flow dispatch boundary and ahead of the passes that
// rewrite those dispatches further (AMDAIENormalizeConvDispatches,
// AMDAIEFoldBiasIntoContractionDispatches, AMDAIEChunkConvDispatches,
// AMDAIEPadContractionDispatches).
//
// A residual block (`Conv -> Add(skip) -> Relu`) reaches the NPU dispatch as
// one elementwise consumer that reads the conv result, the bias and a second
// full-size tensor, the skip:
//
//   %conv = linalg.generic ... -> tensor<64x28x28xf32>
//   %out = linalg.generic {maps = [id, (d0, d1, d2) -> (d0), id, id]}
//       ins(%conv, %bias, %skip) {
//     %a = arith.addf %in, %bias      // stays: the bias fold takes it
//     %b = arith.addf %a, %skip       // moves
//     %c = relu(%b)                   // moves (it reads %b)
//   }
//
// The NPU pipelines take an epilogue of the accumulator alone (see
// setRootConfigForConvPipeline): the core writes its tile straight to the
// output, with no DMA for a second input. So the consumer is cut where the
// skip enters: the dispatch keeps the ops that do not depend on a moved input
// and stores the one value they hand to the rest (here %a; the raw conv result
// when nothing is left), and a host dispatch computes the rest from that
// value and the moved inputs (`residual_executable_<i>`).
//
// Moved inputs are those other than the contraction result read through a
// permutation map (one element per output element) and loaded whole from a
// binding: a broadcast bias stays for the bias fold. The cut must cross one
// value, computed from the contraction result. The moved ops may also read
// other inputs of the consumer (IREE may fuse the skip's own bias add here:
// `(mm + bias) + (skip + skip_bias)`); the host dispatch gets those too, an
// inline constant cloned, a binding passed on. The consumer's maps of the
// contraction result and of its output must be the same (the output transpose
// is split off first, by AMDAIESplitOutputTransposeDispatches). Anything else
// stays as it is, and the strategy reports it.

#include "iree-amd-aie/Transforms/AMDAIEDispatchRewriteUtils.h"
#include "iree-amd-aie/Transforms/Passes.h"
#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtTypes.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/IRMapping.h"

#define DEBUG_TYPE "iree-amdaie-split-residual-dispatches"

namespace mlir::iree_compiler::AMDAIE {

namespace {

using IREE::TensorExt::DispatchTensorLoadOp;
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

/// The consumer to split, as described at the top of this file.
struct Residual {
  linalg::GenericOp epilogue;
  OpOperand *root = nullptr;  // the contraction result
  // The consumer inputs the host dispatch reads: the residual inputs, then
  // the other inputs the moved ops read. `hostSources[i]` is what provides
  // `hostInputs[i]` in the dispatch: a whole-binding load or a constant.
  SmallVector<OpOperand *> hostInputs;
  SmallVector<Operation *> hostSources;
  DenseSet<Operation *> movedOps;  // payload ops that go to the host
  Value cut;                       // the payload value the host receives
  DispatchTensorStoreOp store;
  BlockArgument outArg;
};

/// Whether `v` (a consumer input) can be read by the host dispatch: returns
/// its whole-binding load (the caller passes the operand on) or its constant
/// (cloned into the host dispatch), else null.
static Operation *getHostSource(Value v) {
  if (DispatchTensorLoadOp load = getFullTensorLoad(v)) return load;
  if (auto cst = v.getDefiningOp<arith::ConstantOp>()) return cst;
  return nullptr;
}

/// Whether dispatch operand `v` is a model constant (a weight or a bias): an
/// `arith.constant` or an immutable `util.global` load, possibly reshaped.
static bool isModelConstant(Value v) {
  while (auto reshape = v.getDefiningOp<IREE::Flow::TensorReshapeOp>())
    v = reshape.getSource();
  if (v.getDefiningOp<arith::ConstantOp>()) return true;
  auto load = v.getDefiningOp<IREE::Util::GlobalLoadOp>();
  return load && load.getIsImmutable();
}

/// `constantArgs`: the bindings every caller fills with a model constant.
/// Such a binding is not a skip, even when it has the output's shape (the
/// [1, N] bias of an FC layer, M = 1): a residual adds an activation.
static std::optional<Residual>
matchResidual(func::FuncOp func, const DenseSet<unsigned> &constantArgs) {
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

  Residual r;
  r.epilogue = epilogue;
  r.store = store;
  r.outArg = outArg;
  for (OpOperand *input : epilogue.getDpsInputOperands()) {
    if (isContractionOrConv(input->get().getDefiningOp())) {
      if (r.root) return std::nullopt;  // two contraction results
      r.root = input;
      continue;
    }
    if (!epilogue.getMatchingIndexingMap(input).isPermutation()) continue;
    DispatchTensorLoadOp load = getFullTensorLoad(input->get());
    if (!load || !load->hasOneUse() || !load.getSource().hasOneUse())
      continue;
    auto binding = dyn_cast<BlockArgument>(load.getSource());
    if (binding && constantArgs.contains(binding.getArgNumber())) continue;
    r.hostInputs.push_back(input);
    r.hostSources.push_back(load);
  }
  if (!r.root || r.hostInputs.empty() || !r.root->get().hasOneUse() ||
      epilogue.getMatchingIndexingMap(r.root) != outMap)
    return std::nullopt;

  // The payload ops that depend on a residual input (in block order, so an
  // op's operands are classified before it).
  Block *body = epilogue.getBody();
  DenseSet<Value> movedValues;
  for (OpOperand *m : r.hostInputs)
    movedValues.insert(epilogue.getMatchingBlockArgument(m));
  for (Operation &op : body->without_terminator()) {
    if (op.getNumRegions() != 0) return std::nullopt;
    if (llvm::any_of(op.getOperands(),
                     [&](Value v) { return movedValues.contains(v); })) {
      r.movedOps.insert(&op);
      for (Value res : op.getResults()) movedValues.insert(res);
    }
  }
  auto yield = cast<linalg::YieldOp>(body->getTerminator());
  if (!movedValues.contains(yield.getOperand(0))) return std::nullopt;

  // The values the moved ops read from outside their own set: constants
  // defined above the consumer, other consumer inputs (passed to the host
  // too), and exactly one value of the kept part that depends on the
  // contraction result.
  BlockArgument rootArg = epilogue.getMatchingBlockArgument(r.root);
  DenseSet<Value> fromRoot = {rootArg};
  for (Operation &op : body->without_terminator()) {
    if (r.movedOps.contains(&op)) continue;
    if (llvm::any_of(op.getOperands(),
                     [&](Value v) { return fromRoot.contains(v); }))
      for (Value res : op.getResults()) fromRoot.insert(res);
  }
  for (Operation &op : body->without_terminator()) {
    if (!r.movedOps.contains(&op)) continue;
    for (Value v : op.getOperands()) {
      if (movedValues.contains(v)) continue;
      if (v.getParentBlock() != body) {
        if (!v.getDefiningOp<arith::ConstantOp>()) return std::nullopt;
        continue;
      }
      if (fromRoot.contains(v)) {
        if (r.cut && r.cut != v) return std::nullopt;  // two cut values
        r.cut = v;
        continue;
      }
      // Another consumer input (a bias of the skip); a value computed from
      // those alone is not taken.
      auto arg = dyn_cast<BlockArgument>(v);
      if (!arg) return std::nullopt;
      OpOperand *input = epilogue.getMatchingOpOperand(arg);
      if (llvm::is_contained(r.hostInputs, input)) continue;
      Operation *source = getHostSource(input->get());
      if (!source) return std::nullopt;
      r.hostInputs.push_back(input);
      r.hostSources.push_back(source);
    }
  }
  if (!r.cut) return std::nullopt;
  return r;
}

/// Creates the host executable (`residual_executable_<i>`): a generic over the
/// consumer's loops reading the cut value (a `cutType` tensor, through the
/// output map) and the host inputs, running the moved payload ops. Its result
/// is the dispatch's original result. Its bindings are the cut value, the
/// host inputs loaded from a binding (in order), and the result. Must run
/// before `keepCutPart`.
static IREE::Flow::ExecutableExportOp createResidualExecutable(
    IRRewriter &rewriter, ModuleOp module, Residual &r,
    RankedTensorType cutType, int &counter) {
  Location loc = r.epilogue.getLoc();
  linalg::GenericOp epilogue = r.epilogue;
  auto dstType = cast<RankedTensorType>(epilogue->getResult(0).getType());
  SmallVector<Type> bindings = {DispatchTensorType::get(
      IREE::TensorExt::TensorAccess::ReadOnly, cutType)};
  for (Operation *source : r.hostSources)
    if (auto load = dyn_cast<DispatchTensorLoadOp>(source))
      bindings.push_back(DispatchTensorType::get(
          IREE::TensorExt::TensorAccess::ReadOnly,
          cast<RankedTensorType>(load.getResult().getType())));
  bindings.push_back(DispatchTensorType::get(
      IREE::TensorExt::TensorAccess::WriteOnly, dstType));
  std::string idx = std::to_string(counter++);

  auto funcOp = func::FuncOp::create(loc, "residual_dispatch_" + idx,
                                     rewriter.getFunctionType(bindings, {}));
  funcOp.setPublic();
  Block *entry = funcOp.addEntryBlock();
  OpBuilder fb = OpBuilder::atBlockBegin(entry);
  auto loadBinding = [&](unsigned i) -> Value {
    auto type = cast<DispatchTensorType>(bindings[i]).asRankedTensorType();
    return DispatchTensorLoadOp::create(fb, loc, type, entry->getArgument(i),
                                        /*sourceDynamicDims=*/ValueRange{});
  };
  SmallVector<Value> inputs = {loadBinding(0)};
  unsigned nextBinding = 1;
  for (Operation *source : r.hostSources)
    inputs.push_back(isa<DispatchTensorLoadOp>(source)
                         ? loadBinding(nextBinding++)
                         : fb.clone(*source)->getResult(0));
  Value empty = tensor::EmptyOp::create(fb, loc, dstType.getShape(),
                                        dstType.getElementType());
  AffineMap outMap =
      epilogue.getMatchingIndexingMap(epilogue.getDpsInitOperand(0));
  SmallVector<AffineMap> maps = {outMap};
  for (OpOperand *input : r.hostInputs)
    maps.push_back(epilogue.getMatchingIndexingMap(input));
  maps.push_back(outMap);

  Block *oldBody = epilogue.getBody();
  auto generic = linalg::GenericOp::create(
      fb, loc, TypeRange{dstType}, inputs, ValueRange{empty}, maps,
      epilogue.getIteratorTypesArray(),
      [&](OpBuilder &b, Location l, ValueRange args) {
        IRMapping mapping;
        mapping.map(r.cut, args[0]);
        for (auto [i, input] : llvm::enumerate(r.hostInputs))
          mapping.map(epilogue.getMatchingBlockArgument(input), args[i + 1]);
        for (Operation &op : oldBody->without_terminator()) {
          if (!r.movedOps.contains(&op)) continue;
          for (Value v : op.getOperands()) {
            if (mapping.contains(v)) continue;
            // a constant from above the consumer
            mapping.map(v, b.clone(*v.getDefiningOp())->getResult(0));
          }
          b.clone(op, mapping);
        }
        Value yielded = oldBody->getTerminator()->getOperand(0);
        linalg::YieldOp::create(b, l, mapping.lookup(yielded));
      });
  DispatchTensorStoreOp::create(fb, loc, generic.getResult(0),
                                entry->getArguments().back(),
                                /*targetDynamicDims=*/ValueRange{});
  func::ReturnOp::create(fb, loc);
  return createExecutable(module, funcOp, "residual_executable_" + idx);
}

/// Rewrites the executable side: the consumer keeps the ops the cut value is
/// computed from and yields it (or goes away when the cut is the contraction
/// result), the output binding and store take the cut value's type, and the
/// loads and bindings nothing reads any more are erased. Returns the erased
/// binding numbers, in increasing order.
static SmallVector<unsigned> keepCutPart(IRRewriter &rewriter,
                                         func::FuncOp func, Residual &r) {
  linalg::GenericOp epilogue = r.epilogue;
  Value rootValue = r.root->get();
  BlockArgument rootArg = epilogue.getMatchingBlockArgument(r.root);
  Type cutElemType = r.cut.getType();
  auto oldType = cast<RankedTensorType>(epilogue->getResult(0).getType());
  auto newType = RankedTensorType::get(oldType.getShape(), cutElemType);

  Value stored;
  if (r.cut == rootArg) {
    stored = rootValue;
  } else {
    // The payload ops the cut value is computed from, and the inputs they
    // read.
    Block *oldBody = epilogue.getBody();
    DenseSet<Operation *> kept;
    DenseSet<Value> needed = {r.cut};
    for (Operation &op : llvm::reverse(oldBody->without_terminator())) {
      if (llvm::none_of(op.getResults(),
                        [&](Value v) { return needed.contains(v); }))
        continue;
      kept.insert(&op);
      for (Value v : op.getOperands()) needed.insert(v);
    }
    SmallVector<OpOperand *> keptInputs;
    for (OpOperand *input : epilogue.getDpsInputOperands())
      if (input == r.root ||
          needed.contains(epilogue.getMatchingBlockArgument(input)))
        keptInputs.push_back(input);
    SmallVector<Value> inputs;
    SmallVector<AffineMap> maps;
    for (OpOperand *input : keptInputs) {
      inputs.push_back(input->get());
      maps.push_back(epilogue.getMatchingIndexingMap(input));
    }
    maps.push_back(
        epilogue.getMatchingIndexingMap(epilogue.getDpsInitOperand(0)));
    rewriter.setInsertionPoint(epilogue);
    Value empty = tensor::EmptyOp::create(rewriter, epilogue.getLoc(),
                                          newType.getShape(), cutElemType);
    auto keptOp = linalg::GenericOp::create(
        rewriter, epilogue.getLoc(), TypeRange{newType}, inputs,
        ValueRange{empty}, maps, epilogue.getIteratorTypesArray(),
        [&](OpBuilder &b, Location l, ValueRange args) {
          IRMapping mapping;
          for (auto [i, input] : llvm::enumerate(keptInputs))
            mapping.map(epilogue.getMatchingBlockArgument(input), args[i]);
          for (Operation &op : oldBody->without_terminator())
            if (kept.contains(&op)) b.clone(op, mapping);
          linalg::YieldOp::create(b, l, mapping.lookup(r.cut));
        });
    stored = keptOp.getResult(0);
  }

  auto dtt = cast<DispatchTensorType>(r.outArg.getType());
  r.outArg.setType(DispatchTensorType::get(dtt.getAccess(), newType));
  // The function type follows the binding (the cut value's element type can
  // differ from the output's, e.g. f32 before a trailing truncf to bf16).
  SmallVector<Type> argTypes(llvm::map_range(
      func.getArguments(), [](BlockArgument a) { return a.getType(); }));
  func.setType(rewriter.getFunctionType(argTypes, /*results=*/{}));
  rewriter.setInsertionPoint(r.store);
  DispatchTensorStoreOp::create(rewriter, r.store.getLoc(), stored, r.outArg,
                                /*targetDynamicDims=*/ValueRange{});
  rewriter.eraseOp(r.store);
  Operation *oldEmpty = epilogue.getDpsInitOperand(0)->get().getDefiningOp();
  rewriter.eraseOp(epilogue);
  if (oldEmpty->use_empty()) rewriter.eraseOp(oldEmpty);

  SmallVector<unsigned> erased;
  for (Operation *source : r.hostSources) {
    if (!source->use_empty()) continue;
    if (auto load = dyn_cast<DispatchTensorLoadOp>(source)) {
      auto arg = cast<BlockArgument>(load.getSource());
      rewriter.eraseOp(load);
      if (arg.use_empty()) erased.push_back(arg.getArgNumber());
    } else {
      rewriter.eraseOp(source);
    }
  }
  llvm::sort(erased);
  for (unsigned argNo : llvm::reverse(erased))
    (void)func.eraseArgument(argNo);
  return erased;
}

class AMDAIESplitResidualDispatchesPass
    : public impl::AMDAIESplitResidualDispatchesBase<
          AMDAIESplitResidualDispatchesPass> {
 public:
  void runOnOperation() override;
};

void AMDAIESplitResidualDispatchesPass::runOnOperation() {
  ModuleOp module = getOperation();
  IRRewriter rewriter(module.getContext());
  IREE::HAL::DeviceAffinityAttr hostAffinity = getHostAffinity(module);
  if (!hostAffinity) return;  // the residual add needs a host to run on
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
    DenseSet<unsigned> constantArgs;
    for (unsigned i = 0, e = func.getNumArguments(); i < e; ++i)
      if (llvm::all_of(dispatches, [&](IREE::Flow::DispatchOp d) {
            return i < d.getArguments().size() &&
                   isModelConstant(d.getArguments()[i]);
          }))
        constantArgs.insert(i);
    std::optional<Residual> r = matchResidual(func, constantArgs);
    if (!r) continue;
    // Each caller has one plain (untied, static) result, so binding i is
    // argument i and erasing operands shifts no tie.
    unsigned numOperands = func.getNumArguments() - 1;
    if (!llvm::all_of(dispatches, [&](IREE::Flow::DispatchOp d) {
          return d->getNumResults() == 1 &&
                 !d.getTiedResultOperand(d->getResult(0)) &&
                 cast<RankedTensorType>(d->getResult(0).getType())
                     .hasStaticShape() &&
                 d.getArguments().size() == numOperands;
        }))
      continue;
    // The operands that feed the host dispatch's bindings.
    SmallVector<unsigned> passedArgNos;
    for (Operation *source : r->hostSources)
      if (auto load = dyn_cast<DispatchTensorLoadOp>(source))
        passedArgNos.push_back(
            cast<BlockArgument>(load.getSource()).getArgNumber());

    auto outType = cast<RankedTensorType>(r->epilogue->getResult(0).getType());
    auto newType = RankedTensorType::get(outType.getShape(), r->cut.getType());
    IREE::Flow::ExecutableExportOp exportOp =
        createResidualExecutable(rewriter, module, *r, newType, counter);
    SmallVector<unsigned> erased = keepCutPart(rewriter, func, *r);
    for (IREE::Flow::DispatchOp dispatch : dispatches) {
      SmallVector<Value> args;
      Value result = dispatch->getResult(0);
      args.push_back(result);
      for (unsigned argNo : passedArgNos)
        args.push_back(dispatch.getArguments()[argNo]);
      for (unsigned argNo : llvm::reverse(erased))
        dispatch.getArgumentsMutable().erase(argNo);
      result.setType(newType);
      rewriter.setInsertionPointAfter(dispatch);
      auto host = IREE::Flow::DispatchOp::create(
          rewriter, dispatch.getLoc(), exportOp, /*workload=*/ValueRange{},
          TypeRange{outType}, /*result_dims=*/ValueRange{}, args,
          /*argument_dims=*/ValueRange{}, /*tied_operands=*/ArrayAttr{});
      host->setAttr("stream.affinity", hostAffinity);
      result.replaceAllUsesExcept(host.getResult(0), host);
    }
  }
}

}  // namespace

std::unique_ptr<Pass> createAMDAIESplitResidualDispatchesPass() {
  return std::make_unique<AMDAIESplitResidualDispatchesPass>();
}

}  // namespace mlir::iree_compiler::AMDAIE
