// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Rewrites the conv of every native conv dispatch of the NPU (`native_conv` in
// the target config) into the form the native conv pipeline takes
// (`getConvDims`), at the Flow dispatch boundary and ahead of the passes that
// rewrite those dispatches further (AMDAIEFoldBiasIntoContractionDispatches,
// AMDAIEChunkConvDispatches). IREE hands the Flow phase a channels-last conv
// in more forms than the pipeline takes (see `Conv2DMatch`):
//   * a unit dim folded away by `FoldUnitExtentDims` gets its loop back, of
//     size 1: a window dim (the kh loop of a 1xK conv, both window loops of a
//     1x1 conv whose spatial dims IREE kept) gives the filter its unit dim; an
//     input channel count of 1 gives the input and the filter theirs; an
//     output row, column or channel count of 1 gives the output (the conv's
//     fill, its elementwise consumer and the store) its unit dim, and an input
//     row or column the window does not move over gives the input its own.
//     The dispatch's input operand and result are reshaped to match (no data
//     moves);
//   * a filter in any other order than FHWC becomes FHWC, the layout the
//     memtile split cuts by output channel (so array rows can take output
//     channel tiles, see `ConvTiling`) and the only one the conv ukernel
//     takes: the HWCF of the channels-last preprocessing, or ONNX's OIHW,
//     which a filter that is not a constant keeps through it;
//   * a named conv becomes a generic.
// A filter that only gains unit dims is reshaped (no data moves). One whose
// dims are permuted is relaid out at compile time when it is a constant, and
// by a host dispatch once per call otherwise, as the chunk pass pads a filter
// that is not a constant. The conv keeps its input, init and consumers.
//
// Nothing between this pass and the lowering strategy folds unit dims again
// (`FoldUnitExtentDims` runs in the global optimization phase only), so the
// size-1 window loops reach the pipeline, whose tiling, chunks and ukernel
// take a 1-tap window like any other.

#include "iree-amd-aie/Transforms/AMDAIEDispatchRewriteUtils.h"
#include "iree-amd-aie/Transforms/Passes.h"
#include "iree-amd-aie/Transforms/Utils/AMDAIEUtils.h"
#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

#define DEBUG_TYPE "iree-amdaie-normalize-conv-dispatches"

namespace mlir::iree_compiler::AMDAIE {

namespace {

using IREE::TensorExt::DispatchTensorLoadOp;

using IREE::TensorExt::DispatchTensorStoreOp;

/// The one conv of a native conv executable that is not yet in the
/// pipeline's form, with its filter read from a full-tensor binding load that
/// nothing else reads.
struct ConvToNormalize {
  linalg::LinalgOp conv;
  Conv2DMatch match;
  DispatchTensorLoadOp filterLoad;
  BlockArgument filterArg;
  /// Set when the input lacks a dim (a unit ic, or a spatial dim whose output
  /// and window loops are both unit): its binding gains the unit dims.
  DispatchTensorLoadOp inLoad;
  BlockArgument inArg;
  /// Set when the output lacks a dim (a unit oh, ow or oc): the conv's fill,
  /// its elementwise consumer (null if none) and the full-tensor store of the
  /// result gain the unit dims.
  linalg::FillOp fill;
  linalg::GenericOp consumer;
  DispatchTensorStoreOp store;
};

/// Returns the full-tensor store of `v` into a binding when that store is the
/// only use of `v`, else null.
static DispatchTensorStoreOp getFullTensorStore(Value v) {
  if (!v.hasOneUse()) return {};
  auto store = dyn_cast<DispatchTensorStoreOp>(*v.getUsers().begin());
  if (!store || store.getValue() != v || !store.isStoreToWholeTarget() ||
      store.getValueType() != store.getTargetType().asRankedTensorType() ||
      !isa<BlockArgument>(store.getTarget()))
    return {};
  return store;
}

static std::optional<ConvToNormalize> getConvToNormalize(func::FuncOp func) {
  SmallVector<std::pair<linalg::LinalgOp, Conv2DMatch>> convs;
  func.walk([&](linalg::LinalgOp op) {
    if (FailureOr<Conv2DMatch> m = matchConv2D(op); succeeded(m))
      convs.push_back({op, *m});
  });
  if (convs.size() != 1) return std::nullopt;
  auto [conv, match] = convs.front();
  if (!conv.hasPureTensorSemantics() ||
      llvm::any_of(conv.getStaticLoopRanges(), ShapedType::isDynamic))
    return std::nullopt;
  // Already in the pipeline's form.
  if (FailureOr<ConvDims> dims = getConvDims(conv);
      isa<linalg::GenericOp>(conv) && succeeded(dims) && dims->filterOcFirst)
    return std::nullopt;
  DispatchTensorLoadOp filterLoad =
      getFullTensorLoad(conv.getDpsInputOperand(1)->get());
  if (!filterLoad || !filterLoad->hasOneUse()) return std::nullopt;
  auto filterArg = dyn_cast<BlockArgument>(filterLoad.getSource());
  if (!filterArg || !filterArg.hasOneUse()) return std::nullopt;
  ConvToNormalize info{conv, match, filterLoad, filterArg};

  // An input without its channel or row dim: a binding nothing else reads.
  if (!match.inIC || !match.inH) {
    info.inLoad = getFullTensorLoad(conv.getDpsInputOperand(0)->get());
    if (!info.inLoad || !info.inLoad->hasOneUse()) return std::nullopt;
    info.inArg = dyn_cast<BlockArgument>(info.inLoad.getSource());
    if (!info.inArg || !info.inArg.hasOneUse()) return std::nullopt;
  }
  // An output without its row, column or channel dim: a fill, then the conv,
  // then optionally one elementwise consumer reading the conv value through
  // the identity and writing a fresh tensor, then a full-tensor store.
  if (!match.oh || !match.ow || !match.oc) {
    info.fill = conv.getDpsInitOperand(0)->get().getDefiningOp<linalg::FillOp>();
    if (!info.fill || !info.fill->hasOneUse()) return std::nullopt;
    Value result = conv->getResult(0);
    if (!result.hasOneUse()) return std::nullopt;
    if (auto consumer =
            dyn_cast<linalg::GenericOp>(*result.getUsers().begin())) {
      if (consumer.getNumDpsInits() != 1 ||
          consumer.getNumLoops() != conv.getNumParallelLoops() ||
          consumer.getNumParallelLoops() != consumer.getNumLoops() ||
          !consumer.getDpsInitOperand(0)->get().getDefiningOp<tensor::EmptyOp>())
        return std::nullopt;
      for (OpOperand *operand : consumer.getDpsInputOperands()) {
        AffineMap map = consumer.getMatchingIndexingMap(operand);
        if (operand->get() == result ? !map.isIdentity()
                                     : !map.isProjectedPermutation())
          return std::nullopt;
      }
      if (!consumer.getMatchingIndexingMap(consumer.getDpsInitOperand(0))
               .isPermutation())
        return std::nullopt;
      info.consumer = consumer;
      result = consumer->getResult(0);
    }
    info.store = getFullTensorStore(result);
    if (!info.store) return std::nullopt;
  }
  return info;
}

/// The filter dims, as roles.
enum FilterRole : unsigned { kOC = 0, kKH = 1, kKW = 2, kIC = 3 };

/// Returns true if `roles` keep the relative order of `layout`.
static bool isSubsequence(ArrayRef<unsigned> roles,
                          ArrayRef<unsigned> layout) {
  const unsigned *it = layout.begin();
  for (unsigned r : roles) {
    it = std::find(it, layout.end(), r);
    if (it == layout.end()) return false;
    ++it;
  }
  return true;
}

/// The output part of `normalizeConv` for an output without its row, column
/// or channel dim: the conv becomes a generic with `maps` and `iterators`
/// writing the full (n, oh, ow, oc) output (unit dims put back) from a fill of
/// the same value; its elementwise consumer, if any, is rebuilt over the full
/// output (its other operands keep their shapes; its own result gets the unit
/// dims, each placed before the first result dim of a later loop); the store
/// and its binding take the result as it now is; and the dispatch result is
/// reshaped back to the type its users read (no data moves). `bounds` are the
/// conv's loop ranges from before its operands changed.
static void restoreOutputUnitDims(RewriterBase &rewriter,
                                  IREE::Flow::DispatchOp dispatch,
                                  ConvToNormalize &info,
                                  ArrayRef<int64_t> bounds, unsigned numPar,
                                  ArrayRef<AffineMap> maps,
                                  ArrayRef<utils::IteratorType> iterators) {
  MLIRContext *ctx = rewriter.getContext();
  linalg::LinalgOp conv = info.conv;
  const Conv2DMatch &m = info.match;
  Location loc = conv.getLoc();
  // The full output's dims, and where each old output dim (= old parallel
  // loop) lands among them.
  SmallVector<std::optional<unsigned>> outRoles = {m.oh, m.ow, m.oc};
  if (m.n) outRoles.insert(outRoles.begin(), m.n);
  SmallVector<int64_t> outShape;
  DenseMap<unsigned, unsigned> newPosOf;
  for (auto [pos, role] : llvm::enumerate(outRoles)) {
    outShape.push_back(role ? bounds[*role] : 1);
    if (role) newPosOf[*role] = pos;
  }
  auto oldOutType = cast<RankedTensorType>(conv->getResult(0).getType());
  auto outType = RankedTensorType::get(outShape, oldOutType.getElementType());

  rewriter.setInsertionPoint(conv);
  Value empty = tensor::EmptyOp::create(rewriter, loc, outShape,
                                        outType.getElementType());
  Value fill = linalg::FillOp::create(rewriter, loc,
                                      ValueRange{info.fill.getInputs()[0]},
                                      ValueRange{empty})
                   .getResult(0);
  auto generic = linalg::GenericOp::create(
      rewriter, loc, TypeRange{outType},
      ValueRange{conv.getDpsInputOperand(0)->get(),
                 conv.getDpsInputOperand(1)->get()},
      ValueRange{fill}, maps, iterators);
  IRMapping mapping;
  conv->getRegion(0).cloneInto(&generic.getRegion(), mapping);
  Value result = generic.getResult(0);

  if (linalg::GenericOp old = info.consumer) {
    // Old consumer loop i is old output dim i.
    SmallVector<AffineExpr> rename;
    for (unsigned i = 0, e = old.getNumLoops(); i < e; ++i)
      rename.push_back(getAffineDimExpr(newPosOf.lookup(i), ctx));
    auto renamed = [&](AffineMap map) {
      return map.replaceDimsAndSymbols(rename, {}, numPar, 0);
    };
    SmallVector<Value> inputs;
    SmallVector<AffineMap> newMaps;
    for (OpOperand *operand : old.getDpsInputOperands()) {
      if (operand->get() == conv->getResult(0)) {
        inputs.push_back(result);
        newMaps.push_back(AffineMap::getMultiDimIdentityMap(numPar, ctx));
      } else {
        inputs.push_back(operand->get());
        newMaps.push_back(renamed(old.getMatchingIndexingMap(operand)));
      }
    }
    // Its result: the old dims in their order, the unit dims inserted.
    SmallVector<AffineExpr> resExprs(
        renamed(old.getMatchingIndexingMap(old.getDpsInitOperand(0)))
            .getResults());
    for (unsigned d = 0; d < numPar; ++d) {
      if (llvm::is_contained(resExprs, getAffineDimExpr(d, ctx))) continue;
      auto it = llvm::find_if(resExprs, [&](AffineExpr e) {
        return cast<AffineDimExpr>(e).getPosition() > d;
      });
      resExprs.insert(it, getAffineDimExpr(d, ctx));
    }
    SmallVector<int64_t> resShape = llvm::map_to_vector(
        resExprs, [&](AffineExpr e) {
          return outShape[cast<AffineDimExpr>(e).getPosition()];
        });
    auto oldResType = cast<RankedTensorType>(old->getResult(0).getType());
    auto resType = RankedTensorType::get(resShape, oldResType.getElementType());
    newMaps.push_back(AffineMap::get(numPar, 0, resExprs, ctx));
    rewriter.setInsertionPoint(old);
    Value resEmpty = tensor::EmptyOp::create(rewriter, loc, resShape,
                                             resType.getElementType());
    auto consumer = linalg::GenericOp::create(
        rewriter, old.getLoc(), TypeRange{resType}, inputs,
        ValueRange{resEmpty}, newMaps,
        SmallVector<utils::IteratorType>(numPar,
                                         utils::IteratorType::parallel));
    IRMapping consumerMapping;
    old.getRegion().cloneInto(&consumer.getRegion(), consumerMapping);
    result = consumer.getResult(0);
  }

  // The store and its binding; the dispatch result reshaped back.
  DispatchTensorStoreOp store = info.store;
  auto outArg = cast<BlockArgument>(store.getTarget());
  auto resultType = cast<RankedTensorType>(result.getType());
  auto dtt = cast<IREE::TensorExt::DispatchTensorType>(outArg.getType());
  outArg.setType(IREE::TensorExt::DispatchTensorType::get(dtt.getAccess(),
                                                          resultType));
  rewriter.setInsertionPoint(store);
  DispatchTensorStoreOp::create(rewriter, store.getLoc(), result, outArg,
                                /*targetDynamicDims=*/ValueRange{});
  Operation *oldConsumer = info.consumer;
  rewriter.eraseOp(store);
  if (oldConsumer) rewriter.eraseOp(oldConsumer);
  rewriter.eraseOp(conv);
  rewriter.eraseOp(info.fill);

  // Bindings after the operands are the untied results, in order.
  unsigned untied = outArg.getArgNumber() - dispatch.getArguments().size();
  OpResult dispatchResult;
  for (OpResult r : dispatch->getResults()) {
    if (dispatch.getTiedResultOperandIndex(r.getResultNumber())) continue;
    if (untied-- == 0) {
      dispatchResult = r;
      break;
    }
  }
  Type oldType = dispatchResult.getType();
  dispatchResult.setType(resultType);
  rewriter.setInsertionPointAfter(dispatch);
  auto back = IREE::Flow::TensorReshapeOp::create(
      rewriter, dispatch.getLoc(), oldType, dispatchResult,
      /*source_dims=*/ValueRange{}, /*result_dims=*/ValueRange{});
  rewriter.replaceAllUsesExcept(dispatchResult, back.getResult(), back);
}

/// Rewrites the conv of `info` into the pipeline's form (see the file
/// comment) and gives dispatch `dispatch` the filter in the matching layout.
/// Fails, changing nothing, when the filter needs a host relayout and there
/// is no host device.
static LogicalResult normalizeConv(
    IRRewriter &rewriter, ModuleOp module, IREE::Flow::DispatchOp dispatch,
    ConvToNormalize &info, IREE::HAL::DeviceAffinityAttr hostAffinity,
    int &counter, SmallVectorImpl<IREE::Util::GlobalOp> &replacedGlobals) {
  MLIRContext *ctx = rewriter.getContext();
  linalg::LinalgOp conv = info.conv;
  const Conv2DMatch &m = info.match;
  Location loc = conv.getLoc();
  SmallVector<int64_t> bounds = conv.getStaticLoopRanges();

  // The filter: its dims as roles, in its order, and the layout it gets, FHWC
  // with the unit window dims put back. Only the unit dims are new when the
  // roles it has already keep the FHWC order.
  auto roleOf = [&](unsigned loop) -> unsigned {
    if (loop == m.oc) return kOC;
    if (loop == m.ic) return kIC;
    return loop == m.kh ? kKH : kKW;
  };
  auto extentOf = [&](std::optional<unsigned> loop) -> int64_t {
    return loop ? bounds[*loop] : 1;
  };
  SmallVector<unsigned> srcRoles =
      llvm::map_to_vector(m.filterLoops, roleOf);
  SmallVector<unsigned> dstRoles = {kOC, kKH, kKW, kIC};
  bool reshapeOnly = isSubsequence(srcRoles, dstRoles);
  int64_t extent[4];
  extent[kOC] = extentOf(m.oc);
  extent[kIC] = extentOf(m.ic);
  extent[kKH] = extentOf(m.kh);
  extent[kKW] = extentOf(m.kw);
  SmallVector<int64_t> dstShape =
      llvm::map_to_vector(dstRoles, [&](unsigned r) { return extent[r]; });
  // Result dims -> filter dims.
  SmallVector<AffineExpr> srcExprs;
  for (unsigned r : srcRoles)
    srcExprs.push_back(
        getAffineDimExpr(llvm::find(dstRoles, r) - dstRoles.begin(), ctx));
  AffineMap srcMap = AffineMap::get(4, 0, srcExprs, ctx);

  // Host: the filter in its new layout.
  unsigned filterArgNo = info.filterArg.getArgNumber();
  Value filter = dispatch.getArguments()[filterArgNo];
  auto filterType = cast<RankedTensorType>(filter.getType());
  auto dstType = RankedTensorType::get(dstShape, filterType.getElementType());
  rewriter.setInsertionPoint(dispatch);
  // Compare roles, not types: an OIHW filter with IC == KH == KW (e.g.
  // 2x3x3x3) has the type of its FHWC form but not its layout.
  if (srcRoles != dstRoles) {
    IREE::Util::GlobalOp filterGlobal;
    DenseElementsAttr attr =
        reshapeOnly ? DenseElementsAttr()
                    : getConstantValue(filter, &filterGlobal);
    DenseElementsAttr relaid =
        attr ? relayoutConstant(attr, dstShape, srcMap) : DenseElementsAttr();
    if (!reshapeOnly && !relaid && !hostAffinity) return failure();
    Value newFilter;
    if (reshapeOnly)
      newFilter = IREE::Flow::TensorReshapeOp::create(
          rewriter, loc, dstType, filter, /*source_dims=*/ValueRange{},
          /*result_dims=*/ValueRange{});
    else if (relaid)
      newFilter = createReplacementConstant(
          rewriter, module, loc,
          "__relaid_constant_" + std::to_string(counter++), relaid,
          filterGlobal, replacedGlobals);
    else
      newFilter = createRelayoutDispatch(rewriter, module, filter, dstShape,
                                         srcMap, hostAffinity, counter);
    dispatch.getArgumentsMutable().slice(filterArgNo, 1).assign(newFilter);
    eraseDeadProducers(rewriter, filter);
  }

  // Input without its channel or row dim: the binding gets them back as unit
  // dims, (n, H, W, IC), and the dispatch operand is reshaped to match (no
  // data moves).
  if (info.inArg) {
    auto inType = cast<RankedTensorType>(info.inLoad.getType());
    SmallVector<int64_t> inShape;
    if (m.n) inShape.push_back(inType.getDimSize(*m.inN));
    for (std::optional<unsigned> pos : {m.inH, m.inW, m.inIC})
      inShape.push_back(pos ? inType.getDimSize(*pos) : 1);
    unsigned inArgNo = info.inArg.getArgNumber();
    Value in = dispatch.getArguments()[inArgNo];
    rewriter.setInsertionPoint(dispatch);
    Value inReshaped = IREE::Flow::TensorReshapeOp::create(
        rewriter, dispatch.getLoc(), RankedTensorType::get(inShape, inType.getElementType()),
        in, /*source_dims=*/ValueRange{}, /*result_dims=*/ValueRange{});
    dispatch.getArgumentsMutable().slice(inArgNo, 1).assign(inReshaped);
    growBinding(rewriter, info.inArg, info.inLoad, inShape);
  }

  // Executable: the filter binding in its new layout, and the conv as a
  // generic over (n, oh, ow, oc, kh, kw, ic).
  growBinding(rewriter, info.filterArg, info.filterLoad, dstShape);
  unsigned numPar = m.n ? 4 : 3;
  unsigned numLoops = numPar + 3;
  unsigned first = numPar - 3;
  AffineExpr dOH = getAffineDimExpr(first, ctx);
  AffineExpr dOW = getAffineDimExpr(first + 1, ctx);
  AffineExpr dRole[4] = {
      getAffineDimExpr(first + 2, ctx), getAffineDimExpr(first + 3, ctx),
      getAffineDimExpr(first + 4, ctx), getAffineDimExpr(first + 5, ctx)};
  SmallVector<AffineExpr> inExprs, outExprs;
  if (m.n) {
    inExprs.push_back(getAffineDimExpr(0, ctx));
    outExprs.push_back(getAffineDimExpr(0, ctx));
  }
  inExprs.append({dOH + dRole[kKH], dOW + dRole[kKW], dRole[kIC]});
  outExprs.append({dOH, dOW, dRole[kOC]});
  SmallVector<AffineExpr> filterExprs =
      llvm::map_to_vector(dstRoles, [&](unsigned r) { return dRole[r]; });
  SmallVector<AffineMap> maps = {AffineMap::get(numLoops, 0, inExprs, ctx),
                                 AffineMap::get(numLoops, 0, filterExprs, ctx),
                                 AffineMap::get(numLoops, 0, outExprs, ctx)};
  SmallVector<utils::IteratorType> iterators(numPar,
                                             utils::IteratorType::parallel);
  iterators.append(3, utils::IteratorType::reduction);
  rewriter.setInsertionPoint(conv);
  if (!info.store) {
    auto generic = linalg::GenericOp::create(
        rewriter, loc, conv->getResultTypes(),
        ValueRange{conv.getDpsInputOperand(0)->get(),
                   conv.getDpsInputOperand(1)->get()},
        conv.getDpsInits(), maps, iterators);
    IRMapping mapping;
    conv->getRegion(0).cloneInto(&generic.getRegion(), mapping);
    rewriter.replaceOp(conv, generic->getResults());
  } else {
    restoreOutputUnitDims(rewriter, dispatch, info, bounds, numPar, maps,
                          iterators);
  }
  auto func = cast<func::FuncOp>(info.filterArg.getOwner()->getParentOp());
  SmallVector<Type> argTypes(llvm::map_range(
      func.getArguments(), [](BlockArgument a) { return a.getType(); }));
  func.setType(rewriter.getFunctionType(argTypes, /*results=*/{}));
  return success();
}

class AMDAIENormalizeConvDispatchesPass
    : public impl::AMDAIENormalizeConvDispatchesBase<
          AMDAIENormalizeConvDispatchesPass> {
 public:
  void runOnOperation() override;
};

void AMDAIENormalizeConvDispatchesPass::runOnOperation() {
  ModuleOp module = getOperation();
  IRRewriter rewriter(module.getContext());

  SmallVector<IREE::Flow::DispatchOp> dispatches;
  DenseMap<Operation *, int> numCallers;
  module.walk([&](IREE::Flow::DispatchOp d) {
    dispatches.push_back(d);
    if (func::FuncOp func = getDispatchFunc(d, module))
      ++numCallers[func.getOperation()];
  });

  IREE::HAL::DeviceAffinityAttr hostAffinity = getHostAffinity(module);
  int counter = firstFreeHelperIndex(module);
  SmallVector<IREE::Util::GlobalOp> replacedGlobals;

  for (IREE::Flow::DispatchOp dispatch : dispatches) {
    IREE::HAL::ExecutableTargetAttr target =
        getDispatchTarget(dispatch, module);
    if (!target || !getConfigNativeConv(target)) continue;
    func::FuncOp func = getDispatchFunc(dispatch, module);
    if (!func) continue;
    std::optional<ConvToNormalize> info = getConvToNormalize(func);
    if (!info) continue;
    // The executable and the filter operand change together.
    if (numCallers[func.getOperation()] != 1) {
      dispatch.emitError(
          "cannot normalize the conv of this NPU native conv dispatch: its "
          "executable has several callers");
      return signalPassFailure();
    }
    if (failed(normalizeConv(rewriter, module, dispatch, *info, hostAffinity,
                             counter, replacedGlobals))) {
      dispatch.emitError(
          "cannot normalize the conv of this NPU native conv dispatch: its "
          "filter needs a run-time relayout and there is no host device");
      return signalPassFailure();
    }
  }
  eraseDeadGlobals(rewriter, module, replacedGlobals);
}

}  // namespace

std::unique_ptr<Pass> createAMDAIENormalizeConvDispatchesPass() {
  return std::make_unique<AMDAIENormalizeConvDispatchesPass>();
}

}  // namespace mlir::iree_compiler::AMDAIE
