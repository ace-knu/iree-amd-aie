// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree-amd-aie/Transforms/AMDAIEDispatchRewriteUtils.h"

#include "iree-amd-aie/Transforms/Utils/AMDAIEDevicePlacementUtils.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtTypes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/DialectResourceBlobManager.h"

namespace mlir::iree_compiler::AMDAIE {

IREE::HAL::ExecutableTargetAttr getDispatchTarget(
    IREE::Flow::DispatchOp dispatch, ModuleOp module) {
  auto affinity =
      dispatch->getAttrOfType<IREE::HAL::DeviceAffinityAttr>("stream.affinity");
  if (!affinity) return {};
  Operation *globalOp =
      SymbolTable::lookupNearestSymbolFrom(module, affinity.getDevice());
  auto global = dyn_cast_or_null<IREE::Util::GlobalOpInterface>(globalOp);
  if (!global) return {};
  auto deviceTarget = dyn_cast_or_null<IREE::HAL::DeviceTargetAttr>(
      global.getGlobalInitialValue());
  if (!deviceTarget) return {};
  ArrayRef<IREE::HAL::ExecutableTargetAttr> targets =
      deviceTarget.getExecutableTargets();
  if (targets.empty()) return {};
  IREE::HAL::ExecutableTargetAttr exec = targets.front();
  if (exec.getBackend().getValue() != "amd-aie") return {};
  return exec;
}

func::FuncOp getDispatchFunc(IREE::Flow::DispatchOp dispatch, ModuleOp module) {
  SmallVector<SymbolRefAttr> entryPoints =
      llvm::to_vector(dispatch.getEntryPointRefs());
  if (entryPoints.size() != 1) return nullptr;
  SymbolRefAttr entryPoint = entryPoints.front();
  auto exe = module.lookupSymbol<IREE::Flow::ExecutableOp>(
      entryPoint.getRootReference());
  if (!exe) return nullptr;
  ModuleOp inner = exe.getInnerModule();
  if (!inner) return nullptr;
  return inner.lookupSymbol<func::FuncOp>(entryPoint.getLeafReference());
}

IREE::TensorExt::DispatchTensorLoadOp getFullTensorLoad(Value operand) {
  auto load = operand.getDefiningOp<IREE::TensorExt::DispatchTensorLoadOp>();
  if (!load) return nullptr;
  // Only a plain full-tensor load is supported: zero offsets, unit strides and
  // the binding's whole shape, not rank-reduced. The callers grow or replace
  // the binding and reload all of it, which would change what a smaller or
  // rank-reducing slice reads.
  if (!load.isLoadOfWholeSource() ||
      load.getType() != load.getSourceType().asRankedTensorType())
    return nullptr;
  return load;
}

void growBinding(IRRewriter &rewriter, BlockArgument arg,
                 IREE::TensorExt::DispatchTensorLoadOp load,
                 ArrayRef<int64_t> newShape) {
  auto dtt = cast<IREE::TensorExt::DispatchTensorType>(arg.getType());
  auto tensorType = dtt.asRankedTensorType();
  auto newTensorType =
      RankedTensorType::get(newShape, tensorType.getElementType());
  arg.setType(
      IREE::TensorExt::DispatchTensorType::get(dtt.getAccess(), newTensorType));
  rewriter.setInsertionPoint(load);
  auto newLoad = rewriter.create<IREE::TensorExt::DispatchTensorLoadOp>(
      load.getLoc(), newTensorType, arg, /*sourceDynamicDims=*/ValueRange{});
  rewriter.replaceOp(load, newLoad.getResult());
}

unsigned operandDimForLoop(AffineMap map, unsigned loopDim) {
  for (unsigned i = 0, e = map.getNumResults(); i < e; ++i)
    if (cast<AffineDimExpr>(map.getResult(i)).getPosition() == loopDim)
      return i;
  llvm_unreachable("matmul operand map missing expected loop dim");
}

IREE::HAL::DeviceAffinityAttr getHostAffinity(ModuleOp module) {
  // Ask the shared capability table rather than testing for "not amd-aie":
  // with a third backend declared, the first non-amd-aie device need not be a
  // host at all (an accelerator would be picked, and the padding dispatch would
  // land on a device that cannot codegen it).
  //
  // The table currently recognizes only llvm-cpu as a host, so a host declared
  // with any other backend yields null here and the callers return having done
  // nothing. That is silent: the unpadded dispatch later fails divisibility.
  // The right shape is to move the check after
  // the dispatch walk, so "nothing to do" and "something to do but nowhere to
  // put it" can be told apart and only the latter is reported. Not done here
  // because in this build llvm-cpu is the only host backend that can be
  // declared at all (configure.sh builds no other), so the case is currently
  // unreachable rather than merely unlikely.
  return getFirstDeviceWithRole(module, DeviceRole::Host);
}

int firstFreeHelperIndex(ModuleOp module) {
  int next = 0;
  for (Operation &op : module.getBody()->getOperations()) {
    auto sym = dyn_cast<SymbolOpInterface>(&op);
    if (!sym) continue;
    StringRef name = sym.getName();
    for (StringRef prefix :
         {"pad_executable_", "crop_executable_", "concat_executable_",
          "halo_executable_", "insert_executable_", "filter_executable_",
          "relayout_executable_", "bias_executable_", "residual_executable_",
          "results_executable_",
          "__padded_constant_",
          "__bias_folded_weight_", "__conv_fhwc_weight_",
          "__relaid_constant_"}) {
      if (!name.consume_front(prefix)) continue;
      int idx;
      if (!name.getAsInteger(10, idx)) next = std::max(next, idx + 1);
    }
  }
  return next;
}

IREE::Flow::ExecutableExportOp createExecutable(ModuleOp module,
                                                func::FuncOp funcOp,
                                                StringRef name) {
  Location loc = funcOp.getLoc();
  OpBuilder mb(&module.getBody()->back());
  auto exeOp = IREE::Flow::ExecutableOp::create(mb, loc, name);
  exeOp.setPrivate();
  OpBuilder exeBuilder = OpBuilder::atBlockBegin(&exeOp.getBlock());
  auto innerModule = mlir::ModuleOp::create(exeBuilder, loc);
  innerModule.push_back(funcOp);
  OpBuilder exportBuilder(exeOp.getBody());
  auto exportOp = IREE::Flow::ExecutableExportOp::create(
      exportBuilder, loc, funcOp.getName(), SymbolRefAttr::get(funcOp));
  Block *wcBlock = &exportOp.getWorkgroupCount().emplaceBlock();
  OpBuilder wb = OpBuilder::atBlockBegin(wcBlock);
  Type indexTy = wb.getIndexType();
  auto countOp = IREE::TensorExt::DispatchWorkgroupCountFromSliceOp::create(
      wb, loc, TypeRange{indexTy, indexTy, indexTy},
      /*ordinal_operands=*/ValueRange{});
  IREE::Flow::ReturnOp::create(wb, loc, countOp.getResults());
  return exportOp;
}

/// Creates a host dispatch, `<prefix>_executable_<i>::<prefix>_dispatch_<i>`,
/// that copies `v` into `dest` at `offsets`, tied to `dest`.
static Value createCopyIntoDispatch(IRRewriter &rewriter, ModuleOp module,
                                    Value v, Value dest,
                                    ArrayRef<int64_t> offsets,
                                    IREE::HAL::DeviceAffinityAttr hostAffinity,
                                    StringRef prefix, int &counter) {
  Location loc = v.getLoc();
  auto srcType = cast<RankedTensorType>(v.getType());
  auto dstType = cast<RankedTensorType>(dest.getType());
  auto inBinding = IREE::TensorExt::DispatchTensorType::get(
      IREE::TensorExt::TensorAccess::ReadOnly, srcType);
  auto outBinding = IREE::TensorExt::DispatchTensorType::get(
      IREE::TensorExt::TensorAccess::ReadWrite, dstType);
  std::string idx = std::to_string(counter++);

  // Worker func: load the full input and store it into the output at
  // `offsets`.
  auto funcOp = func::FuncOp::create(
      loc, (prefix + "_dispatch_" + idx).str(),
      rewriter.getFunctionType({inBinding, outBinding}, {}));
  funcOp.setPublic();
  Block *entry = funcOp.addEntryBlock();
  OpBuilder fb = OpBuilder::atBlockBegin(entry);
  Value loaded = IREE::TensorExt::DispatchTensorLoadOp::create(
      fb, loc, srcType, entry->getArgument(0),
      /*sourceDynamicDims=*/ValueRange{});
  SmallVector<OpFoldResult> offsetAttrs, sizes;
  SmallVector<OpFoldResult> strides(dstType.getRank(), fb.getIndexAttr(1));
  for (int64_t o : offsets) offsetAttrs.push_back(fb.getIndexAttr(o));
  for (int64_t d : srcType.getShape()) sizes.push_back(fb.getIndexAttr(d));
  IREE::TensorExt::DispatchTensorStoreOp::create(
      fb, loc, loaded, entry->getArgument(1),
      /*targetDynamicDims=*/ValueRange{}, offsetAttrs, sizes, strides);
  func::ReturnOp::create(fb, loc);
  IREE::Flow::ExecutableExportOp exportOp =
      createExecutable(module, funcOp, (prefix + "_executable_" + idx).str());

  auto dispatchOp = IREE::Flow::DispatchOp::create(
      rewriter, loc, exportOp, /*workload=*/ValueRange{}, TypeRange{dstType},
      /*result_dims=*/ValueRange{},
      /*arguments=*/ValueRange{v, dest},
      /*argument_dims=*/ValueRange{},
      /*tied_operands=*/rewriter.getIndexArrayAttr({1}));
  dispatchOp->setAttr("stream.affinity", hostAffinity);
  return dispatchOp.getResult(0);
}

Value createPaddingDispatch(IRRewriter &rewriter, ModuleOp module, Value v,
                            ArrayRef<int64_t> dstShape,
                            IREE::HAL::DeviceAffinityAttr hostAffinity,
                            int &counter, TypedAttr padValue) {
  Location loc = v.getLoc();
  auto srcType = cast<RankedTensorType>(v.getType());
  if (dstShape == srcType.getShape()) return v;
  auto dstType = RankedTensorType::get(dstShape, srcType.getElementType());

  // Host splat of the pad value and the dispatch writing into its low corner
  // in place, both pinned to the host device.
  Type elemType = srcType.getElementType();
  TypedAttr fillAttr = padValue ? padValue : rewriter.getZeroAttr(elemType);
  Value padScalar = arith::ConstantOp::create(rewriter, loc, fillAttr);
  auto splatOp = IREE::Flow::TensorSplatOp::create(
      rewriter, loc, dstType, padScalar, /*result_dims=*/ValueRange{});
  splatOp->setAttr("stream.affinity", hostAffinity);
  SmallVector<int64_t> offsets(dstShape.size(), 0);
  return createCopyIntoDispatch(rewriter, module, v, splatOp.getResult(),
                                offsets, hostAffinity, "pad", counter);
}

DenseElementsAttr relayoutConstant(DenseElementsAttr attr,
                                   ArrayRef<int64_t> dstShape,
                                   AffineMap srcMap) {
  auto type = cast<RankedTensorType>(attr.getType());
  Type elemType = type.getElementType();
  auto dstType = RankedTensorType::get(dstShape, elemType);
  if (attr.isSplat()) return attr.reshape(dstType);
  if (!elemType.isIntOrFloat() || elemType.getIntOrFloatBitWidth() % 8 != 0)
    return {};
  int64_t eb = elemType.getIntOrFloatBitWidth() / 8;
  ArrayRef<int64_t> srcShape = type.getShape();
  int64_t srcRank = srcShape.size(), dstRank = dstShape.size();
  // The result dim each source dim is, and the source strides.
  SmallVector<int64_t> srcDimOf(srcRank);
  for (auto [i, e] : llvm::enumerate(srcMap.getResults()))
    srcDimOf[i] = cast<AffineDimExpr>(e).getPosition();
  SmallVector<int64_t> srcStride(srcRank, 1);
  for (int64_t d = srcRank - 2; d >= 0; --d)
    srcStride[d] = srcStride[d + 1] * srcShape[d + 1];
  SmallVector<int64_t> dstStrideInSrc(dstRank, 0);
  for (int64_t d = 0; d < srcRank; ++d) dstStrideInSrc[srcDimOf[d]] = srcStride[d];
  ArrayRef<char> src = attr.getRawData();
  int64_t n = dstType.getNumElements();
  SmallVector<char> dst(n * eb);
  SmallVector<int64_t> idx(dstRank, 0);
  for (int64_t i = 0; i < n; ++i) {
    int64_t from = 0;
    for (int64_t d = 0; d < dstRank; ++d) from += idx[d] * dstStrideInSrc[d];
    std::copy_n(src.begin() + from * eb, eb, dst.begin() + i * eb);
    for (int64_t d = dstRank - 1; d >= 0; --d) {
      if (++idx[d] < dstShape[d]) break;
      idx[d] = 0;
    }
  }
  return DenseElementsAttr::getFromRawBuffer(dstType, dst);
}

Value createRelayoutDispatch(IRRewriter &rewriter, ModuleOp module, Value v,
                             ArrayRef<int64_t> dstShape, AffineMap srcMap,
                             IREE::HAL::DeviceAffinityAttr hostAffinity,
                             int &counter) {
  Location loc = v.getLoc();
  auto srcType = cast<RankedTensorType>(v.getType());
  Type elemType = srcType.getElementType();
  auto dstType = RankedTensorType::get(dstShape, elemType);
  auto inBinding = IREE::TensorExt::DispatchTensorType::get(
      IREE::TensorExt::TensorAccess::ReadOnly, srcType);
  auto outBinding = IREE::TensorExt::DispatchTensorType::get(
      IREE::TensorExt::TensorAccess::WriteOnly, dstType);
  std::string idx = std::to_string(counter++);

  // Worker func: a copy generic over the result dims reading the input
  // through `srcMap`.
  auto funcOp = func::FuncOp::create(
      loc, "relayout_dispatch_" + idx,
      rewriter.getFunctionType({inBinding, outBinding}, {}));
  funcOp.setPublic();
  Block *entry = funcOp.addEntryBlock();
  OpBuilder fb = OpBuilder::atBlockBegin(entry);
  Value loaded = IREE::TensorExt::DispatchTensorLoadOp::create(
      fb, loc, srcType, entry->getArgument(0),
      /*sourceDynamicDims=*/ValueRange{});
  Value empty = tensor::EmptyOp::create(fb, loc, dstShape, elemType);
  unsigned rank = dstShape.size();
  SmallVector<AffineMap> maps = {
      srcMap, AffineMap::getMultiDimIdentityMap(rank, fb.getContext())};
  auto copy = linalg::GenericOp::create(
      fb, loc, TypeRange{dstType}, ValueRange{loaded}, ValueRange{empty}, maps,
      SmallVector<utils::IteratorType>(rank, utils::IteratorType::parallel),
      [](OpBuilder &b, Location l, ValueRange args) {
        linalg::YieldOp::create(b, l, args[0]);
      });
  IREE::TensorExt::DispatchTensorStoreOp::create(
      fb, loc, copy.getResult(0), entry->getArgument(1),
      /*targetDynamicDims=*/ValueRange{});
  func::ReturnOp::create(fb, loc);
  IREE::Flow::ExecutableExportOp exportOp =
      createExecutable(module, funcOp, "relayout_executable_" + idx);

  auto dispatchOp = IREE::Flow::DispatchOp::create(
      rewriter, loc, exportOp, /*workload=*/ValueRange{}, TypeRange{dstType},
      /*result_dims=*/ValueRange{}, /*arguments=*/ValueRange{v},
      /*argument_dims=*/ValueRange{}, /*tied_operands=*/ArrayAttr{});
  dispatchOp->setAttr("stream.affinity", hostAffinity);
  return dispatchOp.getResult(0);
}

Value createCropDispatch(IRRewriter &rewriter, ModuleOp module, Value v,
                         ArrayRef<int64_t> dstShape,
                         IREE::HAL::DeviceAffinityAttr hostAffinity,
                         int &counter) {
  Location loc = v.getLoc();
  auto srcType = cast<RankedTensorType>(v.getType());
  if (dstShape == srcType.getShape()) return v;
  auto dstType = RankedTensorType::get(dstShape, srcType.getElementType());
  auto inBinding = IREE::TensorExt::DispatchTensorType::get(
      IREE::TensorExt::TensorAccess::ReadOnly, srcType);
  auto outBinding = IREE::TensorExt::DispatchTensorType::get(
      IREE::TensorExt::TensorAccess::WriteOnly, dstType);
  std::string idx = std::to_string(counter++);

  // Worker func: load the full padded input, extract the low-corner slice,
  // store.
  auto funcOp = func::FuncOp::create(
      loc, "crop_dispatch_" + idx,
      rewriter.getFunctionType({inBinding, outBinding}, {}));
  funcOp.setPublic();
  Block *entry = funcOp.addEntryBlock();
  OpBuilder fb = OpBuilder::atBlockBegin(entry);
  Value loaded = IREE::TensorExt::DispatchTensorLoadOp::create(
      fb, loc, srcType, entry->getArgument(0),
      /*sourceDynamicDims=*/ValueRange{});
  SmallVector<OpFoldResult> offsets(dstShape.size(), fb.getIndexAttr(0));
  SmallVector<OpFoldResult> sizes;
  SmallVector<OpFoldResult> strides(dstShape.size(), fb.getIndexAttr(1));
  for (int64_t s : dstShape) sizes.push_back(fb.getIndexAttr(s));
  Value cropped = tensor::ExtractSliceOp::create(fb, loc, dstType, loaded,
                                                 offsets, sizes, strides);
  IREE::TensorExt::DispatchTensorStoreOp::create(
      fb, loc, cropped, entry->getArgument(1),
      /*targetDynamicDims=*/ValueRange{});
  func::ReturnOp::create(fb, loc);
  IREE::Flow::ExecutableExportOp exportOp =
      createExecutable(module, funcOp, "crop_executable_" + idx);

  // Host dispatch, pinned to the host device.
  auto dispatchOp = IREE::Flow::DispatchOp::create(
      rewriter, loc, exportOp, /*workload=*/ValueRange{}, TypeRange{dstType},
      /*result_dims=*/ValueRange{}, /*arguments=*/ValueRange{v},
      /*argument_dims=*/ValueRange{}, /*tied_operands=*/ArrayAttr{});
  dispatchOp->setAttr("stream.affinity", hostAffinity);
  return dispatchOp.getResult(0);
}

Value createInsertDispatch(IRRewriter &rewriter, ModuleOp module, Value v,
                           Value dest, ArrayRef<int64_t> offsets,
                           IREE::HAL::DeviceAffinityAttr hostAffinity,
                           int &counter) {
  return createCopyIntoDispatch(rewriter, module, v, dest, offsets,
                                hostAffinity, "insert", counter);
}

/// Returns `attr` as a DenseElementsAttr: as is, or the blob of a
/// `dense_resource` (as an ONNX import stores large weights). Null for any
/// other attr or a resource without its data (elided).
static DenseElementsAttr toDenseElements(Attribute attr) {
  if (auto dense = dyn_cast_if_present<DenseElementsAttr>(attr)) return dense;
  auto resource = dyn_cast_if_present<DenseResourceElementsAttr>(attr);
  if (!resource) return {};
  AsmResourceBlob *blob = resource.getRawHandle().getBlob();
  if (!blob) return {};
  ArrayRef<char> data = blob->getData();
  if (!DenseElementsAttr::isValidRawBuffer(resource.getType(), data)) return {};
  return DenseElementsAttr::getFromRawBuffer(resource.getType(), data);
}

DenseElementsAttr getConstantValue(Value v, IREE::Util::GlobalOp *global) {
  auto type = dyn_cast<RankedTensorType>(v.getType());
  if (!type || !type.hasStaticShape()) return {};
  Value root = v;
  while (auto reshapeOp = root.getDefiningOp<IREE::Flow::TensorReshapeOp>())
    root = reshapeOp.getSource();
  DenseElementsAttr attr;
  if (auto cstOp = root.getDefiningOp<arith::ConstantOp>()) {
    attr = toDenseElements(cstOp.getValue());
  } else if (auto loadOp = root.getDefiningOp<IREE::Util::GlobalLoadOp>()) {
    if (!loadOp.getIsImmutable()) return {};
    auto globalOp = SymbolTable::lookupNearestSymbolFrom<IREE::Util::GlobalOp>(
        loadOp, loadOp.getGlobalAttr());
    if (!globalOp) return {};
    if (global) *global = globalOp;
    attr = toDenseElements(globalOp.getInitialValueAttr());
  }
  return attr ? attr.reshape(type) : DenseElementsAttr();
}

Value createReplacementConstant(
    IRRewriter &rewriter, ModuleOp module, Location loc, StringRef name,
    DenseElementsAttr value, IREE::Util::GlobalOp source,
    SmallVectorImpl<IREE::Util::GlobalOp> &replacedGlobals) {
  OpBuilder moduleBuilder = OpBuilder::atBlockBegin(module.getBody());
  auto global = IREE::Util::GlobalOp::create(
      moduleBuilder, loc, name, /*isMutable=*/false, value.getType(),
      std::optional<TypedAttr>(value));
  global.setPrivate();
  if (source) {
    if (Attribute affinity = source->getAttr("stream.affinity.default"))
      global->setAttr("stream.affinity.default", affinity);
    replacedGlobals.push_back(source);
  }
  auto load = cast<IREE::Util::GlobalLoadOp>(
      global.createLoadOp(loc, rewriter).getOperation());
  load.setIsImmutable(true);
  return load.getResult();
}

void eraseDeadProducers(IRRewriter &rewriter, Value v) {
  while (Operation *op = v.getDefiningOp()) {
    if (!op->use_empty() ||
        !isa<IREE::Flow::TensorReshapeOp, IREE::Util::GlobalLoadOp,
             arith::ConstantOp>(op))
      return;
    auto reshapeOp = dyn_cast<IREE::Flow::TensorReshapeOp>(op);
    v = reshapeOp ? reshapeOp.getSource() : Value();
    rewriter.eraseOp(op);
    if (!v) return;
  }
}

void eraseDeadGlobals(IRRewriter &rewriter, ModuleOp module,
                      ArrayRef<IREE::Util::GlobalOp> globals) {
  // A global replaced for several dispatches is listed once for each of them;
  // it must be looked at (and erased) only once.
  llvm::SmallPtrSet<Operation *, 8> visited;
  for (IREE::Util::GlobalOp global : globals) {
    if (!visited.insert(global.getOperation()).second) continue;
    SmallVector<IREE::Util::GlobalLoadOp> loads;
    bool otherUses = false;
    std::optional<SymbolTable::UseRange> uses =
        SymbolTable::getSymbolUses(global, module);
    if (!uses) continue;
    for (SymbolTable::SymbolUse use : *uses) {
      auto load = dyn_cast<IREE::Util::GlobalLoadOp>(use.getUser());
      if (!load || !load.use_empty())
        otherUses = true;
      else
        loads.push_back(load);
    }
    if (otherUses) continue;
    for (IREE::Util::GlobalLoadOp load : loads) rewriter.eraseOp(load);
    rewriter.eraseOp(global);
  }
}

}  // namespace mlir::iree_compiler::AMDAIE
