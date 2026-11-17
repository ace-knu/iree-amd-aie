// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Root-based device placement, first half: choose the device of every dispatch
// root before dispatch regions are formed.
//
// Runs right before dispatch region formation (plugin hook
// extendPreFormDispatchRegionsPassPipeline), on tensor-level linalg with no
// dispatch boundaries yet. Not earlier: the elementwise fusion at the start of
// DispatchCreation rebuilds a root it fuses a producer into (e.g. the square
// into a LayerNorm variance reduction) and the rebuilt op does not keep
// discardable attributes. Every op that dispatch region formation can make a
// root (see FormDispatchRegions.cpp::isRootLikeOp) gets
//   amdaie.root = "contraction" | "softmax" | "reduction" | "other"
// and, when its kind is one of the `kinds` option, also
//   dispatch_creation.root_device = #hal.device.affinity<@<first amd-aie dev>>
// A contraction is placed only if its element types have an AIE matmul
// instruction on the device (e.g. i8 x i8 -> i32, bf16 x bf16 -> f32); one
// without (e.g. f32) stays on the host, as the NPU would run it as scalar code.
// Everything else (elementwise, reshapes, ...) is not placed here: it follows
// whatever fusion group it ends up in, and whatever is left on its own goes to
// the host. FormDispatchRegions only fuses an op into an NPU root's group if
// the op lists the NPU in `dispatch_creation.fusable_devices`, which this pass
// sets according to `npu-fusion`:
//   none        - nothing (the NPU root dispatch is the root alone). What the
//                 amd-aie codegen supports today for contraction dispatches.
//   elementwise - every all-parallel linalg.generic.
//   cheap-elementwise - every all-parallel linalg.generic without a
//                 transcendental math op (erf, exp, tanh, log, sqrt, ...).
//                 The NPU runs those as scalar code, which on a contraction
//                 epilogue (a GELU after FC1) costs far more than the host
//                 dispatch it saves; such ops stay on the host.
//
// AMDAIEAssignDeviceAffinities (Flow phase, with use-root-annotations) reads
// the annotation back from inside each outlined executable.

#include "iree-amd-aie/Transforms/Passes.h"
#include "iree-amd-aie/Transforms/Utils/AMDAIEDevicePlacementUtils.h"
#include "iree-amd-aie/Transforms/Utils/AMDAIEUtils.h"
#include "iree-amd-aie/aie_runtime/iree_aie_runtime.h"
#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/IR/LinalgInterfaces.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Interfaces/TilingInterface.h"
#include "llvm/ADT/StringSet.h"

#define DEBUG_TYPE "iree-amdaie-annotate-root-devices"

namespace mlir::iree_compiler::AMDAIE {

namespace {

/// Returns true if the linalg op's body is a multiply-accumulate, which
/// separates a real convolution from pooling (same indexing structure, max/min
/// body). Same check as AMDAIEAssignDeviceAffinities.
static bool hasMultiplyAccumulateBody(linalg::LinalgOp linalgOp) {
  Block *body = linalgOp.getBlock();
  if (!body) return false;
  return linalg::detail::isContractionBody(
      *body, [](Operation *mul, Operation *add) {
        return isa<arith::MulFOp, arith::MulIOp>(mul) &&
               isa<arith::AddFOp, arith::AddIOp>(add);
      });
}

/// True if the contraction's element types (LHS, RHS, accumulator) have an AIE
/// matmul instruction on `deviceModel`.
static bool hasMatmulInstruction(linalg::LinalgOp op,
                                 const AMDAIEDeviceModel &deviceModel) {
  if (op.getNumDpsInputs() != 2 || op.getNumDpsInits() != 1) return false;
  return succeeded(deviceModel.getAIEMatmulInstructionSize(
      getElementTypeOrSelf(op.getDpsInputOperand(0)->get().getType()),
      getElementTypeOrSelf(op.getDpsInputOperand(1)->get().getType()),
      getElementTypeOrSelf(op.getDpsInitOperand(0)->get().getType())));
}

/// True if the generic's body has a math op that the NPU runs as scalar code
/// (erf, exp, tanh, log, sqrt, ...). abs, fma, copysign and the rounding ops
/// (an int8 requantization's roundeven) are cheap.
static bool hasTranscendentalOp(linalg::GenericOp genericOp) {
  return genericOp.getBody()
      ->walk([](Operation *op) {
        if (isa<math::MathDialect>(op->getDialect()) &&
            !isa<math::AbsFOp, math::AbsIOp, math::FmaOp, math::CopySignOp,
                 math::RoundEvenOp, math::RoundOp, math::FloorOp, math::CeilOp,
                 math::TruncOp>(op))
          return WalkResult::interrupt();
        return WalkResult::advance();
      })
      .wasInterrupted();
}

/// Root kind of `op`, or empty if dispatch region formation would not make it
/// a root. Mirrors FormDispatchRegions.cpp::isRootLikeOp (which is static
/// there): a named linalg op other than fill, a linalg.generic with a
/// reduction loop, or another TilingInterface op except gather/pad/concat/
/// pack.
static StringRef rootKind(Operation *op) {
  if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op)) {
    if (isa<linalg::FillOp, linalg::PackOp>(op)) return "";
    if (linalg::isaContractionOpInterface(linalgOp) ||
        (linalg::isaConvolutionOpInterface(linalgOp) &&
         hasMultiplyAccumulateBody(linalgOp)))
      return "contraction";
    if (isa<linalg::GenericOp>(op))
      return linalgOp.getNumReductionLoops() != 0 ? "reduction" : "";
    return "other";
  }
  if (isa<linalg::SoftmaxOp>(op)) return "softmax";
  if (isa<TilingInterface>(op) &&
      !isa<IREE::LinalgExt::GatherOp, tensor::PadOp, tensor::ConcatOp,
           linalg::PackOp>(op))
    return "other";
  if (isa<linalg::UnPackOp>(op)) return "other";
  return "";
}

class AMDAIEAnnotateRootDevicesPass
    : public impl::AMDAIEAnnotateRootDevicesBase<
          AMDAIEAnnotateRootDevicesPass> {
 public:
  AMDAIEAnnotateRootDevicesPass() = default;
  AMDAIEAnnotateRootDevicesPass(const AMDAIEAnnotateRootDevicesOptions &options)
      : AMDAIEAnnotateRootDevicesBase(options) {}
  void runOnOperation() override;
};

void AMDAIEAnnotateRootDevicesPass::runOnOperation() {
  ModuleOp moduleOp = getOperation();
  MLIRContext *ctx = &getContext();

  llvm::StringSet<> placedKinds;
  SmallVector<StringRef> parts;
  StringRef(kinds).split(parts, ',', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
  for (StringRef part : parts) {
    StringRef kind = part.trim();
    if (!llvm::is_contained({"contraction", "softmax", "reduction", "other"},
                            kind)) {
      moduleOp.emitError("annotate-root-devices: unknown root kind '")
          << kind << "' (expected contraction, softmax, reduction or other)";
      return signalPassFailure();
    }
    placedKinds.insert(kind);
  }

  // The NPU: the first amd-aie device global. Without one there is nothing to
  // place on, and the kinds are still recorded for diagnostics.
  IREE::HAL::DeviceAffinityAttr npu;
  std::optional<AMDAIEDeviceModel> deviceModel;
  for (auto global : moduleOp.getOps<IREE::Util::GlobalOpInterface>()) {
    if (getDeviceBackend(global) == "amd-aie") {
      npu = IREE::HAL::DeviceAffinityAttr::get(
          ctx, FlatSymbolRefAttr::get(ctx, global.getGlobalName()),
          /*queue_mask=*/-1ll);
      if (auto target = dyn_cast_or_null<IREE::HAL::DeviceTargetAttr>(
              global.getGlobalInitialValue()))
        for (IREE::HAL::ExecutableTargetAttr exe :
             target.getExecutableTargets())
          if (std::optional<AMDAIEDevice> device = getConfigAMDAIEDevice(exe))
            deviceModel.emplace(getDeviceModel(*device));
      break;
    }
  }

  if (npuFusion != "none" && npuFusion != "elementwise" &&
      npuFusion != "cheap-elementwise") {
    moduleOp.emitError("annotate-root-devices: unknown npu-fusion '")
        << npuFusion
        << "' (expected none, elementwise or cheap-elementwise)";
    return signalPassFailure();
  }
  bool fuseElementwise = npuFusion != "none";
  bool skipTranscendental = npuFusion == "cheap-elementwise";
  ArrayAttr npuOnly = npu ? ArrayAttr::get(ctx, {npu}) : ArrayAttr();

  moduleOp.walk([&](Operation *op) {
    // Already-formed dispatches (none in the normal pipeline) are not roots.
    if (op->getParentOfType<IREE::Flow::DispatchRegionOp>() ||
        op->getParentOfType<IREE::Flow::DispatchWorkgroupsOp>() ||
        op->getParentOfType<IREE::Flow::ExecutableOp>())
      return;
    StringRef kind = rootKind(op);
    if (kind.empty()) {
      auto genericOp = dyn_cast<linalg::GenericOp>(op);
      if (npuOnly && fuseElementwise && genericOp &&
          genericOp.getNumLoops() == genericOp.getNumParallelLoops()) {
        // A transcendental epilogue left to the host is marked, so that the
        // passes deciding how its neighbors are formed (bias folding) see it
        // as they would with plain elementwise fusion.
        if (skipTranscendental && hasTranscendentalOp(genericOp))
          op->setAttr("amdaie.host_epilogue", UnitAttr::get(ctx));
        else
          op->setAttr("dispatch_creation.fusable_devices", npuOnly);
      }
      return;
    }
    op->setAttr("amdaie.root", StringAttr::get(ctx, kind));
    if (!npu || !placedKinds.contains(kind)) return;
    if (kind == "contraction" &&
        (!deviceModel ||
         !hasMatmulInstruction(cast<linalg::LinalgOp>(op), *deviceModel)))
      return;
    op->setAttr("dispatch_creation.root_device", npu);
  });
}

}  // namespace

std::unique_ptr<Pass> createAMDAIEAnnotateRootDevicesPass(
    AMDAIEAnnotateRootDevicesOptions options) {
  return std::make_unique<AMDAIEAnnotateRootDevicesPass>(options);
}

}  // namespace mlir::iree_compiler::AMDAIE
