// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Keep an NPU dispatch within the tensor inputs its cores can stream.
//
// Every tensor a contraction dispatch reads (its operands, and the extra
// inputs of the elementwise epilogue fused into it, e.g. a residual) is
// streamed into the cores, one core-tile input DMA channel each. An AIE2P
// core tile has two, so a contraction whose fused epilogue reads one more
// tensor fails to lower ("no producer DMA channel available").
//
// Runs right before dispatch region formation, after AMDAIEAnnotateRootDevices
// (which marks elementwise ops fusable on the NPU) and AMDAIEFoldBiasIntoReduction
// (which removes a bias input when it can). For every NPU contraction root it
// walks the elementwise consumers that would be fused into its dispatch and
// counts the distinct tensors read from outside that group. The first consumer
// that would take the count past the device's core-tile input channel count
// loses its NPU fusion mark, so dispatch region formation leaves it (and what
// only it feeds) to a dispatch of its own, placed on the host.
//
// Splat constants are not counted: they are materialized inside the dispatch.

#include "iree-amd-aie/Transforms/Passes.h"
#include "iree-amd-aie/Transforms/Utils/AMDAIEUtils.h"
#include "iree-amd-aie/aie_runtime/iree_aie_runtime.h"
#include "iree/compiler/Dialect/Flow/Transforms/RegionOpUtils.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "llvm/ADT/SetVector.h"

#define DEBUG_TYPE "iree-amdaie-limit-fused-inputs"

namespace mlir::iree_compiler::AMDAIE {

namespace {

static constexpr StringLiteral kRootDevice = "dispatch_creation.root_device";
static constexpr StringLiteral kFusableDevices =
    "dispatch_creation.fusable_devices";

/// Number of input DMA channels of a core tile on the amd-aie device that
/// `affinity` names, or nullopt if it is not one.
static std::optional<unsigned> getCoreInputChannels(
    ModuleOp module, IREE::HAL::DeviceAffinityAttr affinity) {
  auto global = dyn_cast_or_null<IREE::Util::GlobalOpInterface>(
      SymbolTable::lookupNearestSymbolFrom(module, affinity.getDevice()));
  if (!global) return std::nullopt;
  auto deviceTarget = dyn_cast_or_null<IREE::HAL::DeviceTargetAttr>(
      global.getGlobalInitialValue());
  if (!deviceTarget) return std::nullopt;
  for (IREE::HAL::ExecutableTargetAttr target :
       deviceTarget.getExecutableTargets()) {
    if (target.getBackend().getValue() != "amd-aie") continue;
    std::optional<AMDAIEDevice> device = getConfigAMDAIEDevice(target);
    if (!device) continue;
    AMDAIEDeviceModel deviceModel = getDeviceModel(*device);
    FailureOr<uint8_t> channels = deviceModel.getDmaProp<uint8_t>(
        AMDAIETileType::AIETILE, AMDAIEDmaProp::NumChannels);
    if (succeeded(channels)) return *channels;
  }
  return std::nullopt;
}

/// A tensor the dispatch has to stream in: not a splat constant.
static bool isStreamedTensor(Value v) {
  if (!isa<RankedTensorType>(v.getType())) return false;
  if (auto cst = v.getDefiningOp<arith::ConstantOp>())
    if (auto dense = dyn_cast<DenseElementsAttr>(cst.getValue()))
      return !dense.isSplat();
  return true;
}

/// The tensors `op` reads that the group does not produce. An init only
/// counts when the op reads it (a tensor.empty or a fill is not read).
static SmallVector<Value> externalInputs(
    linalg::LinalgOp op, const llvm::SetVector<Value> &groupValues) {
  SmallVector<Value> inputs;
  for (OpOperand &operand : op->getOpOperands()) {
    Value v = operand.get();
    if (groupValues.contains(v) || !isStreamedTensor(v)) continue;
    if (op.isDpsInit(&operand)) {
      if (!op.payloadUsesValueFromOperand(&operand)) continue;
      if (v.getDefiningOp<linalg::FillOp>()) continue;
    }
    inputs.push_back(v);
  }
  return inputs;
}

class AMDAIELimitFusedInputsPass
    : public impl::AMDAIELimitFusedInputsBase<AMDAIELimitFusedInputsPass> {
 public:
  void runOnOperation() override;
};

void AMDAIELimitFusedInputsPass::runOnOperation() {
  ModuleOp module = getOperation();
  SmallVector<linalg::LinalgOp> roots;
  module.walk([&](linalg::LinalgOp op) {
    if (op->hasAttr(kRootDevice) && linalg::isaContractionOpInterface(op))
      roots.push_back(op);
  });

  for (linalg::LinalgOp root : roots) {
    auto device = root->getAttrOfType<IREE::HAL::DeviceAffinityAttr>(kRootDevice);
    if (!device) continue;
    std::optional<unsigned> limit = getCoreInputChannels(module, device);
    if (!limit) continue;

    llvm::SetVector<Value> groupValues(root->result_begin(), root->result_end());
    llvm::SetVector<Value> inputs;
    for (Value v : externalInputs(root, groupValues)) inputs.insert(v);

    // Elementwise consumers that would join the root's dispatch, in order.
    SmallVector<Value> worklist(root->result_begin(), root->result_end());
    while (!worklist.empty()) {
      Value v = worklist.pop_back_val();
      for (Operation *user : v.getUsers()) {
        auto consumer = dyn_cast<linalg::GenericOp>(user);
        if (!consumer || groupValues.contains(consumer->getResult(0)) ||
            consumer.getNumParallelLoops() != consumer.getNumLoops() ||
            !IREE::Flow::isFusableOnDevice(device, consumer))
          continue;
        llvm::SetVector<Value> withConsumer = inputs;
        for (Value in : externalInputs(consumer, groupValues))
          withConsumer.insert(in);
        if (withConsumer.size() > *limit) {
          LLVM_DEBUG(llvm::dbgs() << "not fusing into the NPU dispatch ("
                                  << withConsumer.size() << " > " << *limit
                                  << " inputs): " << *consumer << "\n");
          consumer->removeAttr(kFusableDevices);
          continue;
        }
        inputs = std::move(withConsumer);
        for (Value r : consumer->getResults()) {
          groupValues.insert(r);
          worklist.push_back(r);
        }
      }
    }
  }
}

}  // namespace

std::unique_ptr<Pass> createAMDAIELimitFusedInputsPass() {
  return std::make_unique<AMDAIELimitFusedInputsPass>();
}

}  // namespace mlir::iree_compiler::AMDAIE
