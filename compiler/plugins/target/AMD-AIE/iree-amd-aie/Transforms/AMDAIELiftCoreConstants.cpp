// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Constant lifting: the integer and f32 constants of an AIE core marked
// amdaie.lift (the multiplier and shift of an int8 requantization, see
// AMDAIEIntegerRequantization and AMDAIEVectorizeEpilogues, and the
// scales passed to the gelu ukernel, which differ per layer) move out of the
// core code into a small buffer in the core's data memory, which the
// dispatch's own transaction fills before the DMAs start. Dispatches that only
// differ in such constants (the same matmul in different layers) then get
// identical core code and so identical PDI bytes, and share one hardware
// context; the values travel in the per-dispatch npu instructions.
//
// AMDAIELiftCoreConstants (before buffer address assignment): per core, one
// `aie.buffer` of i64 with the values in `amdaie.lifted_values` (as 32-bit
// words, low word first), and each constant replaced by a load from it (a
// narrower one through trunci, an f32 then bitcast). A load goes right before
// the op that uses the value (see `loadAnchor`): that is after the core has
// acquired its first input of the run, so after the transaction wrote the
// values. A load at the start of the infinite loop's body would run as soon as
// the previous run ends, before the next dispatch writes its values.
//
// AMDAIEWriteLiftedConstants (after buffer address assignment): a data memory
// write of each such buffer, prepended to the device's npu instructions.

#include "aie/AIEDialect.h"
#include "iree-amd-aie/Transforms/Passes.h"
#include "iree-amd-aie/Transforms/Utils/AMDAIETransactionBuilder.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "llvm/ADT/MapVector.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/DialectResourceBlobManager.h"

#define DEBUG_TYPE "iree-amdaie-lift-core-constants-to-data"

namespace mlir::iree_compiler::AMDAIE {

namespace {

static constexpr StringLiteral kLiftedValues = "amdaie.lifted_values";

/// The op a load of a lifted value used by `user` goes before: the outermost
/// op marked amdaie.lift_anchor around `user` (a loop that would otherwise
/// load it every iteration), else the linalg.generic whose body holds `user`,
/// else `user` itself.
static Operation *loadAnchor(Operation *user) {
  Operation *anchor = nullptr;
  for (Operation *op = user->getParentOp(); op && !isa<xilinx::AIE::CoreOp>(op);
       op = op->getParentOp())
    if (op->hasAttr("amdaie.lift_anchor")) anchor = op;
  if (anchor) return anchor;
  if (auto genericOp = user->getParentOfType<linalg::GenericOp>())
    return genericOp;
  return user;
}

class AMDAIELiftCoreConstantsPass
    : public impl::AMDAIELiftCoreConstantsBase<AMDAIELiftCoreConstantsPass> {
 public:
  void runOnOperation() override {
    getOperation()->walk([&](xilinx::AIE::CoreOp coreOp) {
      SmallVector<arith::ConstantOp> constants;
      coreOp.getBody().walk([&](arith::ConstantOp constantOp) {
        if (constantOp->hasAttr("amdaie.lift") &&
            (constantOp.getType().isSignlessInteger() ||
             constantOp.getType().isF32()) &&
            constantOp.getType().getIntOrFloatBitWidth() <= 64 &&
            !constantOp->use_empty())
          constants.push_back(constantOp);
      });
      if (constants.empty()) return;

      OpBuilder builder(coreOp);
      xilinx::AIE::TileOp tileOp = coreOp.getTileOp();
      auto type = MemRefType::get({static_cast<int64_t>(constants.size())},
                                  builder.getI64Type());
      auto bufferOp = builder.create<xilinx::AIE::BufferOp>(
          coreOp.getLoc(), type, coreOp.getTile(),
          builder.getStringAttr("lifted_" + std::to_string(tileOp.getCol()) +
                                "_" + std::to_string(tileOp.getRow())),
          /*address=*/nullptr, /*mem_bank=*/nullptr);
      SmallVector<int32_t> bits;
      for (auto [i, constantOp] : llvm::enumerate(constants)) {
        // A narrower value goes in the low bits of its i64 slot.
        Type type = constantOp.getType();
        bool isF32 = type.isF32();
        uint64_t value =
            isF32 ? cast<FloatAttr>(constantOp.getValue())
                        .getValue()
                        .bitcastToAPInt()
                        .getZExtValue()
                  : cast<IntegerAttr>(constantOp.getValue()).getInt();
        bits.push_back(static_cast<int32_t>(value & 0xFFFFFFFF));
        bits.push_back(static_cast<int32_t>(value >> 32));
        llvm::MapVector<Operation *, SmallVector<OpOperand *>> usesByAnchor;
        for (OpOperand &use : constantOp->getUses())
          usesByAnchor[loadAnchor(use.getOwner())].push_back(&use);
        for (auto &[anchor, uses] : usesByAnchor) {
          builder.setInsertionPoint(anchor);
          Value index =
              builder.create<arith::ConstantIndexOp>(constantOp.getLoc(), i);
          Value load = builder.create<memref::LoadOp>(
              constantOp.getLoc(), bufferOp.getResult(), ValueRange{index});
          if (isF32) {
            load = builder.create<arith::TruncIOp>(
                constantOp.getLoc(), builder.getI32Type(), load);
            load = builder.create<arith::BitcastOp>(
                constantOp.getLoc(), builder.getF32Type(), load);
          } else if (!type.isInteger(64)) {
            load = builder.create<arith::TruncIOp>(constantOp.getLoc(), type,
                                                   load);
          }
          for (OpOperand *use : uses) use->set(load);
        }
        constantOp.erase();
      }
      bufferOp->setAttr(kLiftedValues, builder.getDenseI32ArrayAttr(bits));
    });
  }
};

class AMDAIEWriteLiftedConstantsPass
    : public impl::AMDAIEWriteLiftedConstantsBase<
          AMDAIEWriteLiftedConstantsPass> {
 public:
  void runOnOperation() override {
    WalkResult res = getOperation()->walk([&](xilinx::AIE::DeviceOp deviceOp) {
      SmallVector<xilinx::AIE::BufferOp> bufferOps;
      deviceOp.walk([&](xilinx::AIE::BufferOp bufferOp) {
        if (bufferOp->hasAttr(kLiftedValues)) bufferOps.push_back(bufferOp);
      });
      if (bufferOps.empty()) return WalkResult::advance();
      auto instructions = deviceOp->getAttrOfType<DenseUI32ResourceElementsAttr>(
          "npu_instructions");
      std::optional<ArrayRef<uint32_t>> txn =
          instructions ? instructions.tryGetAsArrayRef() : std::nullopt;
      if (!txn) {
        deviceOp.emitOpError()
            << "has lifted core constants but no npu instructions to write "
               "them";
        return WalkResult::interrupt();
      }
      TransactionBuilder builder(getDeviceModel(
          static_cast<AMDAIEDevice>(deviceOp.getDevice())));
      builder.clearAndInitialize();
      for (xilinx::AIE::BufferOp bufferOp : bufferOps) {
        std::optional<uint32_t> address = bufferOp.getAddress();
        if (!address) {
          bufferOp.emitOpError() << "has no address";
          return WalkResult::interrupt();
        }
        ArrayRef<int32_t> bits =
            bufferOp->getAttrOfType<DenseI32ArrayAttr>(kLiftedValues)
                .asArrayRef();
        SmallVector<uint32_t> words(bits.begin(), bits.end());
        xilinx::AIE::TileOp tileOp = bufferOp.getTileOp();
        if (failed(builder.appendDataMemWrite(tileOp.getCol(), tileOp.getRow(),
                                              *address, words))) {
          bufferOp.emitOpError() << "could not write its lifted constants";
          return WalkResult::interrupt();
        }
      }
      std::vector<uint32_t> merged =
          prependTransaction(*txn, builder.finalizeAndReturnInstructions());
      deviceOp->setAttr(
          "npu_instructions",
          DenseUI32ResourceElementsAttr::get(
              RankedTensorType::get(
                  merged.size(),
                  IntegerType::get(&getContext(), 32, IntegerType::Unsigned)),
              "npu_instructions",
              HeapAsmResourceBlob::allocateAndCopyInferAlign(
                  ArrayRef<uint32_t>(merged))));
      return WalkResult::advance();
    });
    if (res.wasInterrupted()) return signalPassFailure();
  }
};

}  // namespace

std::unique_ptr<Pass> createAMDAIELiftCoreConstantsPass() {
  return std::make_unique<AMDAIELiftCoreConstantsPass>();
}

std::unique_ptr<Pass> createAMDAIEWriteLiftedConstantsPass() {
  return std::make_unique<AMDAIEWriteLiftedConstantsPass>();
}

}  // namespace mlir::iree_compiler::AMDAIE
