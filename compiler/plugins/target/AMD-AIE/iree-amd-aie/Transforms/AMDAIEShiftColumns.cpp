// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Moves a dispatch's cores to the column range AMDAIEPlanColumns gave its
// design (`amdaie.column_offset` on the function). Runs right before
// AMDAIEAssignTiles, which places the memory and shim tiles in the columns of
// the cores, so everything downstream (DMA channels, BD ids, the control code)
// follows the moved columns.

#include "iree-amd-aie/IR/AMDAIEOps.h"
#include "iree-amd-aie/Transforms/Passes.h"
#include "iree-amd-aie/Transforms/Utils/AMDAIEUtils.h"
#include "iree-amd-aie/aie_runtime/iree_aie_runtime.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/PatternMatch.h"

#define DEBUG_TYPE "iree-amdaie-shift-columns"

namespace mlir::iree_compiler::AMDAIE {

namespace {

class AMDAIEShiftColumnsPass
    : public impl::AMDAIEShiftColumnsBase<AMDAIEShiftColumnsPass> {
 public:
  void runOnOperation() override {
    ModuleOp module = getOperation();
    IRRewriter rewriter(&getContext());
    WalkResult res = module.walk([&](func::FuncOp func) {
      auto offsetAttr =
          func->getAttrOfType<IntegerAttr>("amdaie.column_offset");
      if (!offsetAttr || offsetAttr.getInt() == 0) return WalkResult::advance();
      int64_t offset = offsetAttr.getInt();
      std::optional<AMDAIEDevice> device =
          getConfigAMDAIEDeviceFromAncestor(func);
      if (!device) {
        func.emitOpError() << "has a column offset but no AMDAIE device";
        return WalkResult::interrupt();
      }
      int64_t arrayCols = getDeviceModel(*device).columns();
      WalkResult tileRes = func.walk([&](AMDAIE::TileOp tileOp) {
        std::optional<int64_t> col = getConstantIntValue(tileOp.getCol());
        if (!col) {
          tileOp.emitOpError() << "non-constant column, cannot shift it";
          return WalkResult::interrupt();
        }
        if (*col + offset >= arrayCols) {
          tileOp.emitOpError() << "column " << *col << " + offset " << offset
                               << " is outside the " << arrayCols
                               << "-column array";
          return WalkResult::interrupt();
        }
        rewriter.setInsertionPoint(tileOp);
        Value newCol = arith::ConstantIndexOp::create(
            rewriter, tileOp.getLoc(), *col + offset);
        rewriter.modifyOpInPlace(
            tileOp, [&]() { tileOp.getColMutable().assign(newCol); });
        return WalkResult::advance();
      });
      return tileRes.wasInterrupted() ? WalkResult::interrupt()
                                      : WalkResult::advance();
    });
    if (res.wasInterrupted()) return signalPassFailure();
  }
};

}  // namespace

std::unique_ptr<Pass> createAMDAIEShiftColumnsPass() {
  return std::make_unique<AMDAIEShiftColumnsPass>();
}

}  // namespace mlir::iree_compiler::AMDAIE
