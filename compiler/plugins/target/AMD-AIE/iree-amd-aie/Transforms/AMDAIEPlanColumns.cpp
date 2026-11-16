// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Gives each distinct NPU dispatch design its own column range of the array,
// so the designs can later share one PDI (see `--iree-amdaie-merge-pdis` in the
// target backend) and the hardware context never has to reload the array.
//
// Runs in the Flow phase, once every dispatch carries its `stream.affinity`.
// Two dispatch functions are the same design when they print the same (up to
// their name); the i-th distinct design gets column offset
// (i mod (array columns / design columns)) * design columns, recorded as
// `amdaie.column_offset` on the function. AMDAIEShiftColumns reads it back in
// codegen. Designs past the array width wrap around and share columns; the
// merge then keeps them in PDIs of their own.

#include "iree-amd-aie/Transforms/AMDAIEDispatchRewriteUtils.h"
#include "iree-amd-aie/Transforms/Passes.h"
#include "iree-amd-aie/Transforms/Utils/AMDAIEUtils.h"
#include "iree-amd-aie/aie_runtime/iree_aie_runtime.h"
#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "llvm/ADT/StringMap.h"

#define DEBUG_TYPE "iree-amdaie-plan-columns"

namespace mlir::iree_compiler::AMDAIE {

namespace {

/// The function printed under a fixed name: equal for equal designs.
static std::string designSignature(func::FuncOp func) {
  StringAttr name = func.getSymNameAttr();
  func.setSymName("__amdaie_design");
  std::string signature;
  llvm::raw_string_ostream os(signature);
  func->print(os, OpPrintingFlags().useLocalScope());
  func.setSymNameAttr(name);
  return signature;
}

class AMDAIEPlanColumnsPass
    : public impl::AMDAIEPlanColumnsBase<AMDAIEPlanColumnsPass> {
 public:
  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = &getContext();
    llvm::StringMap<int64_t> designIndex;
    DenseSet<Operation *> planned;
    module.walk([&](IREE::Flow::DispatchOp dispatch) {
      IREE::HAL::ExecutableTargetAttr target =
          getDispatchTarget(dispatch, module);
      if (!target) return;
      func::FuncOp func = getDispatchFunc(dispatch, module);
      if (!func || !planned.insert(func).second) return;
      std::optional<AMDAIEDevice> device = getConfigAMDAIEDevice(target);
      std::optional<int64_t> designCols = getConfigNumColumns(target);
      if (!device || !designCols || *designCols <= 0) return;
      int64_t arrayCols = getDeviceModel(*device).columns();
      int64_t slots = arrayCols / *designCols;
      if (slots <= 1) return;
      int64_t index =
          designIndex.try_emplace(designSignature(func), designIndex.size())
              .first->second;
      int64_t offset = (index % slots) * *designCols;
      func->setAttr("amdaie.column_offset",
                    IntegerAttr::get(IntegerType::get(ctx, 64), offset));
    });
  }
};

}  // namespace

std::unique_ptr<Pass> createAMDAIEPlanColumnsPass() {
  return std::make_unique<AMDAIEPlanColumnsPass>();
}

}  // namespace mlir::iree_compiler::AMDAIE
