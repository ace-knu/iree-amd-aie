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
// their name). Each design starts at the target's column count. With `widen`,
// columns the designs leave free go to the design with the most work per
// column (contraction MACs x dispatches / columns), doubling its width, while
// that still fits. The designs are then laid out side by side from column 0:
// `amdaie.column_offset` (and `amdaie.num_cols` when widened) on each function,
// read back by AMDAIEShiftColumns and the lowering strategy in codegen. If the
// designs do not fit the array, the i-th design wraps around to offset
// (i mod slots) * columns and the merge keeps the overlapping ones apart.

#include "iree-amd-aie/Transforms/AMDAIEDispatchRewriteUtils.h"
#include "iree-amd-aie/Transforms/Passes.h"
#include "iree-amd-aie/Transforms/Utils/AMDAIEUtils.h"
#include "iree-amd-aie/aie_runtime/iree_aie_runtime.h"
#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "mlir/Dialect/Linalg/IR/LinalgInterfaces.h"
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

/// Multiply-accumulates of the function's contractions (static loop ranges).
static int64_t contractionMacs(func::FuncOp func) {
  int64_t macs = 0;
  func.walk([&](linalg::LinalgOp op) {
    if (!linalg::isaContractionOpInterface(op)) return;
    int64_t n = 1;
    for (int64_t range : op.getStaticLoopRanges()) {
      if (ShapedType::isDynamic(range)) return;
      n *= range;
    }
    macs += n;
  });
  return macs;
}

struct Design {
  SmallVector<func::FuncOp> funcs;
  int64_t dispatches = 0;
  int64_t macs = 0;
  int64_t cols = 0;
};

class AMDAIEPlanColumnsPass
    : public impl::AMDAIEPlanColumnsBase<AMDAIEPlanColumnsPass> {
 public:
  AMDAIEPlanColumnsPass() = default;
  AMDAIEPlanColumnsPass(const AMDAIEPlanColumnsOptions &options)
      : AMDAIEPlanColumnsBase(options) {}

  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = &getContext();
    llvm::StringMap<size_t> designIndex;
    SmallVector<Design> designs;
    DenseMap<Operation *, size_t> designOfFunc;
    int64_t designCols = 0, arrayCols = 0;
    module.walk([&](IREE::Flow::DispatchOp dispatch) {
      IREE::HAL::ExecutableTargetAttr target =
          getDispatchTarget(dispatch, module);
      if (!target) return;
      func::FuncOp func = getDispatchFunc(dispatch, module);
      if (!func) return;
      auto it = designOfFunc.find(func);
      if (it != designOfFunc.end()) {
        designs[it->second].dispatches++;
        return;
      }
      std::optional<AMDAIEDevice> device = getConfigAMDAIEDevice(target);
      std::optional<int64_t> cols = getConfigNumColumns(target);
      if (!device || !cols || *cols <= 0) return;
      designCols = *cols;
      arrayCols = getDeviceModel(*device).columns();
      auto [entry, inserted] =
          designIndex.try_emplace(designSignature(func), designs.size());
      if (inserted) {
        designs.emplace_back();
        designs.back().macs = contractionMacs(func);
        designs.back().cols = designCols;
      }
      designs[entry->second].funcs.push_back(func);
      designs[entry->second].dispatches++;
      designOfFunc[func] = entry->second;
    });
    if (designs.empty() || (widths.empty() && arrayCols / designCols <= 1))
      return;

    // Explicit widths (experiment): the i-th design gets the i-th width, and
    // the designs fill the array in order, starting a new PDI group at column
    // 0 when the next one does not fit.
    if (!widths.empty()) {
      SmallVector<StringRef> parts;
      StringRef(widths).split(parts, ',', -1, /*KeepEmpty=*/false);
      int64_t offset = 0;
      for (auto [index, design] : llvm::enumerate(designs)) {
        int64_t width = designCols;
        if (index < parts.size() && parts[index].trim().getAsInteger(10, width)) {
          module.emitError("plan-columns: bad width '") << parts[index] << "'";
          return signalPassFailure();
        }
        if (width <= 0 || width > arrayCols) {
          module.emitError("plan-columns: width ")
              << width << " outside the " << arrayCols << "-column array";
          return signalPassFailure();
        }
        if (offset + width > arrayCols) offset = 0;
        for (func::FuncOp func : design.funcs) {
          func->setAttr("amdaie.column_offset",
                        IntegerAttr::get(IntegerType::get(ctx, 64), offset));
          if (width != designCols)
            func->setAttr("amdaie.num_cols",
                          IntegerAttr::get(IntegerType::get(ctx, 64), width));
        }
        offset += width;
      }
      return;
    }

    int64_t used = designCols * designs.size();
    if (widen && used <= arrayCols) {
      // Double the widest-working design while the doubled width still fits.
      while (true) {
        Design *best = nullptr;
        for (Design &d : designs) {
          if (used + d.cols > arrayCols || d.macs == 0) continue;
          if (!best || d.macs * d.dispatches * best->cols >
                           best->macs * best->dispatches * d.cols)
            best = &d;
        }
        if (!best) break;
        used += best->cols;
        best->cols *= 2;
      }
    }

    int64_t slots = arrayCols / designCols;
    int64_t offset = 0;
    for (auto [index, design] : llvm::enumerate(designs)) {
      int64_t designOffset = used <= arrayCols
                                 ? offset
                                 : (int64_t(index) % slots) * designCols;
      offset += design.cols;
      for (func::FuncOp func : design.funcs) {
        func->setAttr("amdaie.column_offset",
                      IntegerAttr::get(IntegerType::get(ctx, 64), designOffset));
        if (design.cols != designCols)
          func->setAttr("amdaie.num_cols",
                        IntegerAttr::get(IntegerType::get(ctx, 64), design.cols));
      }
    }
  }
};

}  // namespace

std::unique_ptr<Pass> createAMDAIEPlanColumnsPass(
    AMDAIEPlanColumnsOptions options) {
  return std::make_unique<AMDAIEPlanColumnsPass>(options);
}

}  // namespace mlir::iree_compiler::AMDAIE
