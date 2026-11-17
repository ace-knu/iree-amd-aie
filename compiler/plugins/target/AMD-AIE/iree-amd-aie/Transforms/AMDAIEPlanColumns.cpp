// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Gives each distinct NPU dispatch design a column range of the array, so the
// designs can share PDIs (see `--iree-amdaie-merge-pdis` in the target
// backend) and the hardware context does not reload the array between them.
//
// Runs in the Flow phase, once every dispatch carries its `stream.affinity`.
// Two dispatch functions are the same design when they print the same (up to
// their name, and with `liftConstants` up to their scalar f32 constants, which
// AMDAIELiftCoreConstants moves out of the core code). Each function gets `amdaie.column_offset` (and
// `amdaie.num_cols`), read back by AMDAIEShiftColumns and the lowering
// strategy in codegen. Modes, in order of precedence:
//   widths - explicit column count per design (experiment).
//   autoPlan - the cost function of
//              docs/2026-11-16_npu_fixed_cost_and_cost_function.md: per-design
//              time T_d(w) from a measured table or a roofline, a reload
//              L(c) = 0.06 + 0.24 c ms per entry into a PDI group of c columns,
//              and a DP over contiguous groups of designs (in order of first
//              dispatch) with a knapsack for the widths inside a group.
//   widen - one group; free columns double the busiest design's width.
//   default - one group at the target's column count per design.

#include "iree-amd-aie/Transforms/AMDAIEDispatchRewriteUtils.h"
#include "iree-amd-aie/Transforms/Passes.h"
#include "iree-amd-aie/Transforms/Utils/AMDAIEUtils.h"
#include "iree-amd-aie/aie_runtime/iree_aie_runtime.h"
#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "mlir/Dialect/Linalg/IR/LinalgInterfaces.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

#include <regex>

#define DEBUG_TYPE "iree-amdaie-plan-columns"

namespace mlir::iree_compiler::AMDAIE {

namespace {

constexpr int64_t kWidths[] = {1, 2, 4, 8};
constexpr double kInf = std::numeric_limits<double>::infinity();

// Roofline fit to the bf16 column sweep (docs/2026-11-16_...): ms, GMAC/ms and
// GB/ms per column, column-scaling exponent.
constexpr double kT0 = 0.1, kPeak = 0.2, kWeightBw = 0.004, kActBw = 0.008,
                 kScale = 0.8;

/// PDI reload (ms) when execution enters a group of `cols` columns.
static double reloadMs(int64_t cols) { return 0.06 + 0.24 * cols; }

/// The function printed under a fixed name: equal for equal designs. With
/// `ignoreF32Constants`, scalar f32 constant values are left out.
static std::string designSignature(func::FuncOp func,
                                   bool ignoreF32Constants) {
  StringAttr name = func.getSymNameAttr();
  func.setSymName("__amdaie_design");
  std::string signature;
  llvm::raw_string_ostream os(signature);
  func->print(os, OpPrintingFlags().useLocalScope());
  func.setSymNameAttr(name);
  if (ignoreF32Constants) {
    static const std::regex f32Constant(
        R"(arith\.constant [^:\n]+ : f32\b)");
    signature =
        std::regex_replace(signature, f32Constant, "arith.constant ? : f32");
  }
  return signature;
}

static int64_t staticBytes(Type type) {
  auto shaped = dyn_cast<ShapedType>(type);
  if (!shaped || !shaped.hasStaticShape()) return 0;
  return shaped.getNumElements() *
         llvm::divideCeil(shaped.getElementTypeBitWidth(), 8);
}

struct Design {
  SmallVector<func::FuncOp> funcs;
  int64_t dispatches = 0;
  // The (largest) contraction: problem size and operand bytes.
  int64_t m = 0, n = 0, k = 0, macs = 0;
  int64_t lhsBytes = 0, rhsBytes = 0, outBytes = 0;
  int64_t cols = 0;
};

/// Fills the contraction shape of `design` from `func` (largest by MACs).
static void analyzeContraction(func::FuncOp func, Design &design) {
  func.walk([&](linalg::LinalgOp op) {
    if (!linalg::isaContractionOpInterface(op) || op.getNumDpsInputs() != 2)
      return;
    FailureOr<linalg::ContractionDimensions> dims =
        linalg::inferContractionDims(op);
    if (failed(dims)) return;
    SmallVector<int64_t> ranges = op.getStaticLoopRanges();
    auto product = [&](ArrayRef<unsigned> loops) {
      int64_t p = 1;
      for (unsigned l : loops) p *= ranges[l];
      return p;
    };
    if (llvm::any_of(ranges, ShapedType::isDynamic)) return;
    int64_t m = product(dims->batch) * product(dims->m);
    int64_t n = product(dims->n), k = product(dims->k);
    if (m * n * k <= design.macs) return;
    design.m = m, design.n = n, design.k = k, design.macs = m * n * k;
    design.lhsBytes = staticBytes(op.getDpsInputOperand(0)->get().getType());
    design.rhsBytes = staticBytes(op.getDpsInputOperand(1)->get().getType());
    design.outBytes = staticBytes(op->getResult(0).getType());
  });
}

/// Measured steady times (ms) by "MxKxN" and width, from JSON files holding
/// arrays of {"m", "k", "n", "1", "2", "4", "8"} (null = does not run).
using CostTable = llvm::StringMap<std::array<double, 4>>;

static FailureOr<CostTable> loadCostTable(StringRef paths, Operation *op) {
  CostTable table;
  SmallVector<StringRef> files;
  paths.split(files, ',', -1, /*KeepEmpty=*/false);
  for (StringRef file : files) {
    auto buffer = llvm::MemoryBuffer::getFile(file.trim());
    if (!buffer) {
      op->emitError("plan-columns: cannot read cost table ") << file;
      return failure();
    }
    llvm::Expected<llvm::json::Value> json =
        llvm::json::parse((*buffer)->getBuffer());
    if (!json || !json->getAsArray()) {
      if (!json) llvm::consumeError(json.takeError());
      op->emitError("plan-columns: cost table is not a JSON array: ") << file;
      return failure();
    }
    for (const llvm::json::Value &row : *json->getAsArray()) {
      const llvm::json::Object *obj = row.getAsObject();
      if (!obj) continue;
      std::optional<int64_t> m = obj->getInteger("m"), k = obj->getInteger("k"),
                             n = obj->getInteger("n");
      if (!m || !k || !n) continue;
      std::array<double, 4> times;
      for (auto [i, w] : llvm::enumerate(kWidths)) {
        std::optional<double> t = obj->getNumber(std::to_string(w));
        times[i] = t ? *t : kInf;
      }
      table[(Twine(*m) + "x" + Twine(*k) + "x" + Twine(*n)).str()] = times;
    }
  }
  return table;
}

/// Steady time (ms) of one dispatch of `design` on `width` columns.
static double designTime(const Design &design, int64_t width,
                         const CostTable &table) {
  if (design.macs == 0) return kT0;
  auto it = table.find((Twine(design.m) + "x" + Twine(design.k) + "x" +
                        Twine(design.n))
                           .str());
  unsigned index = llvm::find(kWidths, width) - std::begin(kWidths);
  if (it != table.end()) return it->second[index];
  double w = std::pow(double(width), kScale);
  double wAct = std::pow(double(std::min<int64_t>(width, 2)), kScale);
  return kT0 + std::max({design.macs / 1e9 / (kPeak * w),
                         design.rhsBytes / 1e9 / (kWeightBw * w),
                         (design.lhsBytes + design.outBytes) / 1e9 /
                             (kActBw * wAct)});
}

class AMDAIEPlanColumnsPass
    : public impl::AMDAIEPlanColumnsBase<AMDAIEPlanColumnsPass> {
 public:
  AMDAIEPlanColumnsPass() = default;
  AMDAIEPlanColumnsPass(const AMDAIEPlanColumnsOptions &options)
      : AMDAIEPlanColumnsBase(options) {}

  void runOnOperation() override;

 private:
  /// Cost-function plan: sets `cols` of every design and returns the column
  /// offset of each (groups restart at column 0).
  FailureOr<SmallVector<int64_t>> planByCost(MutableArrayRef<Design> designs,
                                           ArrayRef<size_t> sequence,
                                           int64_t arrayCols);
};

FailureOr<SmallVector<int64_t>> AMDAIEPlanColumnsPass::planByCost(
    MutableArrayRef<Design> designs, ArrayRef<size_t> sequence,
    int64_t arrayCols) {
  FailureOr<CostTable> table = loadCostTable(costTable, getOperation());
  if (failed(table)) return failure();
  size_t numDesigns = designs.size();
  SmallVector<int64_t> widths;
  for (int64_t w : kWidths)
    if (w <= arrayCols) widths.push_back(w);

  // Times entering the group of designs [i, j) in the cyclic dispatch order.
  auto entries = [&](size_t i, size_t j) {
    int64_t count = 0;
    for (size_t p = 0; p < sequence.size(); ++p) {
      size_t cur = sequence[p];
      size_t prev = sequence[(p + sequence.size() - 1) % sequence.size()];
      bool curIn = cur >= i && cur < j, prevIn = prev >= i && prev < j;
      count += curIn && !prevIn;
    }
    return count;
  };

  // Group [i, j): knapsack over the widths, then the best total column count
  // including the reload for entering it. Returns cost and widths.
  auto groupPlan = [&](size_t i, size_t j)
      -> std::pair<double, SmallVector<int64_t>> {
    // best[c] = min compute time of designs [i, x) using exactly c columns.
    SmallVector<double> best(arrayCols + 1, kInf);
    SmallVector<SmallVector<int64_t>> choice(arrayCols + 1);
    best[0] = 0;
    for (size_t d = i; d < j; ++d) {
      SmallVector<double> next(arrayCols + 1, kInf);
      SmallVector<SmallVector<int64_t>> nextChoice(arrayCols + 1);
      for (int64_t c = 0; c <= arrayCols; ++c) {
        if (best[c] == kInf) continue;
        for (int64_t w : widths) {
          if (c + w > arrayCols) continue;
          double t = designs[d].dispatches * designTime(designs[d], w, *table);
          if (best[c] + t < next[c + w]) {
            next[c + w] = best[c] + t;
            nextChoice[c + w] = choice[c];
            nextChoice[c + w].push_back(w);
          }
        }
      }
      best = std::move(next);
      choice = std::move(nextChoice);
    }
    int64_t enter = entries(i, j);
    double cost = kInf;
    SmallVector<int64_t> picked;
    for (int64_t c = 1; c <= arrayCols; ++c) {
      double total = best[c] + enter * reloadMs(c);
      if (total < cost) cost = total, picked = choice[c];
    }
    return {cost, picked};
  };

  // DP over contiguous groups: plan[j] = best cost of designs [0, j).
  SmallVector<double> plan(numDesigns + 1, kInf);
  SmallVector<size_t> start(numDesigns + 1, 0);
  SmallVector<SmallVector<int64_t>> groupWidths(numDesigns + 1);
  plan[0] = 0;
  for (size_t j = 1; j <= numDesigns; ++j) {
    for (size_t i = j; i-- > 0 && j - i <= size_t(arrayCols);) {
      auto [cost, ws] = groupPlan(i, j);
      if (plan[i] + cost < plan[j]) {
        plan[j] = plan[i] + cost;
        start[j] = i;
        groupWidths[j] = ws;
      }
    }
  }
  if (plan[numDesigns] == kInf) {
    getOperation().emitError("plan-columns: no feasible column plan");
    return failure();
  }
  SmallVector<int64_t> offsets(numDesigns, 0);
  for (size_t j = numDesigns; j > 0; j = start[j]) {
    int64_t offset = 0;
    for (auto [d, w] : llvm::zip_equal(
             llvm::seq<size_t>(start[j], j), groupWidths[j])) {
      designs[d].cols = w;
      offsets[d] = offset;
      offset += w;
    }
  }
  LLVM_DEBUG(llvm::dbgs() << "plan-columns: predicted NPU time "
                          << plan[numDesigns] << " ms\n");
  return offsets;
}

void AMDAIEPlanColumnsPass::runOnOperation() {
  ModuleOp module = getOperation();
  MLIRContext *ctx = &getContext();
  llvm::StringMap<size_t> designIndex;
  SmallVector<Design> designs;
  DenseMap<Operation *, size_t> designOfFunc;
  SmallVector<size_t> sequence;  // design of each NPU dispatch, in order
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
      sequence.push_back(it->second);
      return;
    }
    std::optional<AMDAIEDevice> device = getConfigAMDAIEDevice(target);
    std::optional<int64_t> cols = getConfigNumColumns(target);
    if (!device || !cols || *cols <= 0) return;
    designCols = *cols;
    arrayCols = getDeviceModel(*device).columns();
    auto [entry, inserted] =
        designIndex.try_emplace(designSignature(func, liftConstants),
                                    designs.size());
    if (inserted) {
      designs.emplace_back();
      designs.back().cols = designCols;
      analyzeContraction(func, designs.back());
    }
    designs[entry->second].funcs.push_back(func);
    designs[entry->second].dispatches++;
    designOfFunc[func] = entry->second;
    sequence.push_back(entry->second);
  });
  if (designs.empty()) return;

  auto setAttrs = [&](ArrayRef<int64_t> offsets, bool alwaysWidth) {
    for (auto [design, offset] : llvm::zip_equal(designs, offsets)) {
      for (func::FuncOp func : design.funcs) {
        func->setAttr("amdaie.column_offset",
                      IntegerAttr::get(IntegerType::get(ctx, 64), offset));
        if (alwaysWidth || design.cols != designCols)
          func->setAttr("amdaie.num_cols", IntegerAttr::get(
                                               IntegerType::get(ctx, 64),
                                               design.cols));
      }
    }
  };

  // Explicit widths (experiment): the designs fill the array in order,
  // starting a new PDI group at column 0 when the next one does not fit.
  if (!widths.empty()) {
    SmallVector<StringRef> parts;
    StringRef(widths).split(parts, ',', -1, /*KeepEmpty=*/false);
    SmallVector<int64_t> offsets;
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
      design.cols = width;
      offsets.push_back(offset);
      offset += width;
    }
    return setAttrs(offsets, /*alwaysWidth=*/false);
  }

  if (autoPlan) {
    FailureOr<SmallVector<int64_t>> offsets =
        planByCost(designs, sequence, arrayCols);
    if (failed(offsets)) return signalPassFailure();
    return setAttrs(*offsets, /*alwaysWidth=*/true);
  }

  if (arrayCols / designCols <= 1) return;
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
  // Side by side from column 0 if they fit; otherwise the i-th design wraps
  // around and the merge keeps the overlapping ones apart.
  int64_t slots = arrayCols / designCols;
  SmallVector<int64_t> offsets;
  int64_t offset = 0;
  for (auto [index, design] : llvm::enumerate(designs)) {
    offsets.push_back(used <= arrayCols
                          ? offset
                          : (int64_t(index) % slots) * designCols);
    offset += design.cols;
  }
  setAttrs(offsets, /*alwaysWidth=*/false);
}

}  // namespace

std::unique_ptr<Pass> createAMDAIEPlanColumnsPass(
    AMDAIEPlanColumnsOptions options) {
  return std::make_unique<AMDAIEPlanColumnsPass>(options);
}

}  // namespace mlir::iree_compiler::AMDAIE
