// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Pads the M, N and K dims of an NPU contraction root up to the target's tile
// multiples before dispatch region formation, keeping the logical shape of
// every value outside the padded group.
//
// Runs right before dispatch region formation, after AMDAIEAnnotateRootDevices
// (which picks the roots placed on the NPU), AMDAIEFoldBiasIntoReduction and
// AMDAIELimitFusedInputs (which settle what the NPU dispatch fuses). Two parts:
//
// 1. Device alignment (`getRootPadding`): for a contraction root on an amd-aie
//    device, the loops to grow and their padded sizes, from the same
//    `getPaddingMultiples` the Flow pad pass uses. Each of the M, N, K groups
//    is padded on its one non-unit loop; a group that is not aligned and has
//    several non-unit loops is not supported.
//
// 2. A device-independent rewrite, the same for every dim: the root and the
//    elementwise epilogue that will be fused into its dispatch are grown along
//    the padded loops, every operand that has such a loop is grown to match
//    (`grow`), and the last value of the group is cropped back to its logical
//    shape with a tensor.extract_slice:
//      %a' = tensor.insert_slice %a into linalg.fill(0, padded shape)
//      %r' = contraction(%a', %w', fill(padded init)) [-> epilogue on %r']
//      %r  = tensor.extract_slice %r'[0, ..][logical shape]
//    A grown K dim adds zeros on both operands, so the extra products are zero
//    and the result does not change (checked: the body must be a plain
//    multiply-accumulate). A grown M / N dim only adds results that the crop
//    drops, so those elements may hold any value; they are zero-filled anyway
//    unless the operand is an empty / fill / constant that can simply be
//    recreated bigger. A constant (a weight) is padded at compile time.
//
// Dispatch region formation then fuses the insert into its producer's dispatch
// when it can (FormDispatchRegions fuses an insert_slice into a fill with the
// producer of its single-use source) and clones the extract_slice into each
// consumer dispatch; otherwise they become copies. Either way the values
// crossing a dispatch boundary keep their logical shape, and the NPU dispatch
// sees the aligned shape it needs. No copy is removed by special patterns
// here; with `reuse-padded`, an operand grown along M / N only that is the crop
// of a tensor of the padded size reads that tensor instead (an optimization,
// off by default).
//
// A root that needs a dim padded that `axes` leaves out, or that this rewrite
// does not support, is left to the Flow pad pass
// (AMDAIEPadContractionDispatches), and so is every root whose crop would
// reach such a root through reshapes / slices: a crop cloned into that
// dispatch would be a partial load of a binding, which the Flow pad pass
// cannot pad. With `emit-remarks` each misaligned root gets a remark saying
// which way it went and why.

#include <map>

#include "iree-amd-aie/Transforms/AMDAIEDispatchRewriteUtils.h"
#include "iree-amd-aie/Transforms/Passes.h"
#include "iree-amd-aie/Transforms/Utils/AMDAIEUtils.h"
#include "iree/compiler/Dialect/Flow/Transforms/RegionOpUtils.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "llvm/ADT/SetVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define DEBUG_TYPE "iree-amdaie-pad-root-contractions"

namespace mlir::iree_compiler::AMDAIE {

namespace {

static constexpr StringLiteral kRootDevice = "dispatch_creation.root_device";

/// A loop of a linalg op grown to `size`. `zero`: the added iterations must
/// read zeros (a reduction loop); otherwise they only produce results that are
/// cropped away.
struct LoopPad {
  unsigned loop;
  int64_t size;
  bool zero;
};

/// A dim of a tensor grown to `size`, `zero` as for LoopPad.
struct DimPad {
  int64_t dim;
  int64_t size;
  bool zero;
};

//===----------------------------------------------------------------------===//
// Device alignment
//===----------------------------------------------------------------------===//

/// The amd-aie executable target of the device `affinity` names, or null.
static IREE::HAL::ExecutableTargetAttr getNpuTarget(
    ModuleOp module, IREE::HAL::DeviceAffinityAttr affinity) {
  auto global = dyn_cast_or_null<IREE::Util::GlobalOpInterface>(
      SymbolTable::lookupNearestSymbolFrom(module, affinity.getDevice()));
  if (!global) return {};
  auto deviceTarget = dyn_cast_or_null<IREE::HAL::DeviceTargetAttr>(
      global.getGlobalInitialValue());
  if (!deviceTarget) return {};
  for (IREE::HAL::ExecutableTargetAttr target :
       deviceTarget.getExecutableTargets())
    if (target.getBackend().getValue() == "amd-aie") return target;
  return {};
}

/// The loops of `loops` whose range is not 1.
static SmallVector<unsigned> getNonUnitLoops(ArrayRef<unsigned> loops,
                                             ArrayRef<int64_t> ranges) {
  return llvm::filter_to_vector(loops,
                                [&](unsigned l) { return ranges[l] != 1; });
}

/// The loops of `root` to grow so that the NPU target can run it: empty if it
/// is aligned already, or failure with the reason in `reason`; `misaligned`
/// tells whether the root needs padding (by someone else, on failure).
static FailureOr<SmallVector<LoopPad>> getRootPadding(
    linalg::LinalgOp root, IREE::HAL::ExecutableTargetAttr target,
    StringRef axes, std::string &reason, bool &misaligned) {
  misaligned = false;
  FailureOr<linalg::ContractionDimensions> dims =
      linalg::inferContractionDims(root);
  if (failed(dims) || root.getNumDpsInputs() != 2 ||
      root.getNumDpsInits() != 1) {
    reason = "not a two-input contraction";
    return failure();
  }
  SmallVector<int64_t> ranges = root.getStaticLoopRanges();
  if (llvm::any_of(ranges, ShapedType::isDynamic)) {
    reason = "dynamic loop range";
    return failure();
  }
  struct Group {
    char axis;
    SmallVector<unsigned> loops;
    int64_t size = 1;
  };
  std::array<Group, 3> groups = {Group{'m', getNonUnitLoops(dims->m, ranges)},
                                 Group{'n', getNonUnitLoops(dims->n, ranges)},
                                 Group{'k', getNonUnitLoops(dims->k, ranges)}};
  for (Group &g : groups)
    for (unsigned l : g.loops) g.size *= ranges[l];

  // The RHS is transposed when its N comes before its K.
  bool transposeB = false;
  AffineMap rhsMap = root.getMatchingIndexingMap(root.getDpsInputOperand(1));
  if (!groups[1].loops.empty() && !groups[2].loops.empty()) {
    std::optional<unsigned> rhsN = rhsMap.getResultPosition(
        getAffineDimExpr(groups[1].loops.front(), root.getContext()));
    std::optional<unsigned> rhsK = rhsMap.getResultPosition(
        getAffineDimExpr(groups[2].loops.front(), root.getContext()));
    transposeB = rhsN && rhsK && *rhsN < *rhsK;
  }
  if (groups[0].size == 1) {
    misaligned = true;  // conservatively: the Flow pass decides
    reason = "M = 1 (the GEMV path pads its own way)";
    return failure();
  }
  std::optional<PaddingMultiples> mult = getPaddingMultiples(
      target, groups[0].size, groups[2].size,
      getElementTypeOrSelf(root.getDpsInputOperand(0)->get().getType()),
      getElementTypeOrSelf(root.getDpsInputOperand(1)->get().getType()),
      getElementTypeOrSelf(root.getDpsInitOperand(0)->get().getType()),
      transposeB, /*gemvCandidate=*/false);
  if (!mult) {
    reason = "no padding multiples for this target";
    return failure();
  }
  std::array<int64_t, 3> multiples = {mult->m, mult->n, mult->k};

  SmallVector<LoopPad> pads;
  for (auto [g, multiple] : llvm::zip_equal(groups, multiples)) {
    if (g.size % multiple == 0) continue;
    misaligned = true;
    std::string what = std::string(1, g.axis) + " = " +
                       std::to_string(g.size) + " (multiple " +
                       std::to_string(multiple) + ")";
    if (!axes.contains(g.axis)) {
      reason = what + " needs padding, but '" + std::string(1, g.axis) +
               "' is not in axes";
      return failure();
    }
    if (g.loops.size() != 1) {
      reason = what + " spans several loops";
      return failure();
    }
    pads.push_back({g.loops.front(),
                    (g.size + multiple - 1) / multiple * multiple,
                    /*zero=*/g.axis == 'k'});
  }
  return pads;
}

//===----------------------------------------------------------------------===//
// Device-independent rewrite
//===----------------------------------------------------------------------===//

/// The position of loop `loop` among the results of `map` if it is a plain dim
/// there and appears in no other result; -1 if it does not appear at all;
/// nullopt if it appears in a compound expression.
static std::optional<int64_t> plainDimPosition(AffineMap map, unsigned loop) {
  int64_t pos = -1;
  for (auto [i, expr] : llvm::enumerate(map.getResults())) {
    if (!expr.isFunctionOfDim(loop)) continue;
    auto dim = dyn_cast<AffineDimExpr>(expr);
    if (!dim || pos != -1) return std::nullopt;
    pos = i;
  }
  return pos;
}

/// True if `op` has one result and every operand that has one of the loops of
/// `pads` has it as a plain dim and a static shape.
static bool canGrow(linalg::LinalgOp op, ArrayRef<LoopPad> pads) {
  if (op->getNumResults() != 1) return false;
  for (OpOperand &operand : op->getOpOperands()) {
    AffineMap map = op.getMatchingIndexingMap(&operand);
    for (const LoopPad &pad : pads) {
      std::optional<int64_t> pos = plainDimPosition(map, pad.loop);
      if (!pos) return false;
      if (*pos < 0) continue;
      auto type = dyn_cast<RankedTensorType>(operand.get().getType());
      if (!type || !type.hasStaticShape()) return false;
    }
  }
  return true;
}

/// The dims of `operand` that `pads` grow.
static SmallVector<DimPad> getDimPads(linalg::LinalgOp op, OpOperand &operand,
                                      ArrayRef<LoopPad> pads) {
  SmallVector<DimPad> dimPads;
  AffineMap map = op.getMatchingIndexingMap(&operand);
  for (const LoopPad &pad : pads) {
    int64_t pos = *plainDimPosition(map, pad.loop);
    if (pos >= 0) dimPads.push_back({pos, pad.size, pad.zero});
  }
  return dimPads;
}

/// `v` stripped of casts, if it is a block argument of `block`.
static BlockArgument castOfArg(Value v, Block *block) {
  while (Operation *def = v.getDefiningOp()) {
    if (!isa<arith::ExtSIOp, arith::ExtUIOp, arith::ExtFOp, arith::TruncFOp,
             arith::SIToFPOp, arith::UIToFPOp>(def))
      return {};
    v = def->getOperand(0);
  }
  auto arg = dyn_cast<BlockArgument>(v);
  return arg && arg.getOwner() == block ? arg : BlockArgument();
}

/// True if the body of contraction `op` is `out + cast(lhs) * cast(rhs)`, so
/// zero inputs on a reduction iteration leave the result unchanged (a body
/// that subtracts a zero point would not).
static bool isPlainMultiplyAccumulate(linalg::LinalgOp op) {
  Block *body = op.getBlock();
  auto yield = cast<linalg::YieldOp>(body->getTerminator());
  if (yield.getNumOperands() != 1) return false;
  Operation *add = yield.getOperand(0).getDefiningOp();
  if (!isa_and_nonnull<arith::AddIOp, arith::AddFOp>(add)) return false;
  BlockArgument out = body->getArgument(2);
  Value mulValue = add->getOperand(0) == out   ? add->getOperand(1)
                   : add->getOperand(1) == out ? add->getOperand(0)
                                               : Value();
  if (!mulValue) return false;
  Operation *mul = mulValue.getDefiningOp();
  if (!isa_and_nonnull<arith::MulIOp, arith::MulFOp>(mul)) return false;
  BlockArgument a = castOfArg(mul->getOperand(0), body);
  BlockArgument b = castOfArg(mul->getOperand(1), body);
  if (!a || !b) return false;
  return (a.getArgNumber() == 0 && b.getArgNumber() == 1) ||
         (a.getArgNumber() == 1 && b.getArgNumber() == 0);
}

/// A reassociation group of a reshape and its one non-unit dim on the expanded
/// side (`expandedType`), if there is exactly one.
static std::optional<int64_t> carrierDim(ReassociationIndicesRef group,
                                         RankedTensorType expandedType) {
  std::optional<int64_t> carrier;
  for (int64_t d : group) {
    if (expandedType.getDimSize(d) == 1) continue;
    if (carrier) return std::nullopt;
    carrier = d;
  }
  return carrier;
}

/// True if folding the body of `op` with every block argument it reads set to
/// zero yields zero: what the op computes where all of its inputs are zero.
static bool bodyFoldsToZero(linalg::LinalgOp op) {
  Block *body = op.getBlock();
  DenseMap<Value, Attribute> values;
  for (BlockArgument arg : body->getArguments()) {
    Type type = arg.getType();
    if (!isa<IntegerType, FloatType, IndexType>(type)) return false;
    values[arg] = Builder(op.getContext()).getZeroAttr(type);
  }
  for (Operation &inner : body->without_terminator()) {
    if (inner.getNumResults() != 1 || inner.getNumRegions() != 0) return false;
    SmallVector<Attribute> operands;
    for (Value operand : inner.getOperands()) {
      Attribute attr = values.lookup(operand);
      if (!attr) {
        // A constant defined inside or outside the body.
        if (!matchPattern(operand, m_Constant(&attr))) return false;
      }
      operands.push_back(attr);
    }
    SmallVector<OpFoldResult> results;
    if (failed(inner.fold(operands, results)) || results.size() != 1)
      return false;
    Attribute result = dyn_cast<Attribute>(results.front());
    if (!result) result = values.lookup(cast<Value>(results.front()));
    if (!result) return false;
    values[inner.getResult(0)] = result;
  }
  auto yield = cast<linalg::YieldOp>(body->getTerminator());
  if (yield.getNumOperands() != 1) return false;
  Attribute out = values.lookup(yield.getOperand(0));
  if (auto i = dyn_cast_or_null<IntegerAttr>(out)) return i.getValue().isZero();
  if (auto f = dyn_cast_or_null<FloatAttr>(out)) return f.getValue().isZero();
  return false;
}

/// True if every element of `v` at index >= `from` along `dim` is provably
/// zero: a zero fill, a slice inserted before `from` into such a tensor, a
/// reshape or head slice of one, or a linalg op that computes zero there
/// because each operand carrying that dim is zero there and either the body
/// folds to zero on zero inputs or it is a plain multiply-accumulate with a
/// zero factor and a zero init.
static bool isZeroFrom(Value v, int64_t dim, int64_t from, int depth = 0) {
  if (depth > 16) return false;
  auto type = dyn_cast<RankedTensorType>(v.getType());
  if (!type || !type.hasStaticShape()) return false;
  if (from >= type.getDimSize(dim)) return true;
  Operation *def = v.getDefiningOp();
  if (!def) return false;
  if (auto fill = dyn_cast<linalg::FillOp>(def))
    return matchPattern(fill.getInputs()[0], m_Zero()) ||
           matchPattern(fill.getInputs()[0], m_AnyZeroFloat());
  if (auto insert = dyn_cast<tensor::InsertSliceOp>(def)) {
    if (!insert.hasUnitStride() || insert.getStaticOffsets()[dim] < 0 ||
        ShapedType::isDynamic(insert.getStaticSizes()[dim]))
      return false;
    if (insert.getStaticOffsets()[dim] + insert.getStaticSizes()[dim] > from)
      return false;
    return isZeroFrom(insert.getDest(), dim, from, depth + 1);
  }
  if (auto slice = dyn_cast<tensor::ExtractSliceOp>(def)) {
    if (!slice.hasUnitStride() || slice.getStaticOffsets()[dim] != 0 ||
        slice.getSourceType().getRank() != type.getRank())
      return false;
    return isZeroFrom(slice.getSource(), dim, from, depth + 1);
  }
  if (auto expand = dyn_cast<tensor::ExpandShapeOp>(def)) {
    for (auto [i, group] : llvm::enumerate(expand.getReassociationIndices()))
      if (llvm::is_contained(group, dim))
        return carrierDim(group, type) == dim &&
               isZeroFrom(expand.getSrc(), i, from, depth + 1);
    return false;
  }
  if (auto collapse = dyn_cast<tensor::CollapseShapeOp>(def)) {
    std::optional<int64_t> carrier = carrierDim(
        collapse.getReassociationIndices()[dim], collapse.getSrcType());
    return carrier && isZeroFrom(collapse.getSrc(), *carrier, from, depth + 1);
  }
  auto op = dyn_cast<linalg::LinalgOp>(def);
  if (!op || op->getNumResults() != 1 || op.getNumDpsInits() != 1) return false;
  auto loopExpr = dyn_cast<AffineDimExpr>(
      op.getMatchingIndexingMap(op.getDpsInitOperand(0)).getResult(dim));
  if (!loopExpr) return false;
  unsigned loop = loopExpr.getPosition();
  // Which operands the body reads that carry the loop, each zero from `from`
  // on (an operand the body does not read, e.g. an empty init, is skipped).
  SmallVector<bool> carried;
  for (OpOperand &operand : op->getOpOperands()) {
    if (!op.payloadUsesValueFromOperand(&operand)) {
      carried.push_back(true);
      continue;
    }
    std::optional<int64_t> pos =
        plainDimPosition(op.getMatchingIndexingMap(&operand), loop);
    if (!pos) return false;
    bool carries = *pos >= 0;
    if (carries && !isZeroFrom(operand.get(), *pos, from, depth + 1))
      return false;
    carried.push_back(carries);
  }
  bool initRead = op.payloadUsesValueFromOperand(op.getDpsInitOperand(0));
  // Every operand read is zero there: what the body gives on zero inputs.
  if (llvm::all_of(carried, [](bool c) { return c; }))
    return bodyFoldsToZero(op);
  // A multiply-accumulate with one zero factor and a zero init.
  return op.getNumDpsInputs() == 2 && isPlainMultiplyAccumulate(op) &&
         (carried[0] || carried[1]) && initRead && carried.back();
}

/// Everything padding one root takes: the root and its loops to grow, then the
/// fused epilogue chain with the loops each of its ops grows, and the value the
/// crop follows.
struct Plan {
  linalg::LinalgOp root;
  SmallVector<LoopPad> rootPads;
  SmallVector<std::pair<linalg::GenericOp, SmallVector<LoopPad>>> chain;
  Value last;
};

class AMDAIEPadRootContractionsPass
    : public impl::AMDAIEPadRootContractionsBase<
          AMDAIEPadRootContractionsPass> {
 public:
  AMDAIEPadRootContractionsPass() = default;
  AMDAIEPadRootContractionsPass(const AMDAIEPadRootContractionsOptions &options)
      : AMDAIEPadRootContractionsBase(options) {}
  void runOnOperation() override;

 private:
  /// `v` grown along `pads`, or null if that cannot be done right after `v`
  /// (a reshape that splits a grown dim): a new empty / fill / constant of the
  /// grown shape (only if it reads as zero where `zero` asks for it), the same
  /// growth done before a reshape that keeps each grown dim in one non-unit
  /// dim, with `reusePadded` the source of a crop that already has the grown
  /// shape, or else `v` inserted into a zero fill placed right after `v`.
  /// Shared by every caller asking for the same growth.
  Value grow(IRRewriter &rewriter, Value v, ArrayRef<DimPad> pads);

  /// `v` inserted into a zero fill of `v` grown along `pads`, at the
  /// rewriter's insertion point.
  Value insertIntoZeroFill(IRRewriter &rewriter, Value v,
                           ArrayRef<DimPad> pads);

  /// Grows `op` in place along `pads`: every operand with a padded loop is
  /// grown, except `grown` (already of the grown shape).
  void growOp(IRRewriter &rewriter, linalg::LinalgOp op,
              ArrayRef<LoopPad> pads, Value grown);

  std::map<std::pair<void *, std::vector<int64_t>>, Value> grownValues;
  // Operands replaced by grown values: once nothing reads them, their
  // reshapes / slices are erased, so that they do not count as a second use of
  // a producer (an insert_slice is fused into its producer's dispatch only
  // when it is the single use).
  SmallVector<Value> replacedOperands;
  SmallVector<IREE::Util::GlobalOp> replacedGlobals;
  int constantCounter = 0;
  int reuseCount = 0;
};

static RankedTensorType getGrownType(RankedTensorType type,
                                     ArrayRef<DimPad> pads) {
  SmallVector<int64_t> shape(type.getShape());
  for (const DimPad &pad : pads) shape[pad.dim] = pad.size;
  return RankedTensorType::get(shape, type.getElementType());
}

Value AMDAIEPadRootContractionsPass::insertIntoZeroFill(
    IRRewriter &rewriter, Value v, ArrayRef<DimPad> pads) {
  auto type = cast<RankedTensorType>(v.getType());
  RankedTensorType grownType = getGrownType(type, pads);
  Location loc = v.getLoc();
  Value zero = arith::ConstantOp::create(
      rewriter, loc, rewriter.getZeroAttr(type.getElementType()));
  Value empty = tensor::EmptyOp::create(rewriter, loc, grownType.getShape(),
                                        type.getElementType());
  Value filled =
      linalg::FillOp::create(rewriter, loc, zero, empty).getResult(0);
  SmallVector<OpFoldResult> offsets(type.getRank(), rewriter.getIndexAttr(0));
  SmallVector<OpFoldResult> sizes =
      getAsIndexOpFoldResult(rewriter.getContext(), type.getShape());
  SmallVector<OpFoldResult> strides(type.getRank(), rewriter.getIndexAttr(1));
  return tensor::InsertSliceOp::create(rewriter, loc, v, filled, offsets, sizes,
                                       strides);
}

Value AMDAIEPadRootContractionsPass::grow(IRRewriter &rewriter, Value v,
                                          ArrayRef<DimPad> pads) {
  std::vector<int64_t> keyPads;
  for (const DimPad &pad : pads) {
    keyPads.push_back(pad.dim);
    keyPads.push_back(pad.size);
    keyPads.push_back(pad.zero);
  }
  auto key = std::make_pair(v.getAsOpaquePointer(), keyPads);
  if (auto it = grownValues.find(key); it != grownValues.end())
    return it->second;

  auto type = cast<RankedTensorType>(v.getType());
  RankedTensorType grownType = getGrownType(type, pads);
  bool anyZero = llvm::any_of(pads, [](const DimPad &p) { return p.zero; });
  Location loc = v.getLoc();

  OpBuilder::InsertionGuard guard(rewriter);
  if (Operation *def = v.getDefiningOp())
    rewriter.setInsertionPointAfter(def);
  else
    rewriter.setInsertionPointToStart(cast<BlockArgument>(v).getOwner());

  Value result;
  auto slice = v.getDefiningOp<tensor::ExtractSliceOp>();
  auto fill = v.getDefiningOp<linalg::FillOp>();
  auto collapse = v.getDefiningOp<tensor::CollapseShapeOp>();
  auto expand = v.getDefiningOp<tensor::ExpandShapeOp>();
  IREE::Util::GlobalOp global;
  DenseElementsAttr constant;
  if (!slice && !fill && !collapse && !expand &&
      !v.getDefiningOp<tensor::EmptyOp>())
    constant = getConstantValue(v, &global);

  // A crop of a tensor that has the grown shape already: with `reusePadded`
  // for M / N only, with `reuseZeroPadded` when the grown part of that tensor
  // is provably zero (so it reads as the zero fill a copy would give).
  bool reusable = slice && slice.getSourceType() == grownType &&
                  slice.hasUnitStride() && slice.hasZeroOffset() &&
                  (reuseLimit < 0 || reuseCount < reuseLimit);
  bool zeroTail =
      reusable && reuseZeroPadded && llvm::all_of(pads, [&](const DimPad &p) {
        return isZeroFrom(slice.getSource(), p.dim, type.getDimSize(p.dim));
      });
  if (reusable && ((reusePadded && !anyZero) || zeroTail)) {
    result = slice.getSource();
    ++reuseCount;
    if (emitRemarks)
      slice->emitRemark("root padding: read the padded tensor the crop comes "
                        "from")
          << (zeroTail ? " (its padded part is zero)" : "");
  } else if (!anyZero && v.getDefiningOp<tensor::EmptyOp>()) {
    result = tensor::EmptyOp::create(rewriter, loc, grownType.getShape(),
                                     type.getElementType());
  } else if (fill && (!anyZero || matchPattern(fill.getInputs()[0], m_Zero()) ||
                      matchPattern(fill.getInputs()[0], m_AnyZeroFloat()))) {
    Value empty = tensor::EmptyOp::create(rewriter, loc, grownType.getShape(),
                                          type.getElementType());
    result = linalg::FillOp::create(rewriter, loc, fill.getInputs(), empty)
                 .getResult(0);
  } else if (constant && constant.isSplat() &&
             (!anyZero || constant.getSplatValue<Attribute>() ==
                              rewriter.getZeroAttr(type.getElementType()))) {
    result = arith::ConstantOp::create(
        rewriter, loc, grownType,
        DenseElementsAttr::get(grownType,
                               constant.getSplatValue<Attribute>()));
  } else if (DenseElementsAttr padded =
                 constant ? padWithZeros(constant, grownType.getShape())
                          : DenseElementsAttr()) {
    // A weight, padded at compile time.
    result = createReplacementConstant(
        rewriter, getOperation(), loc,
        "__root_padded_constant_" + std::to_string(constantCounter++), padded,
        global, replacedGlobals);
  } else if (collapse && collapse.getSrcType().hasStaticShape()) {
    SmallVector<DimPad> srcPads;
    for (const DimPad &pad : pads) {
      std::optional<int64_t> carrier = carrierDim(
          collapse.getReassociationIndices()[pad.dim], collapse.getSrcType());
      if (!carrier) return {};
      srcPads.push_back({*carrier, pad.size, pad.zero});
    }
    Value src = grow(rewriter, collapse.getSrc(), srcPads);
    if (!src) return {};
    result = tensor::CollapseShapeOp::create(
        rewriter, loc, grownType, src, collapse.getReassociationIndices());
  } else if (expand && expand.getSrcType().hasStaticShape()) {
    SmallVector<DimPad> srcPads;
    for (const DimPad &pad : pads) {
      for (auto [i, group] :
           llvm::enumerate(expand.getReassociationIndices())) {
        if (!llvm::is_contained(group, pad.dim)) continue;
        if (carrierDim(group, type) != pad.dim) return {};
        srcPads.push_back({static_cast<int64_t>(i), pad.size, pad.zero});
      }
    }
    Value src = grow(rewriter, expand.getSrc(), srcPads);
    if (!src) return {};
    result = tensor::ExpandShapeOp::create(
        rewriter, loc, grownType, src, expand.getReassociationIndices());
  } else {
    result = insertIntoZeroFill(rewriter, v, pads);
  }
  grownValues[key] = result;
  return result;
}

void AMDAIEPadRootContractionsPass::growOp(IRRewriter &rewriter,
                                           linalg::LinalgOp op,
                                           ArrayRef<LoopPad> pads,
                                           Value grown) {
  SmallVector<std::pair<unsigned, Value>> newOperands;
  for (OpOperand &operand : op->getOpOperands()) {
    if (grown && operand.get() == grown) continue;
    SmallVector<DimPad> dimPads = getDimPads(op, operand, pads);
    if (dimPads.empty()) continue;
    Value v = grow(rewriter, operand.get(), dimPads);
    // A reshape that splits a grown dim cannot be grown before it: copy into
    // a fill right before `op` instead.
    if (!v) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(op);
      v = insertIntoZeroFill(rewriter, operand.get(), dimPads);
    }
    newOperands.push_back({operand.getOperandNumber(), v});
    replacedOperands.push_back(operand.get());
  }
  rewriter.modifyOpInPlace(op, [&] {
    for (auto [number, value] : newOperands) op->setOperand(number, value);
    for (OpResult result : op->getResults())
      result.setType(op.getDpsInitOperand(result.getResultNumber())
                         ->get()
                         .getType());
  });
}

/// Moves `crop` (a zero-offset, unit-stride extract_slice of a grown value)
/// below each collapse_shape user that only folds unit dims of the grown value:
///   collapse(slice(x))  ->  slice(collapse(x))
/// A slice under a collapse is not cloned into the consumer's dispatch, so it
/// would become a copy dispatch of its own; the collapse of the grown value is
/// a free reshape of the producer's result and the slice then becomes a
/// strided load in the consumer. Each group of the reassociation must hold at
/// most one dim of the grown value that is not 1.
static void sinkCropBelowUnitCollapses(RewriterBase &rewriter,
                                       tensor::ExtractSliceOp crop) {
  Value grown = crop.getSource();
  auto grownType = cast<RankedTensorType>(grown.getType());
  ArrayRef<int64_t> cropSizes = crop.getStaticSizes();
  for (Operation *user : llvm::to_vector(crop->getUsers())) {
    auto collapse = dyn_cast<tensor::CollapseShapeOp>(user);
    if (!collapse) continue;
    SmallVector<ReassociationIndices> groups =
        collapse.getReassociationIndices();
    bool unitOnly = llvm::all_of(groups, [&](const ReassociationIndices &g) {
      return llvm::count_if(g, [&](int64_t d) {
               return grownType.getDimSize(d) != 1;
             }) <= 1;
    });
    if (!unitOnly) continue;
    SmallVector<int64_t> collapsedGrown, collapsedSizes;
    for (const ReassociationIndices &g : groups) {
      int64_t grownSize = 1, size = 1;
      for (int64_t d : g) {
        grownSize *= grownType.getDimSize(d);
        size *= cropSizes[d];
      }
      collapsedGrown.push_back(grownSize);
      collapsedSizes.push_back(size);
    }
    rewriter.setInsertionPoint(collapse);
    auto newCollapse = tensor::CollapseShapeOp::create(
        rewriter, collapse.getLoc(),
        RankedTensorType::get(collapsedGrown, grownType.getElementType()),
        grown, groups);
    int64_t rank = collapsedGrown.size();
    auto newCrop = tensor::ExtractSliceOp::create(
        rewriter, collapse.getLoc(), collapse.getResultType(), newCollapse,
        SmallVector<OpFoldResult>(rank, rewriter.getIndexAttr(0)),
        getAsIndexOpFoldResult(rewriter.getContext(), collapsedSizes),
        SmallVector<OpFoldResult>(rank, rewriter.getIndexAttr(1)));
    rewriter.replaceOp(collapse, newCrop.getResult());
  }
  if (crop->use_empty()) rewriter.eraseOp(crop);
}

/// True if a crop of `v` would reach one of `roots` through reshapes and
/// slices only (and so be cloned into that root's dispatch).
static bool reachesRoot(Value v, const llvm::SetVector<Operation *> &roots) {
  SmallVector<Value> worklist = {v};
  while (!worklist.empty()) {
    Value cur = worklist.pop_back_val();
    for (Operation *user : cur.getUsers()) {
      if (roots.contains(user)) return true;
      if (isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp,
              tensor::ExtractSliceOp>(user))
        worklist.push_back(user->getResult(0));
    }
  }
  return false;
}

static std::string describe(ArrayRef<LoopPad> pads, linalg::LinalgOp op) {
  SmallVector<int64_t> ranges = op.getStaticLoopRanges();
  std::string s;
  for (const LoopPad &pad : pads) {
    if (!s.empty()) s += ", ";
    s += "loop " + std::to_string(pad.loop) + " " +
         std::to_string(ranges[pad.loop]) + " -> " + std::to_string(pad.size) +
         (pad.zero ? " (reduction, zero)" : "");
  }
  return s;
}

void AMDAIEPadRootContractionsPass::runOnOperation() {
  ModuleOp module = getOperation();
  IRRewriter rewriter(&getContext());

  SmallVector<linalg::LinalgOp> roots;
  module.walk([&](linalg::LinalgOp op) {
    if (op->hasAttr(kRootDevice) && linalg::isaContractionOpInterface(op))
      roots.push_back(op);
  });

  auto leaveToFlow = [&](linalg::LinalgOp root, const Twine &reason) {
    LLVM_DEBUG(llvm::dbgs() << "left to the Flow pad pass (" << reason
                            << "): " << *root << "\n");
    if (emitRemarks)
      root->emitRemark("root padding: left to the Flow pad pass: ") << reason;
  };

  SmallVector<Plan> plans;
  llvm::SetVector<Operation *> flowPadded;
  for (linalg::LinalgOp root : roots) {
    auto device =
        root->getAttrOfType<IREE::HAL::DeviceAffinityAttr>(kRootDevice);
    IREE::HAL::ExecutableTargetAttr target =
        device ? getNpuTarget(module, device) : nullptr;
    if (!target) continue;
    std::string reason;
    bool misaligned;
    FailureOr<SmallVector<LoopPad>> pads =
        getRootPadding(root, target, axes, reason, misaligned);
    if (failed(pads)) {
      // Only a misaligned root needs the Flow pass.
      if (misaligned) {
        flowPadded.insert(root);
        leaveToFlow(root, reason);
      }
      continue;
    }
    if (pads->empty()) continue;
    if (!canGrow(root, *pads)) {
      flowPadded.insert(root);
      leaveToFlow(root, "a padded loop is not a plain dim of a static operand");
      continue;
    }
    bool padsK = llvm::any_of(*pads, [](const LoopPad &p) { return p.zero; });
    if (padsK && !isPlainMultiplyAccumulate(root)) {
      flowPadded.insert(root);
      leaveToFlow(root, "K padding needs a plain multiply-accumulate body");
      continue;
    }

    Plan plan{root, *pads, {}, root->getResult(0)};
    // The output dims grown (M / N), as positions in the current value.
    SmallVector<DimPad> outPads;
    for (const LoopPad &pad : *pads) {
      if (pad.zero) continue;
      outPads.push_back(
          {*plainDimPosition(
               root.getMatchingIndexingMap(root.getDpsInitOperand(0)),
               pad.loop),
           pad.size, false});
    }
    // The epilogue that will be fused into the root's dispatch grows along
    // the same output dims. A K-only padding leaves the result as it is.
    while (!outPads.empty() && plan.last.hasOneUse()) {
      auto consumer =
          dyn_cast<linalg::GenericOp>(*plan.last.getUsers().begin());
      if (!consumer ||
          consumer.getNumParallelLoops() != consumer.getNumLoops() ||
          !IREE::Flow::isFusableOnDevice(device, consumer))
        break;
      // The loop each grown dim maps to, the same in every operand reading
      // the chain value.
      SmallVector<LoopPad> consumerPads;
      bool ok = true;
      for (const DimPad &pad : outPads) {
        std::optional<unsigned> loop;
        for (OpOperand &operand : consumer->getOpOperands()) {
          if (operand.get() != plan.last) continue;
          auto dim = dyn_cast<AffineDimExpr>(
              consumer.getMatchingIndexingMap(&operand).getResult(pad.dim));
          if (!dim || (loop && *loop != dim.getPosition())) ok = false;
          if (dim) loop = dim.getPosition();
        }
        if (!ok || !loop) {
          ok = false;
          break;
        }
        consumerPads.push_back({*loop, pad.size, false});
      }
      if (!ok || !canGrow(consumer, consumerPads)) break;
      SmallVector<DimPad> nextOutPads;
      AffineMap outMap =
          consumer.getMatchingIndexingMap(consumer.getDpsInitOperand(0));
      for (const LoopPad &pad : consumerPads) {
        std::optional<int64_t> pos = plainDimPosition(outMap, pad.loop);
        if (!pos || *pos < 0) {
          ok = false;
          break;
        }
        nextOutPads.push_back({*pos, pad.size, false});
      }
      if (!ok) break;
      plan.chain.push_back({consumer, consumerPads});
      plan.last = consumer->getResult(0);
      outPads = std::move(nextOutPads);
    }
    plans.push_back(std::move(plan));
  }

  // A root whose crop would be cloned into a Flow-padded root is Flow-padded
  // too, which can in turn exclude the roots feeding it.
  bool changed = true;
  while (changed) {
    changed = false;
    for (Plan &plan : plans) {
      if (!plan.root || !reachesRoot(plan.last, flowPadded)) continue;
      leaveToFlow(plan.root, "its result reaches a root left to the Flow pass");
      flowPadded.insert(plan.root);
      plan.root = nullptr;
      changed = true;
    }
  }

  // Producers come first (walk order), so a root reads the crop of an already
  // padded producer.
  for (Plan &plan : plans) {
    if (!plan.root) continue;
    if (emitRemarks)
      plan.root->emitRemark("root padding: ")
          << describe(plan.rootPads, plan.root) << "; epilogue ops grown: "
          << plan.chain.size();
    auto logicalType = cast<RankedTensorType>(plan.last.getType());
    growOp(rewriter, plan.root, plan.rootPads, Value());
    Value grown = plan.root->getResult(0);
    for (auto &[consumer, pads] : plan.chain) {
      growOp(rewriter, consumer, pads, grown);
      grown = consumer->getResult(0);
    }
    if (grown.getType() == logicalType) continue;  // K only

    // Crop back to the logical shape after the last grown op.
    rewriter.setInsertionPointAfterValue(grown);
    SmallVector<OpFoldResult> offsets(logicalType.getRank(),
                                      rewriter.getIndexAttr(0));
    SmallVector<OpFoldResult> sizes =
        getAsIndexOpFoldResult(rewriter.getContext(), logicalType.getShape());
    SmallVector<OpFoldResult> strides(logicalType.getRank(),
                                      rewriter.getIndexAttr(1));
    auto crop = tensor::ExtractSliceOp::create(rewriter, grown.getLoc(),
                                               logicalType, grown, offsets,
                                               sizes, strides);
    rewriter.replaceAllUsesExcept(grown, crop.getResult(), crop);
    sinkCropBelowUnitCollapses(rewriter, crop);
    LLVM_DEBUG(llvm::dbgs() << "padded " << describe(plan.rootPads, plan.root)
                            << ": " << *plan.root << "\n");
  }
  // Erase what the replaced operands leave unread.
  SmallVector<Operation *> worklist;
  for (Value v : replacedOperands)
    if (Operation *def = v.getDefiningOp()) worklist.push_back(def);
  DenseSet<Operation *> erased;
  while (!worklist.empty()) {
    Operation *op = worklist.pop_back_val();
    if (erased.contains(op) || !isOpTriviallyDead(op)) continue;
    erased.insert(op);
    for (Value operand : op->getOperands())
      if (Operation *def = operand.getDefiningOp()) worklist.push_back(def);
    rewriter.eraseOp(op);
  }
  eraseDeadGlobals(rewriter, module, replacedGlobals);
}

}  // namespace

std::unique_ptr<Pass> createAMDAIEPadRootContractionsPass(
    AMDAIEPadRootContractionsOptions options) {
  return std::make_unique<AMDAIEPadRootContractionsPass>(options);
}

}  // namespace mlir::iree_compiler::AMDAIE
