// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// K-fold: fold the per-output bias of an NPU contraction into its reduction
// (K) dimension, so that the dispatch formed around it reads two tensors (the
// activation and the weight) instead of three. An AIE2P core tile has two
// input DMA channels; a third tensor input fails to lower.
//
//   y = epilogue(acc + bias)        acc = sum_k x[.., k] * w[k, ..]
// becomes
//   y = epilogue(acc')              acc' = sum_k' x'[.., k'] * w'[k', ..]
//   x' = pad(x, B columns of 1 at the end of K)
//   w' = [w ; r_0 ; ... ; r_{B-1}]  with  sum_j r_j[n] = bias[n] in acc units
//
// Runs right after AMDAIEAnnotateRootDevices (pre-FormDispatchRegions hook):
// only a contraction whose root device is set, and only when its epilogue
// would be fused into that device's dispatch. Applies when all of these hold
// (otherwise nothing changes and the bias stays a separate input):
//   - the contraction has one reduction loop, projected-permutation maps, a
//     constant operand (the weight: an arith.constant or an immutable global
//     with an initial value, possibly behind reshapes) and its result is used
//     once;
//   - the activation is produced by a linalg op, possibly behind reshapes that
//     keep K a dimension of its own: the pad goes right after that op and
//     joins its dispatch; or, with `standalone-pad`, its K is several dims
//     merged by a collapse_shape (an im2col convolution): the pad is a host
//     dispatch of its own (`padPlacement`).
//     Otherwise (a function argument, ...) the pad would be a dispatch of its
//     own that saves none, and the bias is not folded. The producer must not
//     itself end up in a dispatch on the contraction's device (e.g. FC1's
//     epilogue feeding FC2): the NPU codegen does not handle a pad in its
//     dispatch;
//   - the epilogue is a single all-parallel linalg.generic that reads the
//     accumulator chain and a constant bias indexed by loops of the weight,
//     and whose body adds the bias to the accumulator value; it may read
//     other tensors too (e.g. a residual added after the bias), which stay
//     its inputs. Whether the dispatch can then take them all is decided
//     afterwards (AMDAIELimitFusedInputs);
//   - integer (i8 x i8 -> i32, sign-extended): between the contraction and
//     the bias add there is exactly one requantization round trip
//     acc -> acc * s_acc -> quantize(s, zp) -> dequantize(s, zp) (an i8
//     generic followed by its dequantization in the epilogue, same s and zp).
//     The round trip is dropped: the bias is added to acc before the single
//     remaining quantization. This is the only numerical change: one rounding
//     and clamp step less. The bias becomes round(bias / s_acc) in acc units,
//     split over B int8 rows (|row| <= 127), B = ceil(max|bias| / 127);
//   - integer with the bias added to the accumulator directly (an i32 constant
//     in acc units, as a QDQ convolution has it): split over B int8 rows
//     as above, exactly;
//   - float (f32 x f32 -> f32, or bf16/f16 operands with an f32 accumulator):
//     the bias is added to the accumulator directly; B = 1 and the weight row
//     is the bias itself, rounded to the weight element type (to nearest even).
//     Exact up to summation order for f32; for bf16/f16 the bias picks up the
//     same rounding the demoted weights already have, as in the Flow-phase
//     fold on dev (AMDAIEFoldBiasIntoContractionDispatches).
// Contractions that share an activation get the same B (the largest), so the
// padded activation is shared too. Contractions of the same shape (the same
// projection in every layer) get the same padded K as well, so that they stay
// one design (one core program, one PDI) though their biases need different
// B. The new K is rounded up to the pack-peel
// reduction tile (the K multiple AMDAIEPadContractionDispatches pads
// contractions to, so that pass has nothing left to pad on K): the extra
// columns are 1 in the activation and 0 in the weight, so they add
// nothing. The pad is marked fusable on the contraction's device;
// FormDispatchRegions fuses such a pad into its producer's dispatch even when
// the producer has other consumers (the dispatch then also yields the padded
// result).

#include "iree-amd-aie/Transforms/Passes.h"
#include "iree-amd-aie/Transforms/Utils/AMDAIEUtils.h"
#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/Flow/Transforms/RegionOpUtils.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/IR/LinalgInterfaces.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Utils/Utils.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/DialectResourceBlobManager.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringMap.h"

#include <cmath>

#define DEBUG_TYPE "iree-amdaie-fold-bias-into-reduction"

namespace mlir::iree_compiler::AMDAIE {

namespace {

static constexpr StringLiteral kRootDevice = "dispatch_creation.root_device";

/// The constant data `value` is defined by: an arith.constant or an immutable
/// util.global with an initial value (e.g. a hoisted weight), looking through
/// reshapes (which keep the row-major element order). Null otherwise.
static ElementsAttr getConstantData(Value value) {
  while (true) {
    if (auto expand = value.getDefiningOp<tensor::ExpandShapeOp>()) {
      value = expand.getSrc();
    } else if (auto collapse =
                   value.getDefiningOp<tensor::CollapseShapeOp>()) {
      value = collapse.getSrc();
    } else {
      break;
    }
  }
  if (auto constOp = value.getDefiningOp<arith::ConstantOp>())
    return dyn_cast<ElementsAttr>(constOp.getValue());
  auto loadOp = value.getDefiningOp<IREE::Util::GlobalLoadOpInterface>();
  if (!loadOp || !loadOp.isGlobalImmutable()) return {};
  auto globalOp = dyn_cast_or_null<IREE::Util::GlobalOpInterface>(
      SymbolTable::lookupNearestSymbolFrom(loadOp, loadOp.getGlobalAttr()));
  if (!globalOp) return {};
  return dyn_cast_or_null<ElementsAttr>(globalOp.getGlobalInitialValue());
}

/// Values of constant data of element type T (dense or dense_resource), in
/// row-major order.
template <typename T>
static std::optional<SmallVector<T>> readConstant(Value value) {
  ElementsAttr attr = getConstantData(value);
  if (!attr) return std::nullopt;
  auto type = dyn_cast<RankedTensorType>(attr.getType());
  if (!type || !type.hasStaticShape()) return std::nullopt;
  if (auto dense = dyn_cast<DenseElementsAttr>(attr)) {
    // 16-bit float data (bf16, f16) is read as its bit patterns.
    if constexpr (std::is_same_v<T, uint16_t>) {
      if (!isa<FloatType>(type.getElementType())) return std::nullopt;
      SmallVector<T> values;
      for (APFloat v : dense.getValues<APFloat>())
        values.push_back(
            static_cast<uint16_t>(v.bitcastToAPInt().getZExtValue()));
      return values;
    }
    return SmallVector<T>(dense.getValues<T>());
  }
  if (auto resource = dyn_cast<DenseResourceElementsAttr>(attr)) {
    AsmResourceBlob *blob = resource.getRawHandle().getBlob();
    if (!blob) return std::nullopt;
    ArrayRef<char> data = blob->getData();
    if (data.size() != type.getNumElements() * sizeof(T)) return std::nullopt;
    SmallVector<T> values(type.getNumElements());
    std::memcpy(values.data(), data.data(), data.size());
    return values;
  }
  return std::nullopt;
}

/// The float value of a scalar arith.constant, if `value` is one.
static std::optional<APFloat> getScalarFloat(Value value) {
  auto constOp = value.getDefiningOp<arith::ConstantOp>();
  if (!constOp) return std::nullopt;
  if (auto attr = dyn_cast<FloatAttr>(constOp.getValue()))
    return attr.getValue();
  return std::nullopt;
}

static bool isAllParallelGeneric(linalg::GenericOp op) {
  return op.getNumLoops() == op.getNumParallelLoops();
}

/// The one other operand of a binary op `op` besides `value`, or null.
static Value otherOperand(Operation *op, Value value) {
  if (op->getNumOperands() != 2) return {};
  if (op->getOperand(0) == value) return op->getOperand(1);
  if (op->getOperand(1) == value) return op->getOperand(0);
  return {};
}

/// The single user of `value`, or null.
static Operation *singleUser(Value value) {
  if (!value.hasOneUse()) return nullptr;
  return *value.getUsers().begin();
}

/// Scale and zero point of the requantization `q = fptosi(clamp(round(x / s)
/// + zp))` that starts at `x` in a generic body, or nullopt.
struct QuantParams {
  APFloat scale;
  std::optional<APFloat> zeroPoint;
};
static std::optional<QuantParams> matchQuantize(Value x) {
  auto div = dyn_cast_or_null<arith::DivFOp>(singleUser(x));
  if (!div || div.getLhs() != x) return std::nullopt;
  std::optional<APFloat> scale = getScalarFloat(div.getRhs());
  if (!scale) return std::nullopt;
  auto round = dyn_cast_or_null<math::RoundEvenOp>(singleUser(div));
  if (!round) return std::nullopt;
  std::optional<APFloat> zeroPoint;
  if (auto add = dyn_cast_or_null<arith::AddFOp>(singleUser(round))) {
    zeroPoint = getScalarFloat(otherOperand(add, round));
    if (!zeroPoint) return std::nullopt;
  }
  return QuantParams{*scale, zeroPoint};
}

/// Scale and zero point of the dequantization `(sitofp(q) - zp) * s` that
/// starts at the i8 block argument `q`; sets `result` to its last value.
static std::optional<QuantParams> matchDequantize(Value q, Value &result) {
  auto toFloat = dyn_cast_or_null<arith::SIToFPOp>(singleUser(q));
  if (!toFloat) return std::nullopt;
  Value current = toFloat;
  std::optional<APFloat> zeroPoint;
  if (auto sub = dyn_cast_or_null<arith::SubFOp>(singleUser(current))) {
    if (sub.getLhs() != current) return std::nullopt;
    zeroPoint = getScalarFloat(sub.getRhs());
    if (!zeroPoint) return std::nullopt;
    current = sub;
  }
  auto mul = dyn_cast_or_null<arith::MulFOp>(singleUser(current));
  if (!mul) return std::nullopt;
  std::optional<APFloat> scale = getScalarFloat(otherOperand(mul, current));
  if (!scale) return std::nullopt;
  result = mul;
  return QuantParams{*scale, zeroPoint};
}

static bool sameZeroPoint(const std::optional<APFloat> &a,
                          const std::optional<APFloat> &b) {
  auto isZero = [](const std::optional<APFloat> &z) {
    return !z || z->isZero();
  };
  if (isZero(a) || isZero(b)) return isZero(a) && isZero(b);
  return a->bitwiseIsEqual(*b);
}

/// A contraction whose bias can be folded, with everything needed to rewrite
/// it.
struct Candidate {
  linalg::LinalgOp contraction;
  unsigned activationIdx, weightIdx;
  unsigned kLoop;
  int64_t activationKDim, weightKDim;
  // Integer case: the requantizing generic and the ops computing acc * s_acc
  // in it (to recompute on the folded accumulator).
  linalg::GenericOp requant;
  SmallVector<Operation *> accScaleOps;
  Value accScaled;
  double accScale = 1.0;
  // The epilogue and, in its body, the block argument carrying the
  // accumulator chain, the bias argument and the add.
  linalg::GenericOp epilogue;
  unsigned chainInputIdx, biasInputIdx;
  // The bias add: an arith.addf, or (integer, `directBias`) an arith.addi.
  Operation *biasAdd = nullptr;
  // Integer: the bias is an i32 constant added to the accumulator itself (no
  // requantization in between), so it is already in acc units and folds
  // exactly.
  bool directBias = false;
  // The activation's ones pad is a host dispatch of its own (see
  // `padPlacement`).
  bool standalonePad = false;
  bool inDispatchPad = false;
  // For each bias dim, the contraction loop it varies with.
  SmallVector<unsigned> biasLoops;
  bool isInteger;
  // Float case: the weight element type (f32, bf16 or f16).
  FloatType weightFloatType;
  // Bias in acc units (integer) or as is (float), and the rows it needs.
  SmallVector<int64_t> biasInt;
  SmallVector<float> biasFloat;
  int64_t rows = 0;
};

/// Matches the epilogue body: the chain argument reaches the bias add only
/// through `chainValue` (the argument itself or its dequantization), and the
/// add's other operand is another input argument, the bias (its input number
/// goes to `c.biasInputIdx`). Every op depending on the chain argument is on
/// the path to the add.
static bool matchBiasAdd(linalg::GenericOp epilogue, unsigned chainIdx,
                         Value chainValue, Candidate &c) {
  Block *body = epilogue.getBody();
  Value chainArg = body->getArgument(chainIdx);
  Operation *add = singleUser(chainValue);
  if (!add || !(c.directBias ? isa<arith::AddIOp>(add)
                             : isa<arith::AddFOp>(add)))
    return false;
  auto biasArg = dyn_cast<BlockArgument>(otherOperand(add, chainValue));
  if (!biasArg || biasArg.getOwner() != body ||
      biasArg.getArgNumber() >= epilogue.getNumDpsInputs() ||
      biasArg.getArgNumber() == chainIdx || !biasArg.hasOneUse())
    return false;
  c.biasInputIdx = biasArg.getArgNumber();
  // Nothing else may read the chain: every op depending on the chain argument
  // must lie on the path to the add.
  llvm::SetVector<Operation *> dependents;
  SmallVector<Value> worklist = {chainArg};
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    for (Operation *user : v.getUsers()) {
      if (user == add) continue;
      if (!dependents.insert(user)) continue;
      llvm::append_range(worklist, user->getResults());
    }
  }
  for (Operation *op : dependents)
    for (Value result : op->getResults())
      for (Operation *user : result.getUsers())
        if (user != add && !dependents.contains(user)) return false;
  c.biasAdd = add;
  return true;
}

/// Checks that `contraction` and its consumers have the shape described at the
/// top of the file and fills `c`.
static bool matchCandidate(linalg::LinalgOp contraction, Candidate &c) {
  Attribute device = contraction->getAttr(kRootDevice);
  if (!device || contraction->getNumResults() != 1 ||
      contraction.getNumDpsInputs() != 2 || contraction.getNumDpsInits() != 1 ||
      !linalg::isaContractionOpInterface(contraction) ||
      !contraction.hasPureTensorSemantics())
    return false;
  if (!llvm::all_of(contraction.getIndexingMapsArray(),
                    [](AffineMap m) { return m.isProjectedPermutation(); }))
    return false;
  FailureOr<linalg::ContractionDimensions> dims =
      linalg::inferContractionDims(contraction);
  if (failed(dims) || dims->k.size() != 1) return false;
  c.contraction = contraction;
  c.kLoop = dims->k.front();

  // The weight is the constant operand.
  OpOperand *lhs = contraction.getDpsInputOperand(0);
  OpOperand *rhs = contraction.getDpsInputOperand(1);
  bool lhsConst = getConstantData(lhs->get()) != nullptr;
  bool rhsConst = getConstantData(rhs->get()) != nullptr;
  if (lhsConst == rhsConst) return false;
  c.weightIdx = rhsConst ? 1 : 0;
  c.activationIdx = 1 - c.weightIdx;
  auto kDimOf = [&](unsigned idx) -> int64_t {
    AffineMap map =
        contraction.getMatchingIndexingMap(contraction.getDpsInputOperand(idx));
    std::optional<unsigned> pos = map.getResultPosition(
        getAffineDimExpr(c.kLoop, contraction.getContext()));
    return pos ? static_cast<int64_t>(*pos) : -1;
  };
  c.activationKDim = kDimOf(c.activationIdx);
  c.weightKDim = kDimOf(c.weightIdx);
  auto activationType = dyn_cast<RankedTensorType>(
      contraction.getDpsInputOperand(c.activationIdx)->get().getType());
  auto weightType = dyn_cast<RankedTensorType>(
      contraction.getDpsInputOperand(c.weightIdx)->get().getType());
  if (c.activationKDim < 0 || c.weightKDim < 0 || !activationType ||
      !weightType || !weightType.hasStaticShape() ||
      activationType.isDynamicDim(c.activationKDim))
    return false;

  // Element types and the multiply-accumulate.
  Type aType = activationType.getElementType();
  Type wType = weightType.getElementType();
  Type accType = getElementTypeOrSelf(contraction->getResult(0).getType());
  bool hasUnsignedExtend = false;
  contraction.getBlock()->walk([&](arith::ExtUIOp) {
    hasUnsignedExtend = true;
  });
  if (aType.isInteger(8) && wType.isInteger(8) && accType.isInteger(32) &&
      !hasUnsignedExtend) {
    c.isInteger = true;
  } else if (aType == wType && accType.isF32() &&
             (wType.isF32() || wType.isBF16() || wType.isF16())) {
    c.isInteger = false;
    c.weightFloatType = cast<FloatType>(wType);
  } else {
    return false;
  }

  Value acc = contraction->getResult(0);
  Value chain = acc;
  Operation *user = singleUser(acc);
  auto userGeneric = dyn_cast_or_null<linalg::GenericOp>(user);
  if (c.isInteger && userGeneric && userGeneric.getNumDpsInputs() > 1) {
    // acc -> epilogue adding an i32 bias to it directly.
    c.directBias = true;
    c.epilogue = userGeneric;
    c.chainInputIdx = llvm::find_if(userGeneric->getOpOperands(),
                                    [&](OpOperand &o) {
                                      return o.get() == acc;
                                    })->getOperandNumber();
    chain = userGeneric.getBody()->getArgument(c.chainInputIdx);
  } else if (c.isInteger) {
    // acc -> requantize (one i8 generic): acc * s_acc -> quantize(s, zp).
    auto requant = dyn_cast_or_null<linalg::GenericOp>(user);
    if (!requant || !isAllParallelGeneric(requant) ||
        requant.getNumDpsInputs() != 1 || requant->getNumResults() != 1 ||
        !llvm::all_of(requant.getIndexingMapsArray(),
                      [](AffineMap m) { return m.isIdentity(); }) ||
        !getElementTypeOrSelf(requant->getResult(0).getType()).isInteger(8))
      return false;
    Value arg = requant.getBody()->getArgument(0);
    auto toFloat = dyn_cast_or_null<arith::SIToFPOp>(singleUser(arg));
    if (!toFloat) return false;
    auto mul = dyn_cast_or_null<arith::MulFOp>(singleUser(toFloat));
    if (!mul) return false;
    std::optional<APFloat> accScale =
        getScalarFloat(otherOperand(mul, toFloat));
    if (!accScale) return false;
    std::optional<QuantParams> quant = matchQuantize(mul);
    if (!quant) return false;
    c.requant = requant;
    c.accScaleOps = {toFloat, mul};
    if (Operation *scaleDef = otherOperand(mul, toFloat).getDefiningOp();
        scaleDef && scaleDef->getBlock() == requant.getBody())
      c.accScaleOps.insert(c.accScaleOps.begin(), scaleDef);
    c.accScaled = mul;
    c.accScale = accScale->convertToDouble();

    // requantize -> epilogue, which dequantizes with the same s and zp.
    chain = requant->getResult(0);
    user = singleUser(chain);
    auto epilogue = dyn_cast_or_null<linalg::GenericOp>(user);
    if (!epilogue) return false;
    c.epilogue = epilogue;
    OpOperand *chainOperand = &*llvm::find_if(
        epilogue->getOpOperands(),
        [&](OpOperand &o) { return o.get() == chain; });
    c.chainInputIdx = chainOperand->getOperandNumber();
    Value dequantized;
    std::optional<QuantParams> dequant = matchDequantize(
        epilogue.getBody()->getArgument(c.chainInputIdx), dequantized);
    if (!dequant || !dequant->scale.bitwiseIsEqual(quant->scale) ||
        !sameZeroPoint(dequant->zeroPoint, quant->zeroPoint))
      return false;
    chain = dequantized;
  } else {
    auto epilogue = dyn_cast_or_null<linalg::GenericOp>(user);
    if (!epilogue) return false;
    c.epilogue = epilogue;
    c.chainInputIdx = llvm::find_if(epilogue->getOpOperands(), [&](OpOperand &o) {
                        return o.get() == acc;
                      })->getOperandNumber();
    chain = epilogue.getBody()->getArgument(c.chainInputIdx);
  }

  // The epilogue reads the chain, the bias and possibly more, and would be
  // fused into the contraction's dispatch.
  linalg::GenericOp epilogue = c.epilogue;
  if (!isAllParallelGeneric(epilogue) || epilogue.getNumDpsInputs() < 2 ||
      epilogue.getNumDpsInits() != 1 ||
      !IREE::Flow::isFusableOnDevice(device, epilogue) ||
      (c.requant && !IREE::Flow::isFusableOnDevice(device, c.requant)))
    return false;
  if (!matchBiasAdd(epilogue, c.chainInputIdx, chain, c)) return false;
  Value bias = epilogue.getDpsInputOperand(c.biasInputIdx)->get();
  auto biasType = dyn_cast<RankedTensorType>(bias.getType());
  if (!biasType ||
      !(c.directBias ? biasType.getElementType().isInteger(32)
                     : biasType.getElementType().isF32()))
    return false;
  std::optional<SmallVector<float>> biasValues;
  std::optional<SmallVector<int32_t>> biasInt32;
  if (c.directBias)
    biasInt32 = readConstant<int32_t>(bias);
  else
    biasValues = readConstant<float>(bias);
  if (!biasValues && !biasInt32) return false;

  // Bias dim -> epilogue loop -> chain (= contraction result) dim ->
  // contraction loop, which must index the weight.
  AffineMap chainMap = epilogue.getMatchingIndexingMap(
      epilogue.getDpsInputOperand(c.chainInputIdx));
  AffineMap biasMap = epilogue.getMatchingIndexingMap(
      epilogue.getDpsInputOperand(c.biasInputIdx));
  AffineMap resultMap =
      contraction.getMatchingIndexingMap(contraction.getDpsInitOperand(0));
  AffineMap weightMap =
      contraction.getMatchingIndexingMap(contraction.getDpsInputOperand(c.weightIdx));
  if (!chainMap.isPermutation() || !biasMap.isProjectedPermutation())
    return false;
  for (unsigned i = 0; i < biasMap.getNumResults(); ++i) {
    unsigned loop = biasMap.getDimPosition(i);
    std::optional<unsigned> resultDim = chainMap.getResultPosition(
        getAffineDimExpr(loop, epilogue.getContext()));
    if (!resultDim) return false;
    unsigned contractionLoop = resultMap.getDimPosition(*resultDim);
    if (!weightMap.getResultPosition(
            getAffineDimExpr(contractionLoop, contraction.getContext())))
      return false;
    c.biasLoops.push_back(contractionLoop);
  }

  // Bias in the accumulator's units and the rows it needs.
  if (c.isInteger) {
    int64_t maxAbs = 0;
    if (c.directBias) {
      for (int32_t b : *biasInt32) c.biasInt.push_back(b);
    } else {
      for (float b : *biasValues)
        c.biasInt.push_back(
            static_cast<int64_t>(std::nearbyint(b / c.accScale)));
    }
    for (int64_t q : c.biasInt) maxAbs = std::max<int64_t>(maxAbs, std::abs(q));
    c.rows = (maxAbs + 126) / 127;
    if (c.rows == 0 || c.rows > weightType.getDimSize(c.weightKDim))
      return false;
  } else {
    c.biasFloat = std::move(*biasValues);
    c.rows = 1;
  }
  return true;
}

/// The weight with `rows` rows appended along K: row j holds the j-th int8
/// piece of the bias (integer) or the bias for j == 0 (float), zeros after.
template <typename T>
static DenseResourceElementsAttr buildFoldedWeight(Candidate &c,
                                                   int64_t rows,
                                                   ArrayRef<T> weight) {
  auto type = cast<RankedTensorType>(
      c.contraction.getDpsInputOperand(c.weightIdx)->get().getType());
  SmallVector<int64_t> shape(type.getShape());
  int64_t k = shape[c.weightKDim];
  shape[c.weightKDim] = k + rows;
  auto newType = RankedTensorType::get(shape, type.getElementType());
  AffineMap weightMap = c.contraction.getMatchingIndexingMap(
      c.contraction.getDpsInputOperand(c.weightIdx));
  auto biasType = cast<RankedTensorType>(
      c.epilogue.getDpsInputOperand(c.biasInputIdx)->get().getType());
  SmallVector<int64_t> biasStrides = computeStrides(biasType.getShape());
  SmallVector<int64_t> newStrides = computeStrides(shape);
  SmallVector<int64_t> oldStrides = computeStrides(type.getShape());

  SmallVector<T> data(newType.getNumElements(), T(0));
  SmallVector<int64_t> loopValue(c.contraction.getNumLoops(), 0);
  for (int64_t linear = 0, e = newType.getNumElements(); linear < e; ++linear) {
    SmallVector<int64_t> idx = delinearize(linear, newStrides);
    if (idx[c.weightKDim] < k) {
      data[linear] = weight[linearize(idx, oldStrides)];
      continue;
    }
    int64_t row = idx[c.weightKDim] - k;
    for (unsigned d = 0; d < idx.size(); ++d)
      loopValue[weightMap.getDimPosition(d)] = idx[d];
    int64_t biasLinear = 0;
    for (auto [i, loop] : llvm::enumerate(c.biasLoops))
      biasLinear += loopValue[loop] * biasStrides[i];
    if constexpr (std::is_same_v<T, int8_t>) {
      // Greedy split into int8 pieces; rows >= ceil(|q| / 127) so it sums up.
      int64_t remaining = c.biasInt[biasLinear];
      for (int64_t j = 0; j <= row; ++j) {
        int64_t piece = std::clamp<int64_t>(remaining, -127, 127);
        remaining -= piece;
        if (j == row) data[linear] = static_cast<int8_t>(piece);
      }
    } else if constexpr (std::is_same_v<T, uint16_t>) {
      // bf16/f16 bits; the bias rounded to the weight type.
      if (row == 0) {
        APFloat b(c.biasFloat[biasLinear]);
        bool losesInfo;
        b.convert(c.weightFloatType.getFloatSemantics(),
                  APFloat::rmNearestTiesToEven, &losesInfo);
        data[linear] = static_cast<uint16_t>(
            b.bitcastToAPInt().getZExtValue());
      }
    } else {
      data[linear] = row == 0 ? c.biasFloat[biasLinear] : 0.0f;
    }
  }
  return DenseResourceElementsAttr::get(
      newType, "__amdaie_bias_folded_weight",
      HeapAsmResourceBlob::allocateAndCopyInferAlign(ArrayRef<T>(data)));
}

static LogicalResult rewrite(RewriterBase &rewriter, Candidate &c,
                             int64_t rows, Value paddedActivation) {
  linalg::LinalgOp contraction = c.contraction;
  Location loc = contraction.getLoc();
  rewriter.setInsertionPoint(contraction);

  Value weight = contraction.getDpsInputOperand(c.weightIdx)->get();
  DenseResourceElementsAttr foldedAttr;
  if (c.isInteger) {
    std::optional<SmallVector<int8_t>> values = readConstant<int8_t>(weight);
    if (!values) return failure();
    foldedAttr = buildFoldedWeight<int8_t>(c, rows, *values);
  } else if (c.weightFloatType.isF32()) {
    std::optional<SmallVector<float>> values = readConstant<float>(weight);
    if (!values) return failure();
    foldedAttr = buildFoldedWeight<float>(c, rows, *values);
  } else {
    std::optional<SmallVector<uint16_t>> values =
        readConstant<uint16_t>(weight);
    if (!values) return failure();
    foldedAttr = buildFoldedWeight<uint16_t>(c, rows, *values);
  }
  Value foldedWeight = arith::ConstantOp::create(rewriter, loc, foldedAttr);

  IRMapping mapping;
  mapping.map(contraction.getDpsInputOperand(c.activationIdx)->get(),
              paddedActivation);
  mapping.map(weight, foldedWeight);
  Operation *folded = rewriter.clone(*contraction, mapping);
  Value acc = folded->getResult(0);

  // The epilogue without the bias input: the accumulator chain argument now
  // carries the folded accumulator, and the bias add becomes the scaled
  // accumulator (integer) or the accumulator itself (float). Its other
  // inputs, if any, are kept after the chain.
  linalg::GenericOp epilogue = c.epilogue;
  rewriter.setInsertionPoint(epilogue);
  SmallVector<unsigned> keptInputs;
  for (unsigned i = 0, e = epilogue.getNumDpsInputs(); i < e; ++i)
    if (i != c.chainInputIdx && i != c.biasInputIdx) keptInputs.push_back(i);
  SmallVector<Value> inputs = {acc};
  SmallVector<AffineMap> maps = {epilogue.getMatchingIndexingMap(
      epilogue.getDpsInputOperand(c.chainInputIdx))};
  for (unsigned i : keptInputs) {
    inputs.push_back(epilogue.getDpsInputOperand(i)->get());
    maps.push_back(
        epilogue.getMatchingIndexingMap(epilogue.getDpsInputOperand(i)));
  }
  maps.push_back(epilogue.getMatchingIndexingMap(epilogue.getDpsInitOperand(0)));
  auto newEpilogue = linalg::GenericOp::create(
      rewriter, loc, epilogue->getResultTypes(), inputs,
      epilogue.getDpsInits(), maps, epilogue.getIteratorTypesArray());
  for (NamedAttribute attr : epilogue->getDiscardableAttrs())
    newEpilogue->setAttr(attr.getName(), attr.getValue());
  Block *oldBody = epilogue.getBody();
  BlockArgument oldInit = oldBody->getArgument(epilogue.getNumDpsInputs());
  SmallVector<Type> argTypes = {getElementTypeOrSelf(acc.getType())};
  for (unsigned i : keptInputs)
    argTypes.push_back(oldBody->getArgument(i).getType());
  argTypes.push_back(oldInit.getType());
  Block *newBody = rewriter.createBlock(
      &newEpilogue.getRegion(), {}, argTypes,
      SmallVector<Location>(argTypes.size(), loc));
  rewriter.setInsertionPointToStart(newBody);
  IRMapping bodyMapping;
  for (auto [n, i] : llvm::enumerate(keptInputs))
    bodyMapping.map(oldBody->getArgument(i), newBody->getArgument(n + 1));
  bodyMapping.map(oldInit, newBody->getArgument(keptInputs.size() + 1));
  Value replacement = newBody->getArgument(0);
  if (c.requant) {
    IRMapping scaleMapping;
    scaleMapping.map(c.requant.getBody()->getArgument(0),
                     newBody->getArgument(0));
    for (Operation *op : c.accScaleOps) rewriter.clone(*op, scaleMapping);
    replacement = scaleMapping.lookup(c.accScaled);
  }
  bodyMapping.map(c.biasAdd->getResult(0), replacement);
  // Ops on the old chain (the dequantization) and the add are not cloned.
  llvm::SetVector<Operation *> dropped;
  SmallVector<Value> worklist = {oldBody->getArgument(c.chainInputIdx),
                                 oldBody->getArgument(c.biasInputIdx)};
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    for (Operation *user : v.getUsers())
      if (dropped.insert(user) && user != c.biasAdd)
        llvm::append_range(worklist, user->getResults());
  }
  for (Operation &op : *oldBody)
    if (!dropped.contains(&op)) rewriter.clone(op, bodyMapping);

  rewriter.replaceOp(epilogue, newEpilogue->getResults());
  if (c.requant) rewriter.eraseOp(c.requant);
  rewriter.eraseOp(contraction);
  return success();
}

/// The reshape `value` is defined by, if it keeps `dim` as a dimension of its
/// own (its reassociation group has no other dim), and the matching dim of
/// the reshape's source.
static std::optional<std::pair<Operation *, int64_t>>
getReshapeKeepingDim(Value value, int64_t dim) {
  if (!cast<RankedTensorType>(value.getType()).hasStaticShape())
    return std::nullopt;
  if (auto expand = value.getDefiningOp<tensor::ExpandShapeOp>()) {
    for (auto [srcDim, group] :
         llvm::enumerate(expand.getReassociationIndices()))
      if (group.size() == 1 && group.front() == dim)
        return std::make_pair(expand.getOperation(),
                              static_cast<int64_t>(srcDim));
  }
  if (auto collapse = value.getDefiningOp<tensor::CollapseShapeOp>()) {
    SmallVector<ReassociationIndices> reassociation =
        collapse.getReassociationIndices();
    if (reassociation[dim].size() == 1)
      return std::make_pair(collapse.getOperation(), reassociation[dim].front());
  }
  return std::nullopt;
}

/// Whether `op` ends up in a dispatch whose root is placed on `device`.
enum class Placement { Device, Elsewhere, Unknown };

/// `op` is such a root, or an elementwise op fusable there that consumes
/// (through other such ops) the result of one and no other root's result.
/// An elementwise op that also reads another root's result (e.g. a
/// LayerNorm's last step, reading its reduction) joins that root instead.
/// An epilogue left to the host only for its transcendental ops
/// (amdaie.host_epilogue, cheap-elementwise) is placed as if it were fusable,
/// so that its neighbors (FC2 after GELU) are formed as with plain
/// elementwise fusion.
static Placement placementOf(Operation *op, Attribute device, int depth = 0) {
  if (Attribute rootDevice = op->getAttr(kRootDevice))
    return rootDevice == device ? Placement::Device : Placement::Elsewhere;
  if (op->hasAttr("amdaie.root")) return Placement::Elsewhere;
  auto generic = dyn_cast<linalg::GenericOp>(op);
  if (!generic || generic.getNumParallelLoops() != generic.getNumLoops() ||
      (!IREE::Flow::isFusableOnDevice(device, generic) &&
       !generic->hasAttr("amdaie.host_epilogue")))
    return Placement::Elsewhere;
  if (depth > 8) return Placement::Unknown;
  Placement result = Placement::Unknown;
  for (Value input : generic.getDpsInputs()) {
    auto def = input.getDefiningOp<linalg::LinalgOp>();
    if (!def) continue;
    Placement p = placementOf(def, device, depth + 1);
    if (p == Placement::Elsewhere) return Placement::Elsewhere;
    if (p == Placement::Device) result = Placement::Device;
  }
  return result;
}

/// Where the ones pad of `value` along `dim` goes, if anywhere:
/// - `Producer`: padding it (looking through reshapes as padWithOnes does)
///   puts the pad right after a linalg op, whose dispatch the pad joins. The
///   producer must not be in a dispatch on `device` itself (e.g. FC1's
///   epilogue feeding FC2): the pad would then be part of an NPU dispatch,
///   which the NPU codegen does not handle.
/// - `Standalone`: `dim` is several dims merged by a collapse_shape (the K of
///   an im2col convolution, kh * kw * C, or attention heads merged before the
///   output projection): there is no dim of the producer to grow, and growing
///   it inside the producer's dispatch makes the host recompute every
///   element's position with a div/mod (VGG16's im2col dispatches 13 -> 37 ms,
///   `feature/k1-fold` 3bad9591). The pad is a host dispatch of its own that
///   copies the whole activation. Only with `standalone-pad`: it costs more
///   than the fold saves (VGG16 int8 55.1 -> 67 ms, BERT int8 +1.6 ms).
/// Otherwise (a function argument, ...) the pad would be a dispatch of its own
/// that saves none, and the bias is not folded.
enum class PadPlacement { Producer, Standalone };
static std::optional<PadPlacement> padPlacement(Value value, int64_t dim,
                                                Attribute device) {
  while (auto reshape = getReshapeKeepingDim(value, dim)) {
    value = reshape->first->getOperand(0);
    dim = reshape->second;
  }
  if (auto collapse = value.getDefiningOp<tensor::CollapseShapeOp>()) {
    if (collapse.getReassociationIndices()[dim].size() > 1 &&
        cast<RankedTensorType>(value.getType()).hasStaticShape())
      return PadPlacement::Standalone;
  }
  auto producer = value.getDefiningOp<linalg::LinalgOp>();
  if (producer && placementOf(producer, device) != Placement::Device)
    return PadPlacement::Producer;
  return std::nullopt;
}

/// Pads `value` with `rows` ones at the end of dim `dim`. A static reshape
/// that keeps `dim` as a dimension of its own (its reassociation group has no
/// other dim) is looked through: the pad goes on the reshape's source and the
/// reshape is redone on the padded value. The pad then directly follows the op
/// producing the data, whose dispatch it can join (the pad is marked fusable
/// on the contraction's device only, as it exists for that device). A
/// `standalone` pad is not marked: it forms a host dispatch of its own.
static Value padWithOnes(RewriterBase &rewriter, Value value, int64_t dim,
                         int64_t rows, Attribute device, bool standalone,
                         bool inDispatch) {
  auto type = cast<RankedTensorType>(value.getType());
  SmallVector<int64_t> shape(type.getShape());
  shape[dim] += rows;
  auto paddedType = RankedTensorType::get(shape, type.getElementType());
  auto reshape = getReshapeKeepingDim(value, dim);
  if (reshape && !inDispatch) {
    Operation *reshapeOp = reshape->first;
    Value source = padWithOnes(rewriter, reshapeOp->getOperand(0),
                               reshape->second, rows, device, standalone,
                               /*inDispatch=*/false);
    rewriter.setInsertionPointAfterValue(source);
    if (auto expand = dyn_cast<tensor::ExpandShapeOp>(reshapeOp))
      return tensor::ExpandShapeOp::create(rewriter, expand.getLoc(),
                                           paddedType, source,
                                           expand.getReassociationIndices());
    auto collapse = cast<tensor::CollapseShapeOp>(reshapeOp);
    return tensor::CollapseShapeOp::create(rewriter, collapse.getLoc(),
                                           paddedType, source,
                                           collapse.getReassociationIndices());
  }
  rewriter.setInsertionPointAfterValue(value);
  Location loc = value.getLoc();
  Type elementType = type.getElementType();
  Value one = arith::ConstantOp::create(
      rewriter, loc,
      isa<IntegerType>(elementType)
          ? TypedAttr(rewriter.getIntegerAttr(elementType, 1))
          : TypedAttr(rewriter.getFloatAttr(elementType, 1.0)));
  auto pad = tensor::createPadHighOp(paddedType, value, one, /*nofold=*/false,
                                     loc, rewriter);
  if (!standalone && !inDispatch) {
    pad->setAttr("dispatch_creation.fusable_devices",
                 rewriter.getArrayAttr({device}));
  }
  return pad;
}

class AMDAIEFoldBiasIntoReductionPass
    : public impl::AMDAIEFoldBiasIntoReductionBase<
          AMDAIEFoldBiasIntoReductionPass> {
 public:
  AMDAIEFoldBiasIntoReductionPass() = default;
  AMDAIEFoldBiasIntoReductionPass(
      const AMDAIEFoldBiasIntoReductionOptions &options)
      : AMDAIEFoldBiasIntoReductionBase(options) {}
  void runOnOperation() override;
};

void AMDAIEFoldBiasIntoReductionPass::runOnOperation() {
  ModuleOp moduleOp = getOperation();
  std::vector<Candidate> candidates;
  moduleOp.walk([&](linalg::LinalgOp op) {
    if (op->getParentOfType<IREE::Flow::DispatchRegionOp>() ||
        op->getParentOfType<IREE::Flow::DispatchWorkgroupsOp>())
      return;
    Candidate c;
    if (matchCandidate(op, c)) candidates.push_back(std::move(c));
  });

  const int64_t kTile = getPackPeelReductionTile(/*kPackScaleL1=*/1);
  llvm::erase_if(candidates, [&](Candidate &c) {
    if (inDispatchPad) {
      auto type = cast<RankedTensorType>(
          c.contraction.getDpsInputOperand(c.activationIdx)->get().getType());
      auto weightType = cast<RankedTensorType>(
          c.contraction.getDpsInputOperand(c.weightIdx)->get().getType());
      // Not for a GEMV (M = 1), whose pipeline has no peeled K loop, nor for M
      // or N off the instruction size, which AMDAIEPadContractionDispatches
      // pads on the host (it does not handle a pad inside the dispatch).
      int64_t m = type.hasStaticShape()
                      ? type.getNumElements() / type.getDimSize(c.activationKDim)
                      : 1;
      int64_t n = weightType.hasStaticShape()
                      ? weightType.getNumElements() /
                            weightType.getDimSize(c.weightKDim)
                      : 1;
      if (m > 1 && m % 8 == 0 && n % 8 == 0 && m >= inDispatchPadMinM &&
          type.getDimSize(c.activationKDim) % kTile == 0) {
        c.inDispatchPad = true;
        return false;
      }
    }
    std::optional<PadPlacement> placement = padPlacement(
        c.contraction.getDpsInputOperand(c.activationIdx)->get(),
        c.activationKDim, c.contraction->getAttr(kRootDevice));
    if (!placement) return true;
    if (*placement == PadPlacement::Standalone && !standalonePad) return true;
    c.standalonePad = *placement == PadPlacement::Standalone;
    return false;
  });

  // Contractions reading the same activation along the same K dim share one
  // padded activation with the largest row count among them.
  using Key = std::pair<Value, int64_t>;
  llvm::MapVector<Key, int64_t> rowsPerActivation;
  for (Candidate &c : candidates) {
    Key key{c.contraction.getDpsInputOperand(c.activationIdx)->get(),
            c.activationKDim};
    rowsPerActivation[key] = std::max(rowsPerActivation[key], c.rows);
  }
  // Round K + B up to the reduction tile. An in-dispatch pad is a whole
  // number of K tiles instead, of the largest tile (a multiple of the
  // reduction tile, at most 128) that divides K: the backend then tiles K by
  // it (KernelDispatch keeps the tile a divisor of the unpadded K), so the
  // padding costs one K iteration and every tile is either the activation or
  // padding.
  llvm::DenseSet<Key> inDispatchKeys;
  for (Candidate &c : candidates)
    if (c.inDispatchPad)
      inDispatchKeys.insert(
          {c.contraction.getDpsInputOperand(c.activationIdx)->get(),
           c.activationKDim});
  for (auto &[key, rows] : rowsPerActivation) {
    int64_t k =
        cast<RankedTensorType>(key.first.getType()).getDimSize(key.second);
    if (inDispatchKeys.contains(key)) {
      int64_t tile = kTile;
      for (int64_t t = 128; t >= kTile; t -= kTile)
        if (k % t == 0) {
          tile = t;
          break;
        }
      rows = (rows + tile - 1) / tile * tile;
      continue;
    }
    rows = (k + rows + kTile - 1) / kTile * kTile - k;
  }
  // Then the largest padded K among contractions of the same shape.
  auto shapeKey = [](Candidate &c) {
    std::string key;
    llvm::raw_string_ostream os(key);
    os << c.contraction->getName() << " "
       << c.contraction.getDpsInputOperand(c.activationIdx)->get().getType()
       << " " << c.activationKDim << " "
       << c.contraction.getDpsInputOperand(c.weightIdx)->get().getType()
       << " " << c.weightKDim;
    return key;
  };
  llvm::StringMap<int64_t> rowsPerShape;
  for (Candidate &c : candidates) {
    int64_t &rows = rowsPerShape[shapeKey(c)];
    rows = std::max(rows, rowsPerActivation[Key{
        c.contraction.getDpsInputOperand(c.activationIdx)->get(),
        c.activationKDim}]);
  }
  for (Candidate &c : candidates) {
    int64_t &rows = rowsPerActivation[Key{
        c.contraction.getDpsInputOperand(c.activationIdx)->get(),
        c.activationKDim}];
    rows = std::max(rows, rowsPerShape[shapeKey(c)]);
  }

  IRRewriter rewriter(&getContext());
  llvm::DenseMap<Key, Value> paddedActivations;
  for (Candidate &c : candidates) {
    Value activation = c.contraction.getDpsInputOperand(c.activationIdx)->get();
    Key key{activation, c.activationKDim};
    int64_t rows = rowsPerActivation[key];
    Value &padded = paddedActivations[key];
    if (!padded)
      padded = padWithOnes(rewriter, activation, c.activationKDim, rows,
                           c.contraction->getAttr(kRootDevice),
                           c.standalonePad, c.inDispatchPad);
    if (failed(rewrite(rewriter, c, rows, padded))) {
      c.contraction->emitError("fold-bias-into-reduction: cannot read weight");
      return signalPassFailure();
    }
  }
}

}  // namespace

std::unique_ptr<Pass> createAMDAIEFoldBiasIntoReductionPass(
    AMDAIEFoldBiasIntoReductionOptions options) {
  return std::make_unique<AMDAIEFoldBiasIntoReductionPass>(options);
}

}  // namespace mlir::iree_compiler::AMDAIE
