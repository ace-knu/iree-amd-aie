// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Vectorizes elementwise epilogues of contractions in core code, which
// AMDAIEVectorization leaves scalar (and bf16 dispatches run without it). A
// scalar epilogue is a large part of a contraction dispatch: the core has no
// scalar float multiply (a soft-float call per element) and no i64 multiply.
// Each epilogue becomes a loop over its tile, 16 lanes at a time, of aievec
// ops lowered to aie2p intrinsics:
//
// - `requant`: the int8 requantization (`matchRequant`: i32 accumulator ->
//   * scale -> roundeven -> clamp -> i8 [-> ReLU]) as
//     acc64 = aievec.mul_elem(in, splat(M))   (i32 x i16, two MACs)
//     out   = aievec.srs(acc64, n)            (shift, round half to even,
//                                              saturate to i8)
//    [out   = aievec.max_elem(out, 0)]
//   with M / 2^n the closest representation of the scale with a 15-bit M.
//   That is the exact scale rounded once, like AMDAIEIntegerRequantization's
//   31-bit form, to about 3e-5 relative (a different int8 only for products
//   within that of a rounding tie). With `tagLift`, M and n are marked
//   amdaie.lift (AMDAIELiftCoreConstants) and the outermost loop created here
//   amdaie.lift_anchor, so that their loads go before it.
//
// - `float-ops`: f32 epilogues of f32 multiplies, adds and subtracts (of the
//   generic's inputs and scalar constants), ending in a truncf for a bf16
//   result, e.g. an attention scale. Op for op: aievec.mul_elem (fp32 as
//   three-bf16 splits, nine MACs), aievec.add_elem / sub_elem (the fp32
//   accumulator adder), aievec.srs to bf16 (round to nearest even).
//
// Both apply to generics whose operands have one static shape, read with
// identity maps, and a contiguous innermost block of a multiple of 16
// elements (the 8x8 tiles of a packed matmul output); anything else is left
// as it was.

#include <cmath>

#include "aievec/AIEVecOps.h"
#include "iree-amd-aie/Transforms/Passes.h"
#include "iree-amd-aie/Transforms/Utils/AMDAIEUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"

#define DEBUG_TYPE "iree-amdaie-vectorize-epilogues"

namespace mlir::iree_compiler::AMDAIE {

namespace {

static constexpr int64_t kLanes = 16;

/// The number of trailing dimensions of `type` that are contiguous in memory.
static int64_t contiguousTrailingDims(MemRefType type) {
  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(type.getStridesAndOffset(strides, offset))) return 0;
  int64_t expected = 1, dims = 0;
  for (int64_t d = type.getRank() - 1; d >= 0; --d) {
    if (strides[d] != expected) break;
    expected *= type.getDimSize(d);
    ++dims;
  }
  return dims;
}

/// M and n with M / 2^n closest to `scale`, M in [2^14, 2^15).
static std::optional<std::pair<int64_t, int64_t>> fixedPoint(double scale) {
  int exp;
  std::frexp(scale, &exp);  // scale = f * 2^exp, f in [0.5, 1)
  int64_t n = 15 - exp;
  int64_t m = std::llround(std::ldexp(scale, n));
  if (m == (int64_t{1} << 15)) m >>= 1, --n;
  if (n < 0 || n > 62 || m < (int64_t{1} << 14)) return std::nullopt;
  return std::make_pair(m, n);
}

/// The loops a vectorized elementwise generic runs in: its operands collapsed
/// to (outer dims..., contiguous block), and inside the innermost loop (over
/// the block in steps of 16) the indices of the current 16 lanes.
struct VectorLoop {
  SmallVector<Value> operands;  // inputs, then the init
  SmallVector<Value> indices;
  Operation *outermost = nullptr;
  OpBuilder::InsertPoint body;
};

/// Builds the loops of `genericOp` at `b`'s insertion point, if all its
/// operands are memrefs of one static shape read with identity maps whose
/// trailing dimensions hold a contiguous block of a multiple of 16 elements
/// in all of them.
static FailureOr<VectorLoop> buildVectorLoop(OpBuilder &b,
                                             linalg::GenericOp genericOp) {
  SmallVector<MemRefType> types;
  for (Value operand : genericOp->getOperands()) {
    auto type = dyn_cast<MemRefType>(operand.getType());
    if (!type || !type.hasStaticShape()) return failure();
    types.push_back(type);
  }
  if (types.empty() ||
      llvm::any_of(types,
                   [&](MemRefType t) {
                     return t.getShape() != types.front().getShape();
                   }) ||
      !llvm::all_of(genericOp.getIndexingMapsArray(),
                    [](AffineMap map) { return map.isIdentity(); }))
    return failure();
  ArrayRef<int64_t> shape = types.front().getShape();
  int64_t rank = shape.size();
  int64_t trailing = rank;
  for (MemRefType type : types)
    trailing = std::min(trailing, contiguousTrailingDims(type));
  if (trailing == 0) return failure();
  int64_t block = 1;
  for (int64_t d = rank - trailing; d < rank; ++d) block *= shape[d];
  if (block % kLanes != 0) return failure();
  SmallVector<ReassociationIndices> reassociation;
  for (int64_t d = 0; d < rank - trailing; ++d) reassociation.push_back({d});
  reassociation.push_back(
      llvm::to_vector(llvm::seq<int64_t>(rank - trailing, rank)));

  Location loc = genericOp.getLoc();
  VectorLoop loop;
  for (Value operand : genericOp->getOperands()) {
    loop.operands.push_back(
        memref::CollapseShapeOp::create(b, loc, operand, reassociation));
  }
  // One loop per outer dimension of size > 1, then the block in steps of 16.
  Value zero = arith::ConstantIndexOp::create(b, loc, 0);
  Value one = arith::ConstantIndexOp::create(b, loc, 1);
  for (int64_t d = 0; d < rank - trailing; ++d) {
    if (shape[d] == 1) {
      loop.indices.push_back(zero);
      continue;
    }
    auto forOp = scf::ForOp::create(
        b, loc, zero, arith::ConstantIndexOp::create(b, loc, shape[d]), one);
    if (!loop.outermost) loop.outermost = forOp;
    b.setInsertionPointToStart(forOp.getBody());
    loop.indices.push_back(forOp.getInductionVar());
  }
  auto inner = scf::ForOp::create(
      b, loc, zero, arith::ConstantIndexOp::create(b, loc, block),
      arith::ConstantIndexOp::create(b, loc, kLanes));
  if (!loop.outermost) loop.outermost = inner;
  b.setInsertionPointToStart(inner.getBody());
  loop.indices.push_back(inner.getInductionVar());
  loop.body = b.saveInsertionPoint();
  return loop;
}

static LogicalResult vectorizeRequant(linalg::GenericOp genericOp,
                                      RequantMatch requant, bool tagLift) {
  std::optional<std::pair<int64_t, int64_t>> mn = fixedPoint(requant.scale);
  if (!mn) return failure();
  OpBuilder b(genericOp);
  Location loc = genericOp.getLoc();
  auto multiplier = arith::ConstantOp::create(
      b, loc, b.getIntegerAttr(b.getI16Type(), mn->first));
  auto shift = arith::ConstantOp::create(
      b, loc, b.getIntegerAttr(b.getI32Type(), mn->second));
  Value splat = vector::BroadcastOp::create(
      b, loc, VectorType::get({kLanes}, b.getI16Type()), multiplier);
  FailureOr<VectorLoop> loop = buildVectorLoop(b, genericOp);
  if (failed(loop)) {
    splat.getDefiningOp()->erase();
    shift.erase();
    multiplier.erase();
    return failure();
  }
  if (tagLift) {
    multiplier->setAttr("amdaie.lift", b.getUnitAttr());
    shift->setAttr("amdaie.lift", b.getUnitAttr());
    loop->outermost->setAttr("amdaie.lift_anchor", b.getUnitAttr());
  }
  b.restoreInsertionPoint(loop->body);
  Value acc = vector::LoadOp::create(
      b, loc, VectorType::get({kLanes}, b.getI32Type()), loop->operands[0],
      loop->indices);
  Value product = aievec::MulElemOp::create(
      b, loc, VectorType::get({kLanes}, b.getI64Type()), acc, splat);
  auto v16i8 = VectorType::get({kLanes}, b.getI8Type());
  Value result = aievec::SRSOp::create(b, loc, v16i8, product, shift);
  if (requant.relu) {
    Value zero = arith::ConstantOp::create(
        b, loc, DenseElementsAttr::get(v16i8, b.getI8IntegerAttr(0)));
    result = aievec::MaxElemOp::create(b, loc, result, zero);
  }
  vector::StoreOp::create(b, loc, result, loop->operands[1], loop->indices);
  genericOp.erase();
  return success();
}

/// Whether `genericOp` is a float epilogue this pass vectorizes: f32 inputs,
/// an f32 or bf16 result, a body of f32 multiplies, adds and subtracts (of its
/// inputs and scalar constants) ending, for a bf16 result, in a truncf. The
/// init must not be read.
static bool isFloatEpilogue(linalg::GenericOp genericOp) {
  if (!linalg::isElementwise(genericOp) || genericOp.getNumDpsInits() != 1)
    return false;
  Block *body = genericOp.getBody();
  for (BlockArgument arg : body->getArguments().drop_back())
    if (!arg.getType().isF32()) return false;
  BlockArgument init = body->getArguments().back();
  if (!init.use_empty() || !(init.getType().isF32() || init.getType().isBF16()))
    return false;
  auto isScalarF32Constant = [](Value v) {
    FloatAttr attr;
    return v.getType().isF32() && matchPattern(v, m_Constant(&attr));
  };
  for (Operation &op : body->without_terminator()) {
    if (isa<arith::MulFOp, arith::AddFOp, arith::SubFOp>(op)) {
      for (Value operand : op.getOperands()) {
        bool fromBody = operand.getParentBlock() == body;
        if (!fromBody && !isScalarF32Constant(operand)) return false;
      }
      continue;
    }
    if (auto truncOp = dyn_cast<arith::TruncFOp>(op)) {
      if (truncOp.getType().isBF16() && truncOp->hasOneUse() &&
          isa<linalg::YieldOp>(*truncOp->user_begin()))
        continue;
    }
    return false;
  }
  return body->getTerminator()->getOperand(0).getType() == init.getType();
}

static LogicalResult vectorizeFloatEpilogue(linalg::GenericOp genericOp) {
  OpBuilder b(genericOp);
  Location loc = genericOp.getLoc();
  Block *body = genericOp.getBody();
  auto v16f32 = VectorType::get({kLanes}, b.getF32Type());
  // Constants as splats, before the loops.
  IRMapping map;
  for (Operation &op : body->without_terminator()) {
    for (Value operand : op.getOperands()) {
      if (operand.getParentBlock() == body || map.contains(operand)) continue;
      map.map(operand, vector::BroadcastOp::create(b, loc, v16f32, operand));
    }
  }
  FailureOr<VectorLoop> loop = buildVectorLoop(b, genericOp);
  if (failed(loop)) return failure();  // only dead splats left behind
  b.restoreInsertionPoint(loop->body);
  for (auto [arg, operand] :
       llvm::zip(body->getArguments().drop_back(),
                 ArrayRef(loop->operands).drop_back())) {
    map.map(arg, vector::LoadOp::create(b, loc, v16f32, operand,
                                        loop->indices));
  }
  for (Operation &op : body->without_terminator()) {
    Value lhs = map.lookup(op.getOperand(0));
    Value result;
    if (isa<arith::MulFOp>(op)) {
      result = aievec::MulElemOp::create(b, loc, v16f32, lhs,
                                         map.lookup(op.getOperand(1)));
    } else if (isa<arith::AddFOp>(op)) {
      result = aievec::AddElemOp::create(b, loc, lhs,
                                         map.lookup(op.getOperand(1)));
    } else if (isa<arith::SubFOp>(op)) {
      result = aievec::SubElemOp::create(b, loc, lhs,
                                         map.lookup(op.getOperand(1)));
    } else {  // truncf to bf16
      Value zero = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(0));
      result = aievec::SRSOp::create(
          b, loc, VectorType::get({kLanes}, b.getBF16Type()), lhs, zero);
    }
    map.map(op.getResult(0), result);
  }
  vector::StoreOp::create(b, loc,
                          map.lookup(body->getTerminator()->getOperand(0)),
                          loop->operands.back(), loop->indices);
  genericOp.erase();
  return success();
}

class AMDAIEVectorizeEpiloguesPass
    : public impl::AMDAIEVectorizeEpiloguesBase<
          AMDAIEVectorizeEpiloguesPass> {
 public:
  AMDAIEVectorizeEpiloguesPass() = default;
  AMDAIEVectorizeEpiloguesPass(
      const AMDAIEVectorizeEpiloguesOptions &options)
      : AMDAIEVectorizeEpiloguesBase(options) {}

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<aievec::AIEVecDialect, arith::ArithDialect,
                    memref::MemRefDialect, scf::SCFDialect,
                    vector::VectorDialect>();
  }

  void runOnOperation() override {
    SmallVector<std::pair<linalg::GenericOp, RequantMatch>> requants;
    SmallVector<linalg::GenericOp> floatEpilogues;
    getOperation()->walk([&](linalg::GenericOp genericOp) {
      if (!genericOp.hasPureBufferSemantics()) return;
      if (requant) {
        if (std::optional<RequantMatch> match = matchRequant(genericOp)) {
          requants.emplace_back(genericOp, *match);
          return;
        }
      }
      if (floatOps && isFloatEpilogue(genericOp))
        floatEpilogues.push_back(genericOp);
    });
    for (auto [genericOp, match] : requants)
      (void)vectorizeRequant(genericOp, match, tagLift);
    for (linalg::GenericOp genericOp : floatEpilogues)
      (void)vectorizeFloatEpilogue(genericOp);
  }
};

}  // namespace

std::unique_ptr<Pass> createAMDAIEVectorizeEpiloguesPass(
    AMDAIEVectorizeEpiloguesOptions options) {
  return std::make_unique<AMDAIEVectorizeEpiloguesPass>(options);
}

}  // namespace mlir::iree_compiler::AMDAIE
