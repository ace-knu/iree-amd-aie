// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Vectorizes the int8 requantization epilogue of an integer contraction in
// core code.
//
// The epilogue (`matchRequant`: i32 accumulator -> * scale -> roundeven ->
// clamp -> i8) is an elementwise linalg.generic on the core's tile buffers,
// which AMDAIEVectorization leaves scalar and AMDAIEIntegerRequantization then
// turns into scalar i64 arithmetic: about 40 ns per element, a large part of a
// small contraction dispatch. Here it becomes, 16 lanes at a time,
//
//   acc64 = aievec.mul_elem(in, splat(M))     (i32 x i16, two MACs)
//   out   = aievec.srs(acc64, n)              (shift, round half to even,
//                                              saturate to i8)
//
// with M / 2^n the closest representation of the scale with a 15-bit M. That
// is the exact scale rounded once, like AMDAIEIntegerRequantization's 31-bit
// form, to about 3e-5 relative (a different int8 only for products within
// that of a rounding tie).
//
// It applies to generics whose operands have the same static shape and a
// contiguous innermost block of a multiple of 16 elements (the 8x8 tiles of a
// packed matmul output); anything else is left as it was.
//
// With `tagLift`, M and n are marked amdaie.lift (AMDAIELiftCoreConstants)
// and the outermost loop created here amdaie.lift_anchor, so that their loads
// go before it rather than into the loop body.

#include <cmath>

#include "aievec/AIEVecOps.h"
#include "iree-amd-aie/Transforms/Passes.h"
#include "iree-amd-aie/Transforms/Utils/AMDAIEUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"

#define DEBUG_TYPE "iree-amdaie-vectorize-requantization"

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

static LogicalResult vectorize(linalg::GenericOp genericOp, double scale,
                               bool tagLift) {
  auto inType = dyn_cast<MemRefType>(genericOp.getDpsInputs()[0].getType());
  auto outType = dyn_cast<MemRefType>(genericOp.getDpsInits()[0].getType());
  if (!inType || !outType || !inType.hasStaticShape() ||
      inType.getShape() != outType.getShape() ||
      !llvm::all_of(genericOp.getIndexingMapsArray(),
                    [](AffineMap map) { return map.isIdentity(); }))
    return failure();
  std::optional<std::pair<int64_t, int64_t>> mn = fixedPoint(scale);
  if (!mn) return failure();

  // Collapse the trailing dimensions both operands have contiguous.
  int64_t rank = inType.getRank();
  int64_t trailing =
      std::min(contiguousTrailingDims(inType), contiguousTrailingDims(outType));
  if (trailing == 0) return failure();
  int64_t block = 1;
  for (int64_t d = rank - trailing; d < rank; ++d)
    block *= inType.getDimSize(d);
  if (block % kLanes != 0) return failure();
  SmallVector<ReassociationIndices> reassociation;
  for (int64_t d = 0; d < rank - trailing; ++d) reassociation.push_back({d});
  reassociation.push_back(
      llvm::to_vector(llvm::seq<int64_t>(rank - trailing, rank)));

  OpBuilder b(genericOp);
  Location loc = genericOp.getLoc();
  Value in = memref::CollapseShapeOp::create(b, loc, genericOp.getDpsInputs()[0],
                                             reassociation);
  Value out = memref::CollapseShapeOp::create(b, loc, genericOp.getDpsInits()[0],
                                              reassociation);

  auto multiplier = arith::ConstantOp::create(
      b, loc, b.getIntegerAttr(b.getI16Type(), mn->first));
  auto shift = arith::ConstantOp::create(
      b, loc, b.getIntegerAttr(b.getI32Type(), mn->second));
  if (tagLift) {
    multiplier->setAttr("amdaie.lift", b.getUnitAttr());
    shift->setAttr("amdaie.lift", b.getUnitAttr());
  }
  Value splat = vector::BroadcastOp::create(
      b, loc, VectorType::get({kLanes}, b.getI16Type()), multiplier);

  // One loop per outer dimension of size > 1, then the block in steps of 16.
  Value zero = arith::ConstantIndexOp::create(b, loc, 0);
  Value one = arith::ConstantIndexOp::create(b, loc, 1);
  SmallVector<Value> indices;
  Operation *outermost = nullptr;
  for (int64_t d = 0; d < rank - trailing; ++d) {
    int64_t size = inType.getDimSize(d);
    if (size == 1) {
      indices.push_back(zero);
      continue;
    }
    auto loop = scf::ForOp::create(
        b, loc, zero, arith::ConstantIndexOp::create(b, loc, size), one);
    if (!outermost) outermost = loop;
    b.setInsertionPointToStart(loop.getBody());
    indices.push_back(loop.getInductionVar());
  }
  auto inner = scf::ForOp::create(
      b, loc, zero, arith::ConstantIndexOp::create(b, loc, block),
      arith::ConstantIndexOp::create(b, loc, kLanes));
  if (!outermost) outermost = inner;
  b.setInsertionPointToStart(inner.getBody());
  indices.push_back(inner.getInductionVar());
  Value acc = vector::LoadOp::create(
      b, loc, VectorType::get({kLanes}, b.getI32Type()), in, indices);
  Value product = aievec::MulElemOp::create(
      b, loc, VectorType::get({kLanes}, b.getI64Type()), acc, splat);
  Value result = aievec::SRSOp::create(
      b, loc, VectorType::get({kLanes}, b.getI8Type()), product, shift);
  vector::StoreOp::create(b, loc, result, out, indices);
  if (tagLift) outermost->setAttr("amdaie.lift_anchor", b.getUnitAttr());

  genericOp.erase();
  return success();
}

class AMDAIEVectorizeRequantizationPass
    : public impl::AMDAIEVectorizeRequantizationBase<
          AMDAIEVectorizeRequantizationPass> {
 public:
  AMDAIEVectorizeRequantizationPass() = default;
  AMDAIEVectorizeRequantizationPass(
      const AMDAIEVectorizeRequantizationOptions &options)
      : AMDAIEVectorizeRequantizationBase(options) {}

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<aievec::AIEVecDialect, arith::ArithDialect,
                    memref::MemRefDialect, scf::SCFDialect,
                    vector::VectorDialect>();
  }

  void runOnOperation() override {
    SmallVector<std::pair<linalg::GenericOp, double>> requants;
    getOperation()->walk([&](linalg::GenericOp genericOp) {
      if (!genericOp.hasPureBufferSemantics()) return;
      if (std::optional<double> scale = matchRequant(genericOp))
        requants.emplace_back(genericOp, *scale);
    });
    for (auto [genericOp, scale] : requants)
      (void)vectorize(genericOp, scale, tagLift);
  }
};

}  // namespace

std::unique_ptr<Pass> createAMDAIEVectorizeRequantizationPass(
    AMDAIEVectorizeRequantizationOptions options) {
  return std::make_unique<AMDAIEVectorizeRequantizationPass>(options);
}

}  // namespace mlir::iree_compiler::AMDAIE
