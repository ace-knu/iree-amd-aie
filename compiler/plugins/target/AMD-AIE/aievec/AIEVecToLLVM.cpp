//===- AIEVecToLLVM.cpp - AIEVec to LLVM dialect conversion ---------------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// (c) Copyright 2022 Xilinx Inc.
// (c) Copyright 2024 Advanced Micro Devices Inc.
//
//===----------------------------------------------------------------------===//

#include <numeric>

#include "AIEVecOps.h"
#include "AIEVecUtils.h"
#include "Passes.h"
#include "XLLVMDialect.h"
#include "iree-amd-aie/Transforms/Utils/AMDAIEUtils.h"
#include "iree-amd-aie/aie_runtime/AMDAIEEnums.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/PassManager.h"

using namespace mlir;

namespace mlir::iree_compiler::aievec {

inline static Value bitcastValueToType(OpBuilder &builder, Location loc,
                                       Value val, Type dstTy) {
  return LLVM::BitcastOp::create(builder, loc, dstTy, val).getResult();
}

// This function emits the instructions required to widen a 128b input vector
// into a 512b encoded as a vector<16xi32>. It first bitcasts it to a
// vector<4xi32> to respect the intrinsic signature.
inline static Value widen128bVectorValueTo512b(OpBuilder &builder, Location loc,
                                               Value val) {
  return xllvm::AIEVec2VectorSetI512I128IntrOp::create(
             builder, loc, VectorType::get({16}, builder.getI32Type()),
             bitcastValueToType(builder, loc, val,
                                VectorType::get({4}, builder.getI32Type())))
      .getResult();
}

// This function emits the instructions required to widen a 256b input vector
// into a 512b encoded as a vector<16xi32>. It first bitcasts it to a
// vector<8xi32> to respect the intrinsic signature. It will also materialize
// a constant 0, used as an insertion index.
inline static Value widen256bVectorValueTo512b(OpBuilder &builder, Location loc,
                                               Value val) {
  auto cst0 =
      LLVM::ConstantOp::create(builder, loc, builder.getI32Type(), (int32_t)0);
  return xllvm::AIEVec2VectorSetI512I256IntrOp::create(
             builder, loc, VectorType::get({16}, builder.getI32Type()),
             bitcastValueToType(builder, loc, val,
                                VectorType::get({8}, builder.getI32Type())),
             cst0)
      .getResult();
}

// This function emits the sequence of operations that forces a value into a
// specific type. This may include widening vectors to match a specific bit
// length.
static Value forceCastValueToType(OpBuilder &builder, Location loc, Value val,
                                  Type type) {
  Type valTy = val.getType();
  if (valTy == type) return val;
  auto srcVecTy = dyn_cast<VectorType>(valTy);
  if (srcVecTy) {
    auto dstVecTy = dyn_cast<VectorType>(type);
    assert(dstVecTy && "vector values cannot be forced into a non-vector type");
    assert(srcVecTy.getRank() == 1 && dstVecTy.getRank() == 1 &&
           "only flat 1D vectors can be force casted");
    int64_t dstVecLength =
        dstVecTy.getElementTypeBitWidth() * dstVecTy.getShape()[0];
    int64_t srcVecLength =
        srcVecTy.getElementTypeBitWidth() * srcVecTy.getShape()[0];
    if (srcVecLength != dstVecLength) {
      assert(srcVecLength < dstVecLength &&
             "only widening forced casts are supported");
      assert(dstVecLength == 512 &&
             (srcVecLength == 128 || srcVecLength == 256) &&
             "only 128b to 512b and 256b to 512b forced casts are supported");
      if (srcVecLength == 128)
        val = widen128bVectorValueTo512b(builder, loc, val);
      else
        val = widen256bVectorValueTo512b(builder, loc, val);
    }
  }
  return bitcastValueToType(builder, loc, val, type);
}

// This function emits the sequence of operations that forces a range of values
// to match the signature specified by the TypeRange. It can be used to convert
// the parameters of an op being converted to the types accepted by an
// intrinsic with a fixed signature that treats its inputs as "bags of bits".
static SmallVector<Value> forceCastOperandsToSignature(OpBuilder &builder,
                                                       Location loc,
                                                       ValueRange operands,
                                                       TypeRange signature) {
  return llvm::to_vector(llvm::map_range(
      llvm::zip_equal(operands, signature), [&](auto &&vt) -> Value {
        return forceCastValueToType(builder, loc, std::get<0>(vt),
                                    std::get<1>(vt));
      }));
}

// Cast the operands to the expected argument types, and then create a
// `TargetOp` with the casted operands.
template <typename TargetOp>
static TargetOp forceCastOperandsAndCreateTarget(
    ConversionPatternRewriter &rewriter, Location loc, ValueRange operands) {
  SmallVector<Type> argTypes =
      TargetOp::expectedArgTypes(rewriter.getContext());
  Type resultType = TargetOp::expectedResultType(rewriter.getContext());
  SmallVector<Value> signature =
      forceCastOperandsToSignature(rewriter, loc, operands, argTypes);
  return TargetOp::create(rewriter, loc, resultType, signature);
}

// Squashes the easy-to-read 16-bit square encoding into
// the 8-bit encoding the configuration register uses
uint32_t encodeSquare(uint32_t square) {
  uint32_t out = 0;
  out |= ((square >> 0) & 0x3) << 0;
  out |= ((square >> 4) & 0x3) << 2;
  out |= ((square >> 8) & 0x3) << 4;
  out |= ((square >> 12) & 0x3) << 6;
  return out & 0xFF;
}

static VectorType getFlattenedVectorType(VectorType vecTy) {
  if (vecTy.getRank() == 1) return vecTy;
  auto shape = vecTy.getShape();
  return VectorType::get(
      {std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<>())},
      vecTy.getElementType());
}

//
// The following information is obtained from the ISA specification:
//
// sgn_x: Sign mask of matrix X. If it is one, matrix X is interpreted as
// signed, else it treated as unsigned.
//
// sgn_y: Sign mask of matrix Y. If it is one, matrix Y is interpreted as
// signed, else it treated as unsigned.
//
// amode/bmode/cmode: config acc width, mul precision, and mul mode
// zero_acc: Zeroing of acc1. If it is one then acc1 is zeroed.
//
// shift16: Shift mask of acc1. If a bit is set the <<16 operation will be
// executed on acc1.
//
// sub_mul: Negation mask of the matrix multiplication result. If it is
// one the result of the operation will be negated.
//
// sub_acc1: Negation mask of acc1. If it is one acc1 will be negated.
//
// sub_acc2: Negation mask of acc2. If it is one acc2 will be negated.
//
// sub_mask: Negation mask of complex multiplications. Negates a term of a
// complex multiplication.

class DataPathConfiguration {
  // Dynamic zero accumulation r[0]
  // 0 – Use default first accumulator input to the postadder.
  // 1 – Replace default first accumulator with zeros.
  bool dynamicZeroAccumulation = 0;

  // Accumulator width (amode) r[2..1]
  // 0 – 32-bit integer accumulator lanes
  // 1 – 64-bit integer accumulator lanes
  // 2 – 32-bit single precision floating-point accumulator lanes
  uint32_t accumulatorWidth = 0;

  // Multiplication precision (bmode) r[4..3]
  // 0 – 8-bit x 4-bit OR 32-bit x 16-bit multiplication
  // 1 – 8-bit x 8-bit multiplication
  // 2 – 16-bit x 8-bit multiplication
  // 3 – 16-bit x 16-bit multiplication
  uint32_t multiplicationPrecision = 0;

  // Multiplication mode (cmode) r[7..5]
  uint32_t multiplicationMode = 0;

  // Sign Y r[8]
  // 0 – Y buffer has an unsigned datatype
  // 1 – Signed
  bool signY = false;
  // Sign X r[9]
  // 0 – X buffer has an unsigned datatype
  // 1 – Signed
  bool signX = false;

  // Accumulator left shift r[10]
  // Accumulator left shift by 16 bits. The operation only applies to the first
  // accumulator input and is applied to each individual lane. Depending on the
  // value of amode, either 32-bit or 64-bit integer accumulator lanes are
  // affected. For 32-bit floating-point accumulator lanes the behavior of
  // setting this bit is undefined.
  bool accumulatorLeftShift = false;

  // Dynamic mul negation r[11]
  // 0 – Do nothing.
  // 1 – Invert instruction behavior regarding negation of the multiplier
  //     results.
  bool dynamicMulNegation = false;

  // Dynamic acc0 negation r[12]
  // 0 – Do nothing.
  // 1 – Invert instruction behavior regarding negation of the first accumulator
  //     input.
  bool dynamicAcc0Negation = false;

  // Dynamic acc1 negation r[13]
  // 0 – Do nothing.
  // 1 – Invert instruction behavior regarding negation of the second
  //     accumulator input.
  bool dynamicAcc1Negation = false;

  // Dynamic term negation r[23..16]
  // Negation of terms in complex multiplications to allow complex handling.
  uint32_t dynamicTermNegation = 0;

 public:
  static uint32_t getAMode(Type elementType) {
    if (auto asInteger = dyn_cast<IntegerType>(elementType)) {
      if (asInteger.getWidth() == 32) {
        return 0;
      } else if (asInteger.getWidth() == 64) {
        return 1;
      }
      llvm_unreachable("Unsupported integer accumulate width");
    } else if (isa<FloatType>(elementType)) {
      return 2;
    }
    llvm_unreachable("Unsupported accumulator type");
  }
  static uint32_t getBMode(Type a, Type b) {
    auto aWidth = a.getIntOrFloatBitWidth();
    auto bWidth = b.getIntOrFloatBitWidth();
    if (aWidth == 8 && bWidth == 4) {
      return 0;
    } else if (aWidth == 32 && bWidth == 16) {
      return 0;
    } else if (aWidth == 8 && bWidth == 8) {
      return 1;
    } else if (aWidth == 16 && bWidth == 8) {
      return 2;
    } else if (aWidth == 16 && bWidth == 16) {
      return 3;
    }
    llvm_unreachable("Unsupported multiplication precision");
  }

  // Currently we only toggle 5 of the the cofiguration flags, when we use more
  // of them we can add more flags to the constructor.
  DataPathConfiguration(bool xSigned, bool ySigned, uint32_t aMode,
                        uint32_t bMode, uint32_t cMode)
      : accumulatorWidth(aMode),
        multiplicationPrecision(bMode),
        multiplicationMode(cMode),
        signY(ySigned),
        signX(xSigned) {}

  DataPathConfiguration() = default;

  uint32_t get() const {
    uint32_t output = static_cast<uint32_t>(dynamicZeroAccumulation) << 0 |
                      static_cast<uint32_t>(accumulatorWidth) << 1 |
                      static_cast<uint32_t>(multiplicationPrecision) << 3 |
                      static_cast<uint32_t>(multiplicationMode) << 5 |
                      static_cast<uint32_t>(signY) << 8 |
                      static_cast<uint32_t>(signX) << 9 |
                      static_cast<uint32_t>(accumulatorLeftShift) << 10 |
                      static_cast<uint32_t>(dynamicMulNegation) << 11 |
                      static_cast<uint32_t>(dynamicAcc0Negation) << 12 |
                      static_cast<uint32_t>(dynamicAcc1Negation) << 13 |
                      static_cast<uint32_t>(dynamicTermNegation) << 16;
    return output;
  }
};

class UPSOpConversion : public mlir::ConvertOpToLLVMPattern<aievec::UPSOp> {
 public:
  using ConvertOpToLLVMPattern<aievec::UPSOp>::ConvertOpToLLVMPattern;

 public:
  UPSOpConversion(LLVMTypeConverter &converter, AMDAIE::AMDAIEDevice device)
      : mlir::ConvertOpToLLVMPattern<aievec::UPSOp>(converter),
        device(device) {}

 private:
  AMDAIE::AMDAIEDevice device;

  LogicalResult matchAndRewrite(
      aievec::UPSOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    assert(AMDAIE::isAie2(device) && "UPSOp currently only supports AIE2.");
    Location loc = op.getLoc();

    Value result = op.getResult();
    VectorType resultType = cast<VectorType>(result.getType());
    Type resultScaTy = resultType.getElementType();
    VectorType flatResTy = getFlattenedVectorType(resultType);
    unsigned resultBitWidth = resultScaTy.getIntOrFloatBitWidth();
    int resultLanes = getVectorLaneSize(resultType);
    int resultVectorSize = resultBitWidth * resultLanes;

    Value opSrcVal = adaptor.getSource();
    auto srcVecTy = cast<VectorType>(opSrcVal.getType());
    auto fltSrcVecTy = getFlattenedVectorType(srcVecTy);
    if (srcVecTy != fltSrcVecTy)
      opSrcVal = vector::ShapeCastOp::create(rewriter, op.getLoc(), fltSrcVecTy,
                                             opSrcVal)
                     .getResult();

    // create xllvm intrinsic
    // Integer types
    Value upsIntrOp = nullptr;
    if (llvm::isa<IntegerType>(resultScaTy)) {
      // create constant for sign
      auto signCst = LLVM::ConstantOp::create(
          rewriter, loc, rewriter.getI32Type(), rewriter.getI32IntegerAttr(1));
      auto shiftCst =
          LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32Type(),
                                   rewriter.getI32IntegerAttr(op.getShift()));

      SmallVector<Value> operands({opSrcVal, shiftCst, signCst});
      if (resultVectorSize == 512) {
        if (resultBitWidth == 32) {
          // v16int16 -> v16acc32
          upsIntrOp = xllvm::AIEVec2Acc32V16I256UpsIntrOp::create(
              rewriter, loc, VectorType::get({8}, rewriter.getI64Type()),
              forceCastOperandsToSignature(
                  rewriter, loc, operands,
                  {VectorType::get({16}, rewriter.getI16Type()),
                   rewriter.getI32Type(), rewriter.getI32Type()}));
        } else if (resultBitWidth == 64) {
          // v8int32 -> v8acc64
          upsIntrOp = xllvm::AIEVec2Acc64V8I256UpsIntrOp::create(
              rewriter, loc, VectorType::get({8}, rewriter.getI64Type()),
              forceCastOperandsToSignature(
                  rewriter, loc, operands,
                  {VectorType::get({8}, rewriter.getI32Type()),
                   rewriter.getI32Type(), rewriter.getI32Type()}));
        }
      } else if (resultVectorSize == 1024) {
        Value src = opSrcVal;
        VectorType srcType = cast<VectorType>(src.getType());
        Type srcScaType = srcType.getElementType();
        unsigned srcBitWidth = srcScaType.getIntOrFloatBitWidth();

        if (resultBitWidth == 32 && srcBitWidth == 16) {
          // v32int16 -> v32acc32
          upsIntrOp = xllvm::AIEVec2Acc32V32I512UpsIntrOp::create(
              rewriter, loc, VectorType::get({16}, rewriter.getI64Type()),
              forceCastOperandsToSignature(
                  rewriter, loc, operands,
                  {VectorType::get({32}, rewriter.getI16Type()),
                   rewriter.getI32Type(), rewriter.getI32Type()}));
        } else if (resultBitWidth == 64 && srcBitWidth == 32) {
          // v16int32 -> v16acc64
          upsIntrOp = xllvm::AIEVec2Acc64V16I512UpsIntrOp::create(
              rewriter, loc, VectorType::get({16}, rewriter.getI64Type()),
              forceCastOperandsToSignature(
                  rewriter, loc, operands,
                  {VectorType::get({16}, rewriter.getI32Type()),
                   rewriter.getI32Type(), rewriter.getI32Type()}));
        } else if (resultBitWidth == 64 && srcBitWidth == 16) {
          // v16int16 -> v16acc64
          upsIntrOp = xllvm::AIEVec2Acc64V16I256UpsIntrOp::create(
              rewriter, loc, VectorType::get({16}, rewriter.getI64Type()),
              forceCastOperandsToSignature(
                  rewriter, loc, operands,
                  {VectorType::get({16}, rewriter.getI16Type()),
                   rewriter.getI32Type(), rewriter.getI32Type()}));
        } else if (resultBitWidth == 32 && srcBitWidth == 8) {
          // v32int8 -> v32acc32
          upsIntrOp = xllvm::AIEVec2Acc32V32I256UpsIntrOp::create(
              rewriter, loc, VectorType::get({16}, rewriter.getI64Type()),
              forceCastOperandsToSignature(
                  rewriter, loc, operands,
                  {VectorType::get({32}, rewriter.getI8Type()),
                   rewriter.getI32Type(), rewriter.getI32Type()}));
        }
      }
    } else {
      // Float types
      if (resultVectorSize == 512) {
        // v16bfloat16 -> v16accfloat
        upsIntrOp = xllvm::AIEVec2Vector16BF16ToV16AccFloatIntrOp::create(
            rewriter, loc, VectorType::get({8}, rewriter.getI64Type()),

            forceCastOperandsToSignature(
                rewriter, loc, {opSrcVal},
                {VectorType::get({16}, rewriter.getBF16Type())}));

      } else if (resultVectorSize == 1024) {
        // v32bfloat16 -> v32accfloat
        // The CPP example of the implementation is below:
        //   INTRINSIC(v32accfloat) ups_to_v32accfloat(v32bfloat16 a) {
        //     v16accfloat x0 = ups_to_v16accfloat(extract_v16bfloat16(a, 0));
        //     v16accfloat x1 = ups_to_v16accfloat(extract_v16bfloat16(a, 1));
        //     return concat(x0, x1);
        //   }
        auto indexZeroCst =
            LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32Type(),
                                     rewriter.getI32IntegerAttr(0));
        auto indexOneCst =
            LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32Type(),
                                     rewriter.getI32IntegerAttr(1));
        auto extractUps = [&](Value source, Value index) -> Value {
          auto extOp = xllvm::AIEVec2ExtI256I512IntrOp::create(
              rewriter, loc, VectorType::get({8}, rewriter.getI32Type()),
              forceCastOperandsToSignature(
                  rewriter, loc, {source, index},
                  {VectorType::get({16}, rewriter.getI32Type()),
                   rewriter.getI32Type()}));
          return xllvm::AIEVec2Vector16BF16ToV16AccFloatIntrOp::create(
              rewriter, loc, VectorType::get({8}, rewriter.getI64Type()),
              forceCastOperandsToSignature(
                  rewriter, loc, {extOp},
                  {VectorType::get({16}, rewriter.getBF16Type())}));
        };
        auto resLo = extractUps(opSrcVal, indexZeroCst);
        auto resHi = extractUps(opSrcVal, indexOneCst);
        // Concat the two 512-bit vector to a 1024-bit vector.
        // Note that given sources a0 and a1, the result is [a1; a0].
        upsIntrOp = xllvm::AIEVec2ConcatI1024I512IntrOp::create(
            rewriter, loc, VectorType::get({32}, rewriter.getI32Type()),
            forceCastOperandsToSignature(
                rewriter, loc, {resLo, resHi},
                {VectorType::get({16}, rewriter.getI32Type()),
                 VectorType::get({16}, rewriter.getI32Type())}));
      }
    }

    if (!upsIntrOp) {
      op.emitWarning() << "aievec.ups is not supported.\n";
      return failure();
    }

    // create bitcast for result if needed
    if (flatResTy != upsIntrOp.getType())
      upsIntrOp = LLVM::BitcastOp::create(rewriter, loc, flatResTy, upsIntrOp);

    if (flatResTy != resultType)
      upsIntrOp =
          vector::ShapeCastOp::create(rewriter, loc, resultType, upsIntrOp);

    rewriter.replaceOp(op, upsIntrOp);
    return success();
  }
};

class SRSOpConversion : public mlir::ConvertOpToLLVMPattern<aievec::SRSOp> {
 public:
  using ConvertOpToLLVMPattern<aievec::SRSOp>::ConvertOpToLLVMPattern;

 public:
  SRSOpConversion(LLVMTypeConverter &converter, AMDAIE::AMDAIEDevice device)
      : mlir::ConvertOpToLLVMPattern<aievec::SRSOp>(converter),
        device(device) {}

 private:
  AMDAIE::AMDAIEDevice device;

  /// aie2p: v16acc64 -> v16int8, as the 32-lane srs to int16 and a pack to
  /// int8 on the low half. Rounds half to even and saturates: the control
  /// registers are set here, each time (two scalar moves).
  LogicalResult lowerAie2P(aievec::SRSOp op, OpAdaptor adaptor,
                           ConversionPatternRewriter &rewriter) const {
    Location loc = op.getLoc();
    auto srcType = cast<VectorType>(op.getSource().getType());
    auto resType = cast<VectorType>(op.getResult().getType());
    if (srcType == VectorType::get({16}, rewriter.getF32Type()) &&
        resType == VectorType::get({16}, rewriter.getBF16Type()))
      return lowerAie2PToBF16(op, adaptor, rewriter);
    if (srcType != VectorType::get({16}, rewriter.getI64Type()) ||
        resType != VectorType::get({16}, rewriter.getI8Type())) {
      op.emitWarning() << "aievec.srs " << srcType << " -> " << resType
                       << " is not supported on aie2p.\n";
      return failure();
    }
    auto i32 = [&](int32_t value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32Type(),
                                      rewriter.getI32IntegerAttr(value));
    };
    // Control register 1: rounding mode, 12 = round half to even
    // (conv_even); register 0: saturation mode, 1 = saturate.
    xllvm::AIEVec2PSetCtrlRegIntrOp::create(rewriter, loc, i32(1), i32(12));
    xllvm::AIEVec2PSetCtrlRegIntrOp::create(rewriter, loc, i32(0), i32(1));
    SmallVector<int32_t> lanes32 = llvm::to_vector(llvm::seq<int32_t>(0, 32));
    SmallVector<int32_t> lanes16 = llvm::to_vector(llvm::seq<int32_t>(0, 16));
    Value src = adaptor.getSource();
    Value wide = LLVM::ShuffleVectorOp::create(rewriter, loc, src, src, lanes32);
    Value shift = adaptor.getShift();
    if (shift.getType() != rewriter.getI32Type())
      shift = LLVM::TruncOp::create(rewriter, loc, rewriter.getI32Type(), shift);
    Value i16s = xllvm::AIEVec2PI512V32Acc64SrsIntrOp::create(
        rewriter, loc, VectorType::get({32}, rewriter.getI16Type()), wide,
        shift, i32(1));
    Value i8s = xllvm::AIEVec2PPackI512I8I16IntrOp::create(
        rewriter, loc, VectorType::get({32}, rewriter.getI8Type()), i16s,
        i32(1));
    rewriter.replaceOpWithNewOp<LLVM::ShuffleVectorOp>(op, i8s, i8s, lanes16);
    return success();
  }

  /// aie2p: v16accfloat -> v16bf16, rounding to nearest even (arith.truncf's
  /// rounding; the control register is set here, each time).
  LogicalResult lowerAie2PToBF16(aievec::SRSOp op, OpAdaptor adaptor,
                                 ConversionPatternRewriter &rewriter) const {
    Location loc = op.getLoc();
    auto i32 = [&](int32_t value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32Type(),
                                      rewriter.getI32IntegerAttr(value));
    };
    xllvm::AIEVec2PSetCtrlRegIntrOp::create(rewriter, loc, i32(1), i32(12));
    Value src = adaptor.getSource();
    Value wide = LLVM::ShuffleVectorOp::create(
        rewriter, loc, src, src, llvm::to_vector(llvm::seq<int32_t>(0, 32)));
    Value bf16s = xllvm::AIEVec2PV32AccFloatToV32BF16IntrOp::create(
        rewriter, loc, VectorType::get({32}, rewriter.getBF16Type()), wide);
    rewriter.replaceOpWithNewOp<LLVM::ShuffleVectorOp>(
        op, bf16s, bf16s, llvm::to_vector(llvm::seq<int32_t>(0, 16)));
    return success();
  }

  LogicalResult matchAndRewrite(
      aievec::SRSOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    if (AMDAIE::isAie2P(device)) return lowerAie2P(op, adaptor, rewriter);
    assert(AMDAIE::isAie2(device) && "SRSOp currently only supports AIE2.");

    Value result = op.getResult();
    VectorType resultType = cast<VectorType>(result.getType());
    Type resultScaTy = resultType.getElementType();
    unsigned resultBitWidth = resultScaTy.getIntOrFloatBitWidth();
    int resultLanes = getVectorLaneSize(resultType);
    int resultVectorSize = resultBitWidth * resultLanes;

    // Integer types
    Value srsIntrOp = nullptr;
    if (llvm::isa<IntegerType>(resultScaTy)) {
      // create constant for sign
      auto signCst = LLVM::ConstantOp::create(
          rewriter, loc, rewriter.getI32Type(), rewriter.getI32IntegerAttr(1));

      // create xllvm intrinsic
      SmallVector<Value> operands(
          {adaptor.getSource(), adaptor.getShift(), signCst});
      if (resultVectorSize == 512) {
        if (resultBitWidth == 16) {
          // v32acc32 -> v32int16
          srsIntrOp = xllvm::AIEVec2I512V32Acc32SrsIntrOp::create(
              rewriter, loc, VectorType::get({32}, rewriter.getI16Type()),
              forceCastOperandsToSignature(
                  rewriter, loc, operands,
                  {VectorType::get({16}, rewriter.getI64Type()),
                   rewriter.getI32Type(), rewriter.getI32Type()}));
        } else if (resultBitWidth == 32) {
          // v16acc64 -> v16int32
          srsIntrOp = xllvm::AIEVec2I512V16Acc64SrsIntrOp::create(
              rewriter, loc, VectorType::get({16}, rewriter.getI32Type()),
              forceCastOperandsToSignature(
                  rewriter, loc, operands,
                  {VectorType::get({16}, rewriter.getI64Type()),
                   rewriter.getI32Type(), rewriter.getI32Type()}));
        }
      } else if (resultVectorSize == 256) {
        Value src = adaptor.getSource();
        VectorType srcType = cast<VectorType>(src.getType());
        Type srcScaType = srcType.getElementType();
        unsigned srcBitWidth = srcScaType.getIntOrFloatBitWidth();

        if (resultBitWidth == 16 && srcBitWidth == 32) {
          // v16acc32 -> v16int16
          srsIntrOp = xllvm::AIEVec2I256V16Acc32SrsIntrOp::create(
              rewriter, loc, VectorType::get({16}, rewriter.getI16Type()),
              forceCastOperandsToSignature(
                  rewriter, loc, operands,
                  {VectorType::get({8}, rewriter.getI64Type()),
                   rewriter.getI32Type(), rewriter.getI32Type()}));
        } else if (resultBitWidth == 8 && srcBitWidth == 32) {
          // v32acc32 -> v32int8
          srsIntrOp = xllvm::AIEVec2I256V32Acc32SrsIntrOp::create(
              rewriter, loc, VectorType::get({32}, rewriter.getI8Type()),
              forceCastOperandsToSignature(
                  rewriter, loc, operands,
                  {VectorType::get({16}, rewriter.getI64Type()),
                   rewriter.getI32Type(), rewriter.getI32Type()}));
        } else if (resultBitWidth == 16 && srcBitWidth == 64) {
          // v16acc64 -> v16int16
          srsIntrOp = xllvm::AIEVec2I256V16Acc64SrsIntrOp::create(
              rewriter, loc, VectorType::get({16}, rewriter.getI16Type()),
              forceCastOperandsToSignature(
                  rewriter, loc, operands,
                  {VectorType::get({16}, rewriter.getI64Type()),
                   rewriter.getI32Type(), rewriter.getI32Type()}));
        } else if (resultBitWidth == 32 && srcBitWidth == 64) {
          // v8acc64 -> v8int32
          srsIntrOp = xllvm::AIEVec2I256V8Acc64SrsIntrOp::create(
              rewriter, loc, VectorType::get({8}, rewriter.getI32Type()),
              forceCastOperandsToSignature(
                  rewriter, loc, operands,
                  {VectorType::get({8}, rewriter.getI64Type()),
                   rewriter.getI32Type(), rewriter.getI32Type()}));
        }
      }
    } else {
      // Float types
      if (resultVectorSize == 256) {
        // v16accfloat -> v16bfloat16
        srsIntrOp = xllvm::AIEVec2Vector16AccFloatToV16BF16IntrOp::create(
            rewriter, loc, VectorType::get({16}, rewriter.getBF16Type()),
            forceCastOperandsToSignature(
                rewriter, loc, {adaptor.getSource()},
                {VectorType::get({8}, rewriter.getI64Type())}));
      } else if (resultVectorSize == 512) {
        auto indexZeroCst =
            LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32Type(),
                                     rewriter.getI32IntegerAttr(0));
        auto indexOneCst =
            LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32Type(),
                                     rewriter.getI32IntegerAttr(1));
        auto extractSrs = [&](Value source, Value index) -> Value {
          auto extOp = xllvm::AIEVec2ExtI512I1024IntrOp::create(
              rewriter, loc, VectorType::get({16}, rewriter.getI32Type()),
              forceCastOperandsToSignature(
                  rewriter, loc, {source, index},
                  {VectorType::get({32}, rewriter.getI32Type()),
                   rewriter.getI32Type()}));
          return xllvm::AIEVec2Vector16AccFloatToV16BF16IntrOp::create(
              rewriter, loc, VectorType::get({16}, rewriter.getBF16Type()),
              forceCastOperandsToSignature(
                  rewriter, loc, {extOp},
                  {VectorType::get({8}, rewriter.getI64Type())}));
        };
        auto resLo = extractSrs(adaptor.getSource(), indexZeroCst);
        auto resHi = extractSrs(adaptor.getSource(), indexOneCst);
        // Concat the two 256-bit vector to a 512-bit vector.
        // Note that given sources a0 and a1, the result is [a1; a0].
        srsIntrOp = xllvm::AIEVec2ConcatI512I256IntrOp::create(
            rewriter, loc, VectorType::get({16}, rewriter.getI32Type()),
            forceCastOperandsToSignature(
                rewriter, loc, {resLo, resHi},
                {VectorType::get({8}, rewriter.getI32Type()),
                 VectorType::get({8}, rewriter.getI32Type())}));
      }
    }

    if (!srsIntrOp) {
      op.emitWarning() << "aievec.srs is not supported.\n";
      return failure();
    }

    // create bitcast for result if needed
    if (op.getResult().getType() != srsIntrOp.getType()) {
      rewriter.replaceOpWithNewOp<LLVM::BitcastOp>(op, op.getResult().getType(),
                                                   srsIntrOp);
    } else {
      rewriter.replaceOp(op, srsIntrOp);
    }

    return success();
  }
};

/// aie2p: `vector<16xi32>` x `vector<16xi16>` -> `vector<16xi64>`, as
/// aie_api's int32 x int16 multiply: the high 16-bit halves of `lhs` (signed)
/// times `rhs` into a zeroed accumulator, then the low halves (unsigned) times
/// `rhs` added to that accumulator shifted left by 16. `rhs` must be a splat
/// (its 16 lanes are repeated to the 32 the 16x16 MAC reads).
/// The fp32 lanes of `v` (16 or 32 wide) as 32 lanes, the upper ones unused
/// when `v` has 16.
static Value widenTo32(ConversionPatternRewriter &rewriter, Location loc,
                       Value v) {
  if (cast<VectorType>(v.getType()).getNumElements() == 32) return v;
  return LLVM::ShuffleVectorOp::create(
      rewriter, loc, v, v, llvm::to_vector(llvm::seq<int32_t>(0, 32)));
}

/// `v` (32 fp32 lanes) as three bf16 vectors whose sum is `v` to fp32
/// precision: hi = bf16(v), mid = bf16(v - hi), lo = bf16(v - hi - mid).
static std::array<Value, 3> splitToBF16(ConversionPatternRewriter &rewriter,
                                        Location loc, Value v, Value one,
                                        Value conf) {
  auto v32bf16 = VectorType::get({32}, rewriter.getBF16Type());
  auto v32f32 = VectorType::get({32}, rewriter.getF32Type());
  std::array<Value, 3> parts;
  Value rest = v;
  for (int i = 0; i < 3; ++i) {
    parts[i] = xllvm::AIEVec2PV32AccFloatToV32BF16IntrOp::create(
        rewriter, loc, v32bf16, rest);
    if (i < 2) {
      rest = xllvm::AIEVec2PBfMscConfIntrOp::create(rewriter, loc, v32f32,
                                                    parts[i], one, rest, conf);
    }
  }
  return parts;
}

class MulElemOpConversion
    : public mlir::ConvertOpToLLVMPattern<aievec::MulElemOp> {
 public:
  MulElemOpConversion(LLVMTypeConverter &converter, AMDAIE::AMDAIEDevice device)
      : mlir::ConvertOpToLLVMPattern<aievec::MulElemOp>(converter),
        device(device) {}

 private:
  AMDAIE::AMDAIEDevice device;

  /// fp32 x fp32 as aie_api does it: both split into three bf16 parts, the
  /// nine partial products accumulated in fp32, smallest first.
  LogicalResult lowerF32(aievec::MulElemOp op, OpAdaptor adaptor,
                         ConversionPatternRewriter &rewriter) const {
    Location loc = op.getLoc();
    // Configuration word 60: fp32 accumulator lanes (amode 2), bf16 x bf16
    // (bmode 3), elementwise (cmode 1).
    Value conf = LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32Type(),
                                          rewriter.getI32IntegerAttr(60));
    auto v32bf16 = VectorType::get({32}, rewriter.getBF16Type());
    auto v32f32 = VectorType::get({32}, rewriter.getF32Type());
    Value one = LLVM::ConstantOp::create(
        rewriter, loc, v32bf16,
        DenseElementsAttr::get(v32bf16, rewriter.getFloatAttr(
                                            rewriter.getBF16Type(), 1.0)));
    std::array<Value, 3> a = splitToBF16(
        rewriter, loc, widenTo32(rewriter, loc, adaptor.getLhs()), one, conf);
    std::array<Value, 3> b = splitToBF16(
        rewriter, loc, widenTo32(rewriter, loc, adaptor.getRhs()), one, conf);
    // (i, j) pairs from the smallest partial product to the largest.
    static constexpr std::pair<int, int> kOrder[] = {
        {2, 2}, {2, 1}, {1, 2}, {2, 0}, {1, 1}, {0, 2}, {1, 0}, {0, 1}, {0, 0}};
    Value acc = xllvm::AIEVec2PBfMulConfIntrOp::create(
        rewriter, loc, v32f32, a[kOrder[0].first], b[kOrder[0].second], conf);
    for (auto [i, j] : ArrayRef(kOrder).drop_front()) {
      acc = xllvm::AIEVec2PBfMacConfIntrOp::create(rewriter, loc, v32f32, a[i],
                                                   b[j], acc, conf);
    }
    rewriter.replaceOpWithNewOp<LLVM::ShuffleVectorOp>(
        op, acc, acc, llvm::to_vector(llvm::seq<int32_t>(0, 16)));
    return success();
  }

  LogicalResult matchAndRewrite(
      aievec::MulElemOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type i16 = rewriter.getI16Type(), i32 = rewriter.getI32Type(),
         i64 = rewriter.getI64Type();
    VectorType v16f32 = VectorType::get({16}, rewriter.getF32Type());
    if (AMDAIE::isAie2P(device) && op.getLhs().getType() == v16f32 &&
        op.getRhs().getType() == v16f32 && op.getResult().getType() == v16f32)
      return lowerF32(op, adaptor, rewriter);
    if (!AMDAIE::isAie2P(device) ||
        op.getLhs().getType() != VectorType::get({16}, i32) ||
        op.getRhs().getType() != VectorType::get({16}, i16) ||
        op.getResult().getType() != VectorType::get({16}, i64)) {
      op.emitWarning() << "aievec.mul_elem is only supported on aie2p as "
                          "vector<16xi32> x vector<16xi16>.\n";
      return failure();
    }
    auto cst = [&](int32_t value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i32,
                                      rewriter.getI32IntegerAttr(value));
    };
    Value lhs = adaptor.getLhs();
    Value undef = LLVM::UndefOp::create(rewriter, loc, lhs.getType());
    // vshuffle mode 2: the low 16 bits of each lane; mode 3: the high 16 bits.
    Value lo = xllvm::AIEVec2PVectorShuffleIntrOp::create(
        rewriter, loc, VectorType::get({16}, i32), lhs, undef, cst(2));
    Value hi = xllvm::AIEVec2PVectorShuffleIntrOp::create(
        rewriter, loc, VectorType::get({16}, i32), lhs, undef, cst(3));
    Value rhs = adaptor.getRhs();
    Value rhs32 = LLVM::ShuffleVectorOp::create(
        rewriter, loc, rhs, rhs, llvm::to_vector(llvm::seq<int32_t>(0, 32)));
    Value acc = LLVM::UndefOp::create(rewriter, loc, VectorType::get({32}, i64));
    // Configuration words (DataPathConfiguration): 64-bit accumulator lanes
    // (amode 1), 16x16 multiply (bmode 3), elementwise (cmode 2), Y signed;
    // first: X signed and the accumulator input zeroed (859); second: X
    // unsigned and the accumulator input shifted left by 16 (1370).
    acc = xllvm::AIEVec2PMacConfAcc64IntrOp::create(
        rewriter, loc, VectorType::get({32}, i64), hi, rhs32, acc, cst(859));
    acc = xllvm::AIEVec2PMacConfAcc64IntrOp::create(
        rewriter, loc, VectorType::get({32}, i64), lo, rhs32, acc, cst(1370));
    rewriter.replaceOpWithNewOp<LLVM::ShuffleVectorOp>(
        op, acc, acc, llvm::to_vector(llvm::seq<int32_t>(0, 16)));
    return success();
  }
};

/// aie2p: `vector<16xf32>` lhs +/- rhs on the fp32 accumulator adder.
template <typename SrcOpTy, typename IntrOpTy>
class AddSubElemOpConversion : public mlir::ConvertOpToLLVMPattern<SrcOpTy> {
 public:
  AddSubElemOpConversion(LLVMTypeConverter &converter,
                         AMDAIE::AMDAIEDevice device)
      : mlir::ConvertOpToLLVMPattern<SrcOpTy>(converter), device(device) {}

 private:
  AMDAIE::AMDAIEDevice device;

  LogicalResult matchAndRewrite(
      SrcOpTy op, typename SrcOpTy::Adaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    if (!AMDAIE::isAie2P(device) ||
        op.getType() != VectorType::get({16}, rewriter.getF32Type())) {
      op.emitWarning() << op->getName()
                       << " is only supported on aie2p as vector<16xf32>.\n";
      return failure();
    }
    // The 16 lanes, then 48 unused (poison) ones.
    SmallVector<int32_t> mask(64, -1);
    for (int32_t i = 0; i < 16; ++i) mask[i] = i;
    auto widen = [&](Value v) -> Value {
      return LLVM::ShuffleVectorOp::create(rewriter, loc, v, v, mask);
    };
    Value conf = LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32Type(),
                                          rewriter.getI32IntegerAttr(60));
    Value sum = IntrOpTy::create(
        rewriter, loc, VectorType::get({64}, rewriter.getF32Type()),
        widen(adaptor.getLhs()), widen(adaptor.getRhs()), conf);
    rewriter.replaceOpWithNewOp<LLVM::ShuffleVectorOp>(
        op, sum, sum, llvm::to_vector(llvm::seq<int32_t>(0, 16)));
    return success();
  }
};

/// aie2p: signed `vector<16xi8>` max, on the 64-lane vmax with the upper
/// lanes unused.
class MaxElemOpConversion
    : public mlir::ConvertOpToLLVMPattern<aievec::MaxElemOp> {
 public:
  MaxElemOpConversion(LLVMTypeConverter &converter, AMDAIE::AMDAIEDevice device)
      : mlir::ConvertOpToLLVMPattern<aievec::MaxElemOp>(converter),
        device(device) {}

 private:
  AMDAIE::AMDAIEDevice device;

  LogicalResult matchAndRewrite(
      aievec::MaxElemOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type i8 = rewriter.getI8Type();
    if (!AMDAIE::isAie2P(device) || op.getType() != VectorType::get({16}, i8)) {
      op.emitWarning() << "aievec.max_elem is only supported on aie2p as "
                          "vector<16xi8>.\n";
      return failure();
    }
    SmallVector<int32_t> mask(64, -1);
    for (int32_t i = 0; i < 16; ++i) mask[i] = i;
    auto widen = [&](Value v) -> Value {
      return LLVM::ShuffleVectorOp::create(rewriter, loc, v, v, mask);
    };
    auto v64i8 = VectorType::get({64}, i8);
    auto resultType = LLVM::LLVMStructType::getLiteral(
        rewriter.getContext(),
        {v64i8, VectorType::get({2}, rewriter.getI32Type())});
    Value sign = LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32Type(),
                                          rewriter.getI32IntegerAttr(1));
    Value maxAndMask = xllvm::AIEVec2PVmaxLt8IntrOp::create(
        rewriter, loc, resultType, widen(adaptor.getLhs()),
        widen(adaptor.getRhs()), sign);
    Value max = LLVM::ExtractValueOp::create(rewriter, loc, maxAndMask, 0);
    rewriter.replaceOpWithNewOp<LLVM::ShuffleVectorOp>(
        op, max, max, llvm::to_vector(llvm::seq<int32_t>(0, 16)));
    return success();
  }
};

using AddElemOpConversion =
    AddSubElemOpConversion<aievec::AddElemOp,
                           xllvm::AIEVec2PAccFloatAddConfIntrOp>;
using SubElemOpConversion =
    AddSubElemOpConversion<aievec::SubElemOp,
                           xllvm::AIEVec2PAccFloatSubConfIntrOp>;

class MatMulOpConversion
    : public mlir::ConvertOpToLLVMPattern<aievec::MatMulOp> {
  using ConvertOpToLLVMPattern<aievec::MatMulOp>::ConvertOpToLLVMPattern;

 public:
  MatMulOpConversion(LLVMTypeConverter &converter, AMDAIE::AMDAIEDevice device)
      : mlir::ConvertOpToLLVMPattern<aievec::MatMulOp>(converter),
        device(device) {}

 private:
  AMDAIE::AMDAIEDevice device;

  LogicalResult matchAndRewrite(
      aievec::MatMulOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    DataPathConfiguration configuration;
    Value lhs = op.getLhs();
    Value rhs = op.getRhs();
    Value acc = op.getAcc();

    auto lhsVecTy = cast<VectorType>(lhs.getType());
    auto rhsVecTy = cast<VectorType>(rhs.getType());
    auto accVecTy = cast<VectorType>(acc.getType());

    Type accElType = accVecTy.getElementType();
    Type lhsElType = lhsVecTy.getElementType();
    Type rhsElType = rhsVecTy.getElementType();

    uint32_t aMode = DataPathConfiguration::getAMode(accElType);
    uint32_t bMode = DataPathConfiguration::getBMode(lhsElType, rhsElType);

    bool signX = 0;
    bool signY = 0;
    if (isa<IntegerType>(accElType)) {
      signX = cast<IntegerType>(lhsElType).isUnsigned() ? 0 : 1;
      signY = cast<IntegerType>(rhsElType).isUnsigned() ? 0 : 1;
    }
    configuration = {signX, signY, aMode, bMode,
                     /*cMode=*/0};

    // Flatten the inputs
    VectorType lhsFlattenedVecTy = getFlattenedVectorType(lhsVecTy);
    VectorType rhsFlattenedVecTy = getFlattenedVectorType(rhsVecTy);
    VectorType accFlattenedVecTy = getFlattenedVectorType(accVecTy);
    lhs = vector::ShapeCastOp::create(rewriter, loc, lhsFlattenedVecTy, lhs);
    rhs = vector::ShapeCastOp::create(rewriter, loc, rhsFlattenedVecTy, rhs);
    acc = vector::ShapeCastOp::create(rewriter, loc, accFlattenedVecTy, acc);

    Type i32ty = rewriter.getI32Type();
    auto confCst = LLVM::ConstantOp::create(
        rewriter, loc, i32ty, rewriter.getI32IntegerAttr(configuration.get()));
    SmallVector<Value> operands({lhs, rhs, acc, confCst});
    Value matMulResVal;

    if (isa<Float32Type>(accVecTy.getElementType())) {
      if (!AMDAIE::isAie2(device)) {
        llvm_unreachable(
            "no support for float matmul except for AIE2, for now");
      }
      matMulResVal =
          forceCastOperandsAndCreateTarget<xllvm::AIEVec2MacConfBF16IntrOp>(
              rewriter, loc, {lhs, rhs, acc, confCst});
    } else {
      // In the case that it's i32 accumulation.
      if (AMDAIE::isAie2P(device)) {
        matMulResVal =
            forceCastOperandsAndCreateTarget<xllvm::AIEVec2PMacConfAcc64IntrOp>(
                rewriter, loc, {lhs, rhs, acc, confCst});
      }

      else if (AMDAIE::isAie2(device)) {
        matMulResVal =
            forceCastOperandsAndCreateTarget<xllvm::AIEVec2MacConfAcc32IntrOp>(
                rewriter, loc, {lhs, rhs, acc, confCst});
      }

      else {
        llvm_unreachable("Int matmul not supported on this device, for now");
      }
    }
    auto castFromAcc =
        bitcastValueToType(rewriter, loc, matMulResVal, accFlattenedVecTy);
    rewriter.replaceOpWithNewOp<vector::ShapeCastOp>(op, op.getType(),
                                                     castFromAcc);

    return success();
  }
};

// This pattern folds aievec.cast op. For AIE2, the accumulators are in 32/64
// bits, and the vectors are in 4/8/16/32 bits. Hence, we don't have to
// explicitly express the casting between accumulators and vectors at the LLVM
// dialect level. The backend LLVM compiler will decide the correct accumulator
// or vector registers given the ops and intrinsics.
class FoldAIECastOps : public mlir::ConvertOpToLLVMPattern<aievec::CastOp> {
  using ConvertOpToLLVMPattern<aievec::CastOp>::ConvertOpToLLVMPattern;

 public:
  FoldAIECastOps(LLVMTypeConverter &converter, AMDAIE::AMDAIEDevice device)
      : mlir::ConvertOpToLLVMPattern<aievec::CastOp>(converter),
        device(device) {}

 private:
  AMDAIE::AMDAIEDevice device;

  LogicalResult matchAndRewrite(
      aievec::CastOp castOp, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    assert(AMDAIE::isAie2(device) && "CastOp currently only supports AIE2.");
    rewriter.replaceOp(castOp, adaptor.getSource());
    return success();
  }
};

class ShuffleOpConversion
    : public mlir::ConvertOpToLLVMPattern<aievec::ShuffleOp> {
  using ConvertOpToLLVMPattern<aievec::ShuffleOp>::ConvertOpToLLVMPattern;

 public:
  ShuffleOpConversion(LLVMTypeConverter &converter, AMDAIE::AMDAIEDevice device)
      : mlir::ConvertOpToLLVMPattern<aievec::ShuffleOp>(converter),
        device(device) {}

 private:
  AMDAIE::AMDAIEDevice device;

  LogicalResult matchAndRewrite(
      aievec::ShuffleOp shuffleOp, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    bool isAie2 = AMDAIE::isAie2(device);
    bool isAie2P = AMDAIE::isAie2P(device);
    if (!isAie2 && !isAie2P) {
      return rewriter.notifyMatchFailure(
          shuffleOp, "aievec.shuffle is only lowered for AIE2 and AIE2P");
    }
    auto loc = shuffleOp.getLoc();
    auto lhs = adaptor.getLhs();
    auto rhs = adaptor.getRhs();
    auto i32ty = rewriter.getI32Type();
    auto v16xi32ty = VectorType::get({16}, i32ty);
    if (!rhs) {
      // Single-operand modes ignore the second operand. AIE2 has a dedicated
      // undef intrinsic for it; AIE2P has none, so use a plain LLVM undef.
      rhs = isAie2
                ? xllvm::AIEVec2UndefV16I32IntrOp::create(rewriter, loc,
                                                          v16xi32ty)
                      .getResult()
                : LLVM::UndefOp::create(rewriter, loc, v16xi32ty).getResult();
    }

    auto modeAttrVal =
        LLVM::ConstantOp::create(rewriter, loc, i32ty,
                                 static_cast<int32_t>(shuffleOp.getMode()))
            .getResult();
    SmallVector<Value> operands = forceCastOperandsToSignature(
        rewriter, loc,
        /*operands=*/{lhs, rhs, modeAttrVal},
        /*signature=*/{v16xi32ty, v16xi32ty, i32ty});
    Value vShuffleVal =
        isAie2 ? xllvm::AIEVec2VectorShuffleIntrOp::create(rewriter, loc,
                                                          v16xi32ty, operands)
                     .getResult()
               : xllvm::AIEVec2PVectorShuffleIntrOp::create(
                     rewriter, loc, v16xi32ty, operands)
                     .getResult();

    vShuffleVal = forceCastValueToType(rewriter, loc, vShuffleVal,
                                       shuffleOp.getResult().getType());

    rewriter.replaceOp(shuffleOp, vShuffleVal);

    return success();
  }
};

class ShiftOpConversion : public mlir::ConvertOpToLLVMPattern<aievec::ShiftOp> {
 public:
  using ConvertOpToLLVMPattern<aievec::ShiftOp>::ConvertOpToLLVMPattern;

 public:
  ShiftOpConversion(LLVMTypeConverter &converter, AMDAIE::AMDAIEDevice device)
      : mlir::ConvertOpToLLVMPattern<aievec::ShiftOp>(converter),
        device(device) {}

 private:
  AMDAIE::AMDAIEDevice device;

  LogicalResult matchAndRewrite(
      aievec::ShiftOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    assert(AMDAIE::isAie2(device) && "ShiftOp currently only supports AIE2.");
    Location loc = op.getLoc();

    Value result = op.getResult();
    VectorType resultType = cast<VectorType>(result.getType());
    Type resultScaTy = resultType.getElementType();
    unsigned resultBitWidth = resultScaTy.getIntOrFloatBitWidth();
    int resultLanes = getVectorLaneSize(resultType);
    int resultVectorSize = resultBitWidth * resultLanes;

    if (resultVectorSize != 512) {
      op.emitWarning() << "aievec.shift conversion with result vector size "
                       << resultVectorSize << " is not implemented.\n";
      return failure();
    }

    // assume step is always zero
    auto stepCst = LLVM::ConstantOp::create(
        rewriter, loc, rewriter.getI32Type(), rewriter.getI32IntegerAttr(0));

    // create xllvm intrinsic
    Value shiftOp = nullptr;
    SmallVector<Value> operands(
        {adaptor.getLhs(), adaptor.getRhs(), stepCst, adaptor.getShift()});
    if (llvm::isa<IntegerType>(resultScaTy)) {
      // Integer types
      shiftOp = xllvm::AIEVec2VectorShiftI512I512IntrOp::create(
          rewriter, loc, VectorType::get({16}, rewriter.getI32Type()),
          forceCastOperandsToSignature(
              rewriter, loc, operands,
              {VectorType::get({16}, rewriter.getI32Type()),
               VectorType::get({16}, rewriter.getI32Type()),
               rewriter.getI32Type(), rewriter.getI32Type()}));
    } else {
      // Float types
      shiftOp = xllvm::AIEVec2VectorShiftBF512BF512IntrOp::create(
          rewriter, loc, VectorType::get({32}, rewriter.getBF16Type()),
          forceCastOperandsToSignature(
              rewriter, loc, operands,
              {VectorType::get({32}, rewriter.getBF16Type()),
               VectorType::get({32}, rewriter.getBF16Type()),
               rewriter.getI32Type(), rewriter.getI32Type()}));
    }

    // create bitcast for result
    rewriter.replaceOpWithNewOp<LLVM::BitcastOp>(op, op.getResult().getType(),
                                                 shiftOp);

    return success();
  }
};

class ExtOpConversion : public mlir::ConvertOpToLLVMPattern<aievec::ExtOp> {
 public:
  using ConvertOpToLLVMPattern<aievec::ExtOp>::ConvertOpToLLVMPattern;

 public:
  ExtOpConversion(LLVMTypeConverter &converter, AMDAIE::AMDAIEDevice device)
      : mlir::ConvertOpToLLVMPattern<aievec::ExtOp>(converter),
        device(device) {}

 private:
  AMDAIE::AMDAIEDevice device;

  LogicalResult matchAndRewrite(
      aievec::ExtOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    assert(AMDAIE::isAie2(device) && "ExtOp currently only supports AIE2.");
    Location loc = op.getLoc();

    Value src = adaptor.getSource();
    VectorType srcType = cast<VectorType>(src.getType());
    Type srcScalarType = srcType.getElementType();
    unsigned srcBitWidth = srcScalarType.getIntOrFloatBitWidth();
    int srcLanes = getVectorLaneSize(srcType);
    int srcVectorSize = srcBitWidth * srcLanes;

    Value result = op.getResult();
    VectorType resultType = cast<VectorType>(result.getType());
    Type resultScaTy = resultType.getElementType();
    unsigned resultBitWidth = resultScaTy.getIntOrFloatBitWidth();
    int resultLanes = getVectorLaneSize(resultType);
    int resultVectorSize = resultBitWidth * resultLanes;

    // create constant for index
    auto indexCst =
        LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32Type(),
                                 rewriter.getI32IntegerAttr(op.getIndex()));

    // create xllvm intrinsic
    SmallVector<Value> operands({adaptor.getSource(), indexCst});
    Value extOp = nullptr;
    // Integer types
    if (resultVectorSize == 256 && srcVectorSize == 512) {
      extOp = xllvm::AIEVec2ExtI256I512IntrOp::create(
          rewriter, loc, VectorType::get({8}, rewriter.getI32Type()),
          forceCastOperandsToSignature(
              rewriter, loc, operands,
              {VectorType::get({16}, rewriter.getI32Type()),
               rewriter.getI32Type()}));
    } else if (resultVectorSize == 512 && srcVectorSize == 1024) {
      extOp = xllvm::AIEVec2ExtI512I1024IntrOp::create(
          rewriter, loc, VectorType::get({16}, rewriter.getI32Type()),
          forceCastOperandsToSignature(
              rewriter, loc, operands,
              {VectorType::get({32}, rewriter.getI32Type()),
               rewriter.getI32Type()}));
    } else if (resultVectorSize == 256 && srcVectorSize == 1024) {
      extOp = xllvm::AIEVec2ExtI256I1024IntrOp::create(
          rewriter, loc, VectorType::get({8}, rewriter.getI32Type()),
          forceCastOperandsToSignature(
              rewriter, loc, operands,
              {VectorType::get({32}, rewriter.getI32Type()),
               rewriter.getI32Type()}));
    } else if (resultVectorSize == 128 && srcVectorSize == 512) {
      auto shiftOp = adaptor.getSource();
      if (op.getIndex() > 0) {
        auto undefOp = xllvm::AIEVec2UndefV16I32IntrOp::create(
            rewriter, loc, VectorType::get({16}, rewriter.getI32Type()));
        auto stepCst =
            LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32Type(),
                                     rewriter.getI32IntegerAttr(0));
        auto shiftCst = LLVM::ConstantOp::create(
            rewriter, loc, rewriter.getI32Type(),
            rewriter.getI32IntegerAttr(op.getIndex() * 16));
        SmallVector<Value> shiftOperands{adaptor.getSource(), undefOp, stepCst,
                                         shiftCst};
        // Right shift the source vector in index * 16 bytes (i.e. in index *
        // 128 bits). The integer index is expected to be 0 to 3.
        shiftOp = xllvm::AIEVec2VectorShiftI512I512IntrOp::create(
            rewriter, loc, VectorType::get({16}, rewriter.getI32Type()),
            forceCastOperandsToSignature(
                rewriter, loc, shiftOperands,
                {VectorType::get({16}, rewriter.getI32Type()),
                 VectorType::get({16}, rewriter.getI32Type()),
                 rewriter.getI32Type(), rewriter.getI32Type()}));
      }
      // The underlying intrinsic takes a source vector and extract the lowest
      // 128-bit. i.e. it always extracts the input vector with index = 0.
      extOp = xllvm::AIEVec2ExtI128I512IntrOp::create(
          rewriter, loc, VectorType::get({4}, rewriter.getI32Type()),
          forceCastOperandsToSignature(
              rewriter, loc, /*operands=*/{shiftOp},
              {VectorType::get({16}, rewriter.getI32Type())}));
    } else {
      op.emitWarning() << "aievec.ext with " << srcVectorSize
                       << "-bit source, and " << resultVectorSize
                       << "-bit result is not supported.\n";
      return failure();
    }

    // create bitcast for result
    if (op.getResult().getType() != extOp.getType()) {
      rewriter.replaceOpWithNewOp<LLVM::BitcastOp>(op, op.getResult().getType(),
                                                   extOp);
    } else {
      rewriter.replaceOp(op, extOp);
    }

    return success();
  }
};

struct ConvertAIEVecToLLVMPass
    : public PassWrapper<ConvertAIEVecToLLVMPass, OperationPass<ModuleOp>> {
  StringRef getArgument() const override { return "convert-aievec-to-llvm"; }
  StringRef getDescription() const override {
    return "This pass converts AIEVec dialect ops to LLVM dialect calls to "
           "builtins.";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<LLVM::LLVMDialect, mlir::arith::ArithDialect,
                    mlir::vector::VectorDialect, xllvm::XLLVMDialect>();
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    LLVMTypeConverter converter(&getContext());

    Operation *op = getOperation();
    std::optional<AMDAIE::AMDAIEDevice> maybeDevice =
        AMDAIE::getConfigAMDAIEDeviceFromAncestor(op);
    if (!maybeDevice.has_value()) {
      op->emitOpError(
          "doesn't have target_device specified in a parent module.");
      return signalPassFailure();
    }

    // Don't convert vector types, we want to handle multi-dimensional
    // vector on our own.
    converter.addConversion(
        [&](VectorType type) -> std::optional<Type> { return type; });

    patterns.add<UPSOpConversion, SRSOpConversion, FoldAIECastOps,
                 ShuffleOpConversion, ExtOpConversion, ShiftOpConversion,
                 MatMulOpConversion, MulElemOpConversion, AddElemOpConversion,
                 SubElemOpConversion, MaxElemOpConversion>(
        converter, maybeDevice.value());

    LLVMConversionTarget target(getContext());

    target.addIllegalDialect<AIEVecDialect>();
    target.addLegalDialect<arith::ArithDialect, vector::VectorDialect,
                           xllvm::XLLVMDialect>();
    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns)))) {
      signalPassFailure();
    }
  }

  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertAIEVecToLLVMPass)
};

std::unique_ptr<mlir::Pass> createConvertAIEVecToLLVMPass() {
  return std::make_unique<ConvertAIEVecToLLVMPass>();
}

void registerConvertAIEVecToLLVMPass() {
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return createConvertAIEVecToLLVMPass();
  });
}

}  // namespace mlir::iree_compiler::aievec
