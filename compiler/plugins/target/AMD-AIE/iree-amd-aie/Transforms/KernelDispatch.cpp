// Copyright 2024 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree-amd-aie/Transforms/KernelDispatch.h"

#include "iree-amd-aie/IR/AMDAIEAttrs.h"
#include "iree-amd-aie/Transforms/Utils/AMDAIETileSizeSelectionUtils.h"
#include "iree-amd-aie/Transforms/Utils/AMDAIEUtils.h"
#include "iree-amd-aie/aie_runtime/iree_aie_runtime.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenAttrs.h"
#include "iree/compiler/Codegen/Utils/CPUUtils.h"
#include "iree/compiler/Codegen/Utils/Utils.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include <functional>
#include <numeric>

#define DEBUG_TYPE "kernel-dispatch"

namespace mlir::iree_compiler::AMDAIE {

using detail::findLargestFactor;

//===----------------------------------------------------------------------===//
// Config Setting Helpers
//===----------------------------------------------------------------------===//

namespace {

FailureOr<std::array<uint32_t, 3>> getMatmulInstructionSize(
    linalg::LinalgOp op, AMDAIEDeviceModel deviceModel) {
  auto getElementType = [](Value v) {
    return cast<ShapedType>(v.getType()).getElementType();
  };

  assert(op->getNumResults() > 0 && op->getNumOperands() > 1 &&
         "expected op to have 2+ operands and 1+ results");

  auto elTypeLhs = getElementType(op->getOperand(0));
  auto elTypeRhs = getElementType(op->getOperand(1));
  auto elTypeAcc = getElementType(op->getResult(0));

  return deviceModel.getAIEMatmulInstructionSize(elTypeLhs, elTypeRhs,
                                                 elTypeAcc);
}

FailureOr<std::array<uint32_t, 3>> getPackedSize(
    linalg::LinalgOp linalgOp, uint64_t M, uint64_t N, uint64_t K,
    AMDAIEDeviceModel deviceModel) {
  // Depending on the operand/result element types, there might be a specific
  // vector instruction size that must be used on AIE. Some types do not have
  // vector instructions, for example if operands are 32-bit types.
  FailureOr<std::array<uint32_t, 3>> maybeInstructionSize =
      getMatmulInstructionSize(linalgOp, deviceModel);

  // Operand/result element types do not have vector instructions. In this case,
  // try for a packing of 4x4x8, but if the tensor dimensions M, N, and K are
  // not divisible by the instruction size, then use the largest factor of M, N,
  // K that is divisible. Any packing is valid when there is not vectorization.
  if (failed(maybeInstructionSize)) {
    std::array<uint32_t, 3> scalarSize = getScalarMatmulPackSize();
    std::array<uint32_t, 3> packedSize;
    packedSize[0] = findLargestFactor(M, scalarSize[0]);
    packedSize[1] = findLargestFactor(N, scalarSize[1]);
    packedSize[2] = findLargestFactor(K, scalarSize[2]);
    return packedSize;
  }

  // Operand/result element types have vector instructions, and a specific
  // vector size which must be used. If the tensor dimensions M, N, K are not
  // divisible by the instruction size, then fail.
  auto instructionSize = maybeInstructionSize.value();
  if (M % instructionSize[0] != 0 || N % instructionSize[1] != 0 ||
      K % instructionSize[2] != 0) {
    return linalgOp.emitOpError(
               "has element types which must target an AIE instruction size "
               "that does not divide M (")
           << M << "), N (" << N << "), or K (" << K
           << "). The instruction size is m = " << instructionSize[0]
           << ", n = " << instructionSize[1] << ", k = " << instructionSize[2]
           << ".";
  }
  return instructionSize;
}

struct InputDimsAndSizes {
  SmallVector<unsigned, 2> batchDims;
  SmallVector<unsigned, 2> mDims;
  SmallVector<unsigned, 2> nDims;
  SmallVector<unsigned, 2> kDims;
  SmallVector<int64_t, 2> batchSizes;
  SmallVector<int64_t, 2> mSizes;
  SmallVector<int64_t, 2> nSizes;
  SmallVector<int64_t, 2> kSizes;
};

FailureOr<InputDimsAndSizes> getInputDimsAndSizes(linalg::LinalgOp linalgOp) {
  FailureOr<linalg::ContractionDimensions> maybeContractionDims =
      linalg::inferContractionDims(linalgOp);
  if (failed(maybeContractionDims)) {
    return linalgOp.emitOpError("failed to infer the contraction dimensions.");
  }

  linalg::ContractionDimensions contractionDims = *maybeContractionDims;
  SmallVector<unsigned, 2> batchDims = contractionDims.batch;
  SmallVector<unsigned, 2> mDims = contractionDims.m;
  SmallVector<unsigned, 2> nDims = contractionDims.n;
  SmallVector<unsigned, 2> kDims = contractionDims.k;

  SmallVector<int64_t> shapes = linalgOp.getStaticLoopRanges();
  [[maybe_unused]] size_t totalNumDims =
      batchDims.size() + mDims.size() + nDims.size() + kDims.size();
  assert(totalNumDims == shapes.size() &&
         ("the total number of dims " + std::to_string(totalNumDims) +
          " is not the same as the number of loops " +
          std::to_string(shapes.size()) + ".")
             .c_str());

  auto getSizesAt = [&shapes](ArrayRef<unsigned> idx) {
    SmallVector<int64_t, 2> sizes;
    for (unsigned i : idx) sizes.push_back(shapes[i]);
    return sizes;
  };

  InputDimsAndSizes inputDimsAndSizes;
  inputDimsAndSizes.batchDims = batchDims;
  inputDimsAndSizes.mDims = mDims;
  inputDimsAndSizes.nDims = nDims;
  inputDimsAndSizes.kDims = kDims;
  inputDimsAndSizes.batchSizes = getSizesAt(batchDims);
  inputDimsAndSizes.mSizes = getSizesAt(mDims);
  inputDimsAndSizes.nSizes = getSizesAt(nDims);
  inputDimsAndSizes.kSizes = getSizesAt(kDims);
  return inputDimsAndSizes;
}

// Container class for the tiling at level 0 (the AIE shared memory) and level 1
// (the AIE core) in the M-, N-, and K-dimensions of a matmul operation. Also
// contains the packing sizes for the M, N, and K dimensions. The packing sizes
// correspond to matmul vector-instruction sizes for vectorizable types.
class ParameterSetting {
 public:
  uint32_t M0;
  uint32_t N0;
  uint32_t K0;
  uint32_t M1;
  uint32_t N1;
  uint32_t K1;
  uint32_t m0Pack;
  uint32_t n0Pack;
  uint32_t k0Pack;
  uint32_t m1Pack;
  uint32_t n1Pack;
  uint32_t k1Pack;
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t nBytesLhs;
  uint32_t nBytesRhs;
  uint32_t nBytesInit;
  uint32_t nBytesOut;

  SmallVector<int64_t> getPackSizeL0() const {
    return {m0Pack, n0Pack, k0Pack};
  }
  SmallVector<int64_t> getPackSizeL1() const {
    return {m1Pack, n1Pack, k1Pack};
  }

  static FailureOr<ParameterSetting> create(linalg::LinalgOp linalgOp,
                                            bool isObjectFifo,
                                            AMDAIEDeviceModel deviceModel,
                                            uint32_t numRows, uint32_t numCols,
                                            uint32_t stackSize,
                                            std::string enableAMDAIEUkernels,
                                            uint32_t kPackScaleL1 = 1);

 private:
  ParameterSetting(uint32_t M0, uint32_t N0, uint32_t K0, uint32_t m0Pack,
                   uint32_t n0Pack, uint32_t k0Pack, uint32_t m1Pack,
                   uint32_t n1Pack, uint32_t k1Pack, uint32_t M, uint32_t N,
                   uint32_t K)
      : M0(M0),
        N0(N0),
        K0(K0),
        m0Pack(m0Pack),
        n0Pack(n0Pack),
        k0Pack(k0Pack),
        m1Pack(m1Pack),
        n1Pack(n1Pack),
        k1Pack(k1Pack),
        M(M),
        N(N),
        K(K) {}
};

FailureOr<ParameterSetting> ParameterSetting::create(
    linalg::LinalgOp linalgOp, bool isObjectFifo, AMDAIEDeviceModel deviceModel,
    uint32_t numRows, uint32_t numCols, uint32_t stackSize,
    std::string enableAMDAIEUkernels, uint32_t kPackScaleL1) {
  auto initType =
      llvm::cast<ShapedType>(linalgOp.getDpsInitOperand(0)->get().getType());
  uint32_t nBytesInit = initType.getElementTypeBitWidth() / 8;
  // In case of an elementwise consumer, the output will become different from
  // init and the value of `nBytesOut` will be updated.
  uint32_t nBytesOut = nBytesInit;
  auto lhsType =
      llvm::cast<ShapedType>(linalgOp.getDpsInputOperand(0)->get().getType());
  uint32_t nBytesLhs = lhsType.getElementTypeBitWidth() / 8;
  auto rhsType =
      llvm::cast<ShapedType>(linalgOp.getDpsInputOperand(1)->get().getType());
  uint32_t nBytesRhs = rhsType.getElementTypeBitWidth() / 8;

  auto getTotalSize = [](ArrayRef<int64_t> sizes) {
    return std::accumulate(sizes.begin(), sizes.end(), 1,
                           std::multiplies<int64_t>());
  };

  // Get the shape (M, N, K) of the full Matmul operation.
  auto maybeInputDimsAndSizes = getInputDimsAndSizes(linalgOp);
  if (failed(maybeInputDimsAndSizes)) return failure();
  int64_t M = getTotalSize(maybeInputDimsAndSizes.value().mSizes);
  int64_t N = getTotalSize(maybeInputDimsAndSizes.value().nSizes);
  int64_t K = getTotalSize(maybeInputDimsAndSizes.value().kSizes);

  // The current ad-hoc algorithm for determining the tiling at level 0 and
  // level 1 is as follows:
  //
  // Step 1: Find the largest tiling for M and N on the AIE core, subject to
  // constraints.
  //
  // Step 2: Find the largest tiling for M and N in AIE shared memory,
  // subject to constraints.
  //
  // Assume working on a (numRows, numCols) AIE array, then the data layout in
  // L2 is as (numRows, numCols, M0/numRows, N0/numCols), where M0 and N0 are
  // the first level tile sizes. We choose the second level tile sizes the same
  // as the first level pack size, i.e.,
  // M1 = M0Pack = M0 / numRows and N1 = N0Pack = N0 / numCols.
  // Also we should make sure the first level inner pack size is divisible by
  // the second level of inner pack size (vector instruction size).

  // The ukernel tiling below only applies if this matmul is lowered to a
  // ukernel: the matmul ukernel is enabled and has a template for its element
  // types.
  MLIRContext *context = linalgOp.getContext();
  DictionaryAttr ukernelConfig = DictionaryAttr::get(
      context,
      {NamedAttribute(StringAttr::get(context, "ukernels"),
                      StringAttr::get(context, enableAMDAIEUkernels))});
  bool useUKernel =
      hasUkernel(ukernelConfig, "matmul") &&
      hasUKernelTemplate(deviceModel.device, "matmul",
                         {lhsType.getElementType(), rhsType.getElementType(),
                          initType.getElementType()},
                         isMatmulTransposeB(linalgOp));

  // Get the level 1 pack size, i.e., vector instruction size.
  auto maybePackedSize = getPackedSize(linalgOp, M, N, K, deviceModel);
  if (failed(maybePackedSize)) return failure();
  auto [m1Pack, n1Pack, k1Pack] = maybePackedSize.value();

  // MLIR-AIR disable double buffering in L1 memory.
  unsigned bufferDepthA = isObjectFifo ? 2 : 1;
  unsigned bufferDepthB = isObjectFifo ? 2 : 1;
  unsigned bufferDepthAcc = isObjectFifo ? 2 : 1;
  unsigned bufferDepthC = isObjectFifo ? 2 : 1;

  // Consider fusion with elementwise op, then there is only one buffer for
  // matmul output (accumulation), i.e., bufferDepthAcc = 1.
  if (isMatmulWithElementwiseConsumer(linalgOp)) {
    for (Operation *userOp : linalgOp->getUsers()) {
      if (auto linalgUser = dyn_cast<linalg::LinalgOp>(userOp)) {
        auto outputType = llvm::cast<ShapedType>(
            linalgUser.getDpsInitOperand(0)->get().getType());
        nBytesOut = outputType.getElementTypeBitWidth() / 8;
        // For elementwise op like bias, we need to count the second input from
        // elementwise op, so reserve another buffer for that.
        bufferDepthAcc = linalgUser.getNumDpsInputs() == 1 ? 1 : 2;
      }
    }
  } else {
    // For pure matmul, set the buffer depth as 0 for accumulation.
    bufferDepthAcc = 0;
  }

  // Get the largest tile sizes that can fit in L1 memory, which the core's
  // stack shares with them.
  TileParams tileParams{
      /*memoryLimit=*/deviceModel.getCoreTileLocalMemorySize() - stackSize,
      /*numBytesA=*/nBytesLhs,
      /*numBytesB=*/nBytesRhs,
      /*numBytesC=*/nBytesOut,
      /*numBytesAcc=*/nBytesInit,
      /*bufferDepthA=*/bufferDepthA,
      /*bufferDepthB=*/bufferDepthB,
      /*bufferDepthC=*/bufferDepthC,
      /*bufferDepthAcc=*/bufferDepthAcc,
      /*inputM=*/static_cast<uint32_t>(M),
      /*inputN=*/static_cast<uint32_t>(N),
      /*inputK=*/static_cast<uint32_t>(K),
      /*vectorM=*/m1Pack,
      /*vectorN=*/n1Pack,
      /*vectorK=*/k1Pack};
  TileSize maxL1Size = selectL1TileSizes(tileParams);

  // For pack-peel pipeline, the first level tile size has to be numRows/numCols
  // times of the L1 tile size.
  uint32_t maxL0SizeM = numRows * maxL1Size.M;
  uint32_t maxL0SizeN = numCols * maxL1Size.N;
  uint32_t M0 = findLargestFactor(M, maxL0SizeM, maxL1Size.M);
  uint32_t N0 = findLargestFactor(N, maxL0SizeN, maxL1Size.N);
  // The matmul ukernels process 2x2 vector instructions per step, so with
  // ukernels the per-core tile (M0 / numRows, N0 / numCols) must hold an even
  // number of instructions in M and N. When M/N allow it, pick M0/N0 as
  // multiples of that instead of the L1 size; this stays within the L1 bound
  // because the L1 size is at least 16. Otherwise the ukernel is not used for
  // the resulting odd tile (see AMDAIELowerToUKernels).
  if (useUKernel) {
    uint32_t mMultiple = numRows * 2 * m1Pack;
    uint32_t nMultiple = numCols * 2 * n1Pack;
    if (M % mMultiple == 0) M0 = findLargestFactor(M, maxL0SizeM, mMultiple);
    if (N % nMultiple == 0) N0 = findLargestFactor(N, maxL0SizeN, nMultiple);
  }
  uint32_t m0Pack = (M0 / numRows) % m1Pack == 0 ? (M0 / numRows) : M0;
  uint32_t n0Pack = (N0 / numCols) % n1Pack == 0 ? (N0 / numCols) : N0;

  // For pack-peel-4-level-tiling pipeline, we use the largest tile sizes that
  // can fit in the MemTile memory.
  if (kPackScaleL1 == 2 && isObjectFifo) {
    tileParams.memoryLimit = deviceModel.getMemTileSizeInBytes() * numCols;
    TileSize maxL0Size = selectL2TileSizes(tileParams, m0Pack, n0Pack);
    M0 = maxL0Size.M;
    N0 = maxL0Size.N;
  }

  // Currently there is only one level of tiling for K dimension, and the packed
  // outer K dimension needs to be 1, so set K0 = 1.
  uint32_t K0 = 1;
  uint32_t maxL0SizeK = findLargestFactor(K, maxL1Size.K);
  // For some reason, matmul(bf16, bf16, f32) get best performance when k = 32
  // on phoenix with peano for pack-peel pipeline. So for now using max k tile
  // size with ukernel path, while keeping smaller size for vectorization path.
  // TODO: fix vectorization path to use larger k tile size.
  uint32_t k0Pack =
      !useUKernel
          ? std::min(static_cast<int>(getPackPeelReductionTile(kPackScaleL1)),
                     static_cast<int>(K))
          : maxL0SizeK;

  return ParameterSetting(M0, N0, K0, m0Pack, n0Pack, k0Pack, m1Pack, n1Pack,
                          k1Pack, M, N, K);
}
}  // namespace

/// Utility to set the packing inner permutation for A/LHS so that is packed as
/// [? ? m k] in case of matmul and [? ? ? m k] in case of batch_matmul.
static SmallVector<int64_t> setInnerPermA(bool isMatmulTransposeA) {
  SmallVector<int64_t> innerPerm;
  if (isMatmulTransposeA) {
    innerPerm = {1, 0};
  } else {
    innerPerm = {0, 1};
  }
  return innerPerm;
}

/// Utility to set the packing inner permutation for B/RHS so that is packed as
/// - [? ? k n] in case of matmul
/// - [? ? ? k n] in case of batch_matmul
/// - [? ? n k] in case of matmul_transpose_b
/// - [? ? ? n k] in case of batch_matmul_transpose_b.
static SmallVector<int64_t> setInnerPermB(bool isMatmulTransposeB) {
  SmallVector<int64_t> innerPerm;
  if (isMatmulTransposeB) {
    innerPerm = {0, 1};
  } else {
    innerPerm = {1, 0};
  }
  return innerPerm;
}

/// Utility to set the packing outer permutation for A/LHS so that is packed as
/// [M K ? ?] in case of matmul and [Batch M K ? ?] in case of batch_matmul.
static SmallVector<int64_t> setOuterPermA(bool isMatmulTransposeA,
                                          bool isBatchMatmul) {
  SmallVector<int64_t> outerPerm;
  if (isMatmulTransposeA) {
    outerPerm = isBatchMatmul ? SmallVector<int64_t>{0, 2, 1}
                              : SmallVector<int64_t>{1, 0};
  } else {
    outerPerm = isBatchMatmul ? SmallVector<int64_t>{0, 1, 2}
                              : SmallVector<int64_t>{0, 1};
  }
  return outerPerm;
}

/// Utility to set the packing outer permutation for B/RHS so that is packed as
/// [N K ? ?] in case of matmul and [Batch N K ? ?] in case of batch_matmul.
static SmallVector<int64_t> setOuterPermB(bool isMatmulTransposeB,
                                          bool isBatchMatmul) {
  SmallVector<int64_t> outerPerm;
  if (isMatmulTransposeB) {
    outerPerm = isBatchMatmul ? SmallVector<int64_t>{0, 1, 2}
                              : SmallVector<int64_t>{0, 1};
  } else {
    outerPerm = isBatchMatmul ? SmallVector<int64_t>{0, 2, 1}
                              : SmallVector<int64_t>{1, 0};
  }
  return outerPerm;
}

//===----------------------------------------------------------------------===//
// Configuration for Matmul Pipelines
//===----------------------------------------------------------------------===//

static LogicalResult setRootConfigForPackPeel4LevelTilingPipeline(
    mlir::FunctionOpInterface entryPointFn, linalg::LinalgOp linalgOp,
    LowerToAIEPassPipeline useLowerToAIEPipeline, AMDAIEDevice targetDevice,
    uint32_t numRows, uint32_t numCols, uint32_t stackSize,
    std::string enableAMDAIEUkernels) {
  // Scale the L1 K with a factor of 2 compared with the outer dimensions M and
  // N to increase the L1 memory usage.
  AMDAIEDeviceModel deviceModel = getDeviceModel(targetDevice);
  bool isObjectFifo =
      useLowerToAIEPipeline == LowerToAIEPassPipeline::ObjectFifo;
  auto maybePackPeelTiling = ParameterSetting::create(
      linalgOp, isObjectFifo, deviceModel, numRows, numCols, stackSize,
      enableAMDAIEUkernels, /*kPackScaleL1=*/2);
  if (failed(maybePackPeelTiling)) return failure();
  auto packPeelTiling = maybePackPeelTiling.value();

  // Get M, N, K dimension indices from the input indexing map.
  FailureOr<InputDimsAndSizes> maybeInputDimsAndSizes =
      getInputDimsAndSizes(linalgOp);
  if (failed(maybeInputDimsAndSizes)) return failure();
  SmallVector<unsigned, 2> batchDims = maybeInputDimsAndSizes.value().batchDims;
  SmallVector<unsigned, 2> mDims = maybeInputDimsAndSizes.value().mDims;
  SmallVector<unsigned, 2> nDims = maybeInputDimsAndSizes.value().nDims;
  SmallVector<unsigned, 2> kDims = maybeInputDimsAndSizes.value().kDims;
  if (mDims.empty() || nDims.empty() || kDims.empty()) {
    return linalgOp.emitOpError("failed to fetch m/n/k dims.");
  }

  // ------------------------------------------------------
  // --------------- Set packing config -------------------
  // ------------------------------------------------------
  MLIRContext *context = entryPointFn.getContext();
  unsigned numLoops = linalgOp.getNumLoops();

  bool isBatchMatmul = isa<linalg::BatchMatmulOp>(linalgOp);
  SmallVector<int64_t> innerPermA = setInnerPermA(isMatmulTransposeA(linalgOp));
  SmallVector<int64_t> innerPermB = setInnerPermB(isMatmulTransposeB(linalgOp));
  SmallVector<int64_t> outerPermA =
      setOuterPermA(isMatmulTransposeA(linalgOp), isBatchMatmul);
  SmallVector<int64_t> outerPermB =
      setOuterPermB(isMatmulTransposeB(linalgOp), isBatchMatmul);

  SmallVector<int64_t> transposePackIndices;
  SmallVector<bool> unpackEmpty;
  SmallVector<SmallVector<int64_t>> innerPerm;
  SmallVector<SmallVector<int64_t>> outerPerm;
  SmallVector<PackingConfigPackingLevelAttr> packingConfigLevelsVal;

  // Pack level => 1.
  // For 2D matmul-like ops, the first level is to pack operands from 2D to 4D.
  // If the input is a 4D matmul-like op, this level of packing is not needed.
  bool is2DMatmulLike = is2DMatmulLikeOp(linalgOp) || isBatchMatmul;
  if (is2DMatmulLike) {
    SmallVector<int64_t> packedSizesL0(numLoops, 0);
    packedSizesL0[mDims.back()] = packPeelTiling.m0Pack;
    packedSizesL0[nDims.back()] = packPeelTiling.n0Pack;
    packedSizesL0[kDims.back()] = packPeelTiling.k0Pack;

    transposePackIndices = {0, 1, 2};
    // There is no corresponding unpack for the specified pack operation
    // 0 is used when unpack is empty
    unpackEmpty = {false, false, true};
    innerPerm = {innerPermA, innerPermB, {0, 1}};
    outerPerm = {outerPermA, outerPermB};
    // Add outer permutation for unpack. NOTE: This currently fails for some
    // tests in the AIR pipeline.
    if (isBatchMatmul) {
      outerPerm.push_back({0, 2, 1});
    } else {
      outerPerm.push_back({1, 0});
    }

    auto packingConfigLevel0Attr = getPackingConfigPackingLevelAttr(
        context, packedSizesL0, transposePackIndices, unpackEmpty, innerPerm,
        outerPerm);
    packingConfigLevelsVal.push_back(packingConfigLevel0Attr);
  }

  // Pack level => 2.
  // If the first level pack exists (for 2D matmul-like ops), the number of
  // packed dimensions should increase by 3, otherwise keep the original
  // number of loops.
  unsigned numPackedDims = is2DMatmulLike ? numLoops + 3 : numLoops;
  unsigned mIdx = is2DMatmulLike ? mDims.back() + 3 : mDims.back();
  unsigned nIdx = is2DMatmulLike ? nDims.back() + 3 : nDims.back();
  unsigned kIdx = is2DMatmulLike ? kDims.back() + 3 : kDims.back();
  SmallVector<int64_t> packedSizesL1(numPackedDims, 0);
  packedSizesL1[mIdx] = packPeelTiling.m1Pack;
  packedSizesL1[nIdx] = packPeelTiling.n1Pack;
  packedSizesL1[kIdx] = packPeelTiling.k1Pack;

  // Transpose A matrix from [M K m k m0 k0] to [M K k m m0 k0]
  // Transpose C matrix from [M N m n m0 n0] to [M N n m m0 n0]
  // For matmul, transpose B matrix from [K N k n n0 k0] to [K N n k k0 n0]
  // For matmul_transpose_b, transpose B matrix from [N K n k n0 k0] to
  // [N K k n n0 k0]
  transposePackIndices = {0, 1, 2};
  // Only the third pack operation has a corresponding unpack operation
  unpackEmpty = {false, false, true};
  innerPerm = {innerPermA, innerPermB, {0, 1}};
  if (isBatchMatmul) {
    outerPerm = {{0, 1, 2, 4, 3}, {0, 1, 2, 4, 3}, {0, 1, 2, 4, 3}};
  } else {
    outerPerm = {{0, 1, 3, 2}, {0, 1, 3, 2}, {0, 1, 3, 2}};
  }
  auto packingConfigLevel1Attr = getPackingConfigPackingLevelAttr(
      context, packedSizesL1, transposePackIndices, unpackEmpty, innerPerm,
      outerPerm);
  packingConfigLevelsVal.push_back(packingConfigLevel1Attr);

  auto packingConfigLevels =
      PackingConfigPackingLevelsAttr::get(context, packingConfigLevelsVal);
  auto config = PackingConfigAttr::get(context, packingConfigLevels);
  setPackingConfig(linalgOp, config);

  // ------------------------------------------------------
  // -------------- Set lowering config -------------------
  // ------------------------------------------------------
  // TODO(jornt): Make batch matmul work with pack-peel-4-level-tiling.
  SmallVector<int64_t> tileSizeLevel0(numLoops, 0);
  if (isBatchMatmul) {
    assert(!batchDims.empty() && "expected batch dims not empty");
    tileSizeLevel0[batchDims[0]] = 1;
  }
  int64_t m0Tile = packPeelTiling.M0;
  int64_t n0Tile = packPeelTiling.N0;
  // For 4D matmul-like ops, only tile the outer dims.
  // outer_tile_size = total_tile_size / inner_dim_size
  if (is4DMatmulLikeOp(linalgOp)) {
    m0Tile /= maybeInputDimsAndSizes.value().mSizes.back();
    n0Tile /= maybeInputDimsAndSizes.value().nSizes.back();
  }
  tileSizeLevel0[mDims[0]] = m0Tile;
  tileSizeLevel0[nDims[0]] = n0Tile;

  SmallVector<int64_t> tileSizeLevel1(numLoops, 0);
  tileSizeLevel1[mDims[0]] = numRows;
  tileSizeLevel1[nDims[0]] = numCols;

  SmallVector<int64_t> tileSizeLevel2(numLoops, 0);
  tileSizeLevel2[kDims[0]] = 1;

  SmallVector<int64_t> tileSizeLevel3(numLoops, 0);
  tileSizeLevel3[mDims[0]] = 1;
  tileSizeLevel3[nDims[0]] = 1;

  TileSizesListType tileSizes = {tileSizeLevel0, tileSizeLevel1, tileSizeLevel2,
                                 tileSizeLevel3};
  if (failed(setOpConfigAndEntryPointFnTranslation(
          entryPointFn, linalgOp, tileSizes,
          IREE::Codegen::DispatchLoweringPassPipeline::Custom))) {
    return failure();
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Configuration for the GEMV Pipeline
//===----------------------------------------------------------------------===//

// `kGemvKTile` (KernelDispatch.h): K elements streamed through L1 per step.
// 8x pack-peel's 32: 1/8 the DMA programmings and, for bf16, 512 B contiguous
// DRAM runs instead of 64 B.

bool hasGemvMatvecUKernel(AMDAIEDevice device, DictionaryAttr config,
                          Type lhsElemType, Type rhsElemType,
                          Type outElemType) {
  return isAie2P(device) && hasUkernel(config, "matvec") &&
         hasUKernelTemplate(device, "matvec",
                            {lhsElemType, rhsElemType, outElemType},
                            /*transposeB=*/true);
}

int64_t getGemvMatvecKTile(int64_t k) {
  return k % kGemvKTile == 0 ? kGemvKTile : kMatvecUKernelK;
}

bool hasConvUKernel(AMDAIEDevice device, DictionaryAttr config, Type inElemType,
                    Type filterElemType, Type outElemType) {
  return isAie2P(device) && hasUkernel(config, "conv") &&
         hasUKernelTemplate(device, "conv",
                            {inElemType, filterElemType, outElemType});
}

int64_t getGemvMatvecKPadMultiple(int64_t k) {
  return k >= kGemvKTile ? kGemvKTile : kMatvecUKernelK;
}

/// Returns true if `linalgOp` is a shape the GEMV pipeline takes instead of
/// pack-peel: a static, plain 2-D matmul (optionally transposed, no batch dim)
/// with M == 1 and an [N, K] weight (see `isGemvShape`), with at most a fused
/// unary elementwise consumer (ReLU, truncf) as its epilogue (see
/// `isUnaryElementwiseEpilogue`).
static bool isGemvLike(linalg::LinalgOp linalgOp) {
  if (!is2DMatmulLikeOp(linalgOp) || isa<linalg::BatchMatmulOp>(linalgOp))
    return false;
  // Any other elementwise consumer, such as one with a second operand (a bias
  // add), is rejected: the GEMV L1 budget and copy staging have no place for
  // it; a constant bias is to be folded into K in Flow instead.
  for (Operation *userOp : linalgOp->getUsers()) {
    if (auto linalgUser = dyn_cast<linalg::LinalgOp>(userOp)) {
      if (isElementwise(linalgUser) &&
          !isa<linalg::FillOp, linalg::CopyOp>(linalgUser) &&
          !isUnaryElementwiseEpilogue(linalgUser, linalgOp->getResult(0)))
        return false;
    }
  }
  FailureOr<InputDimsAndSizes> maybeDims = getInputDimsAndSizes(linalgOp);
  if (failed(maybeDims) || maybeDims->mSizes.size() != 1 ||
      maybeDims->nSizes.size() != 1 || maybeDims->kSizes.size() != 1)
    return false;
  int64_t M = maybeDims->mSizes[0];
  if (ShapedType::isDynamic(M) || ShapedType::isDynamic(maybeDims->nSizes[0]) ||
      ShapedType::isDynamic(maybeDims->kSizes[0]))
    return false;
  AffineMap rhsMap = linalgOp.getIndexingMapsArray()[1];
  std::optional<unsigned> nPos = rhsMap.getResultPosition(
      getAffineDimExpr(maybeDims->nDims[0], linalgOp.getContext()));
  std::optional<unsigned> kPos = rhsMap.getResultPosition(
      getAffineDimExpr(maybeDims->kDims[0], linalgOp.getContext()));
  if (!nPos || !kPos) return false;
  return isGemvShape(M, /*transposeB=*/*nPos < *kPos);
}

/// GEMV pipeline root config. M is left untiled (below one row-group of vector
/// instruction rows, tiling it over `numRows` would only distribute zero
/// padding), N is spread over up to `numRows * numCols` cores by one 1-D forall
/// with `n1Tile` outputs per core, and K is streamed through L1 in `kTile`
/// steps. There is no packing_config: data moves as plain copies. The core code
/// (the matvec ukernel or scalar code) reads the tiles row-major, so it gains
/// nothing from a packed layout, and keeping the weight in its
/// DRAM layout makes each L3->L2 transfer a single 2-D DMA whose contiguous run
/// is `kTile` elements.
static LogicalResult setRootConfigForGemvPipeline(
    mlir::FunctionOpInterface entryPointFn, linalg::LinalgOp linalgOp,
    AMDAIEDeviceModel deviceModel, uint32_t numRows, uint32_t numCols,
    uint32_t stackSize, std::string enableAMDAIEUkernels) {
  FailureOr<InputDimsAndSizes> maybeDims = getInputDimsAndSizes(linalgOp);
  if (failed(maybeDims)) return failure();
  unsigned nDim = maybeDims->nDims[0];
  unsigned kDim = maybeDims->kDims[0];
  int64_t M = maybeDims->mSizes[0];
  int64_t N = maybeDims->nSizes[0];
  int64_t K = maybeDims->kSizes[0];

  auto bytesOf = [](Value v) {
    return cast<ShapedType>(v.getType()).getElementTypeBitWidth() / 8;
  };
  int64_t nBytesLhs = bytesOf(linalgOp.getDpsInputOperand(0)->get());
  int64_t nBytesRhs = bytesOf(linalgOp.getDpsInputOperand(1)->get());
  int64_t nBytesOut = bytesOf(linalgOp.getDpsInitOperand(0)->get());
  // A fused epilogue writes its own L1 tile next to C (see
  // `AMDAIEInsertCopyOps`), so its output counts towards the C term.
  for (Operation *userOp : linalgOp->getUsers()) {
    auto linalgUser = dyn_cast<linalg::LinalgOp>(userOp);
    if (linalgUser && isElementwise(linalgUser) &&
        !isa<linalg::FillOp, linalg::CopyOp>(linalgUser))
      nBytesOut += bytesOf(linalgUser.getDpsInitOperand(0)->get());
  }

  // K tile, whole matvec ukernel vectors when the tile is lowered to it (it
  // is enabled and has a template for the element types).
  MLIRContext *context = entryPointFn.getContext();
  DictionaryAttr ukernelConfig = DictionaryAttr::get(
      context,
      {NamedAttribute(StringAttr::get(context, "ukernels"),
                      StringAttr::get(context, enableAMDAIEUkernels))});
  Type lhsElemType = getElementTypeOrSelf(linalgOp.getDpsInputOperand(0)->get());
  Type rhsElemType = getElementTypeOrSelf(linalgOp.getDpsInputOperand(1)->get());
  Type outElemType = getElementTypeOrSelf(linalgOp.getDpsInitOperand(0)->get());
  bool useMatvec =
      K % kMatvecUKernelK == 0 &&
      hasGemvMatvecUKernel(deviceModel.device, ukernelConfig, lhsElemType,
                           rhsElemType, outElemType);
  // Without the matvec ukernel the tile keeps the per-core A/B slices' byte
  // length a multiple of 4 (`aie.dma_bd`'s transfer-length constraint): a
  // bf16 K = 8032 = 2^5 * 251 would pick the odd factor 251.
  auto alignElems = [](int64_t nBytes) {
    return 4 / std::gcd<int64_t>(nBytes, 4);
  };
  int64_t kAlign =
      std::lcm<int64_t>(alignElems(nBytesLhs), alignElems(nBytesRhs));
  int64_t kTile =
      useMatvec ? getGemvMatvecKTile(K)
                : findLargestFactor(K, kGemvKTile, kAlign);
  // Per-core N tile and L0 N block from `chooseGemvNTiling`. The core memory
  // budget leaves the core's stack out, which the buffer allocation adds back
  // (K=4000 bf16 once picked n1 = 64 at 65512 B and failed at 66536 > 65536).
  // N=4096: 32 x 32 cores. N=1000 (fc3): no divisor reaches 32 or 24 cores,
  // so 50 x 20 cores in one block unless the pad pass has grown N to 1024.
  int64_t l1Limit = deviceModel.getCoreTileLocalMemorySize() - stackSize;
  int64_t n1Max =
      getConfigGemvN1(IREE::HAL::ExecutableTargetAttr::lookup(entryPointFn));
  FailureOr<GemvNTiling> tiling =
      chooseGemvNTiling(M, N, kTile, nBytesLhs, nBytesRhs, nBytesOut, numRows,
                        numCols, l1Limit, n1Max);
  if (failed(tiling)) {
    return linalgOp.emitOpError("no GEMV tiling of N=")
           << N << " with a per-core N tile of at least 2 that divides N and "
           << "fits in core memory (M=" << M << ", k=" << kTile << ", "
           << l1Limit << " bytes).";
  }
  int64_t n1Tile = tiling->n1;
  int64_t n0Tile = tiling->cores * n1Tile;

  unsigned numLoops = linalgOp.getNumLoops();
  SmallVector<int64_t> tileSizeLevel0(numLoops, 0);
  tileSizeLevel0[nDim] = n0Tile;
  SmallVector<int64_t> tileSizeLevel1(numLoops, 0);
  tileSizeLevel1[kDim] = kTile;
  SmallVector<int64_t> tileSizeLevel2(numLoops, 0);
  tileSizeLevel2[nDim] = n1Tile;

  auto pipelineConfig = DictionaryAttr::get(
      context, {NamedAttribute(StringAttr::get(context, kTilePipelineOverrideName),
                               StringAttr::get(context, kGemvPipelineName))});
  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, linalgOp,
      TileSizesListType{tileSizeLevel0, tileSizeLevel1, tileSizeLevel2},
      IREE::Codegen::DispatchLoweringPassPipeline::Custom,
      /*workgroupSize=*/{}, /*subgroupSize=*/{}, pipelineConfig);
}

/// Root config of the native conv tile pipeline (the `"conv"` override, see
/// `addConvPassPipeline`): the block covers `nCores` chunks, an output tile and
/// `ocCores` output-channel tiles; the scf.for level streams the input channels
/// `icTile` at a time; each core takes one chunk (array column) and one
/// output-channel tile (array row).
static LogicalResult setRootConfigForConvPipeline(
    mlir::FunctionOpInterface entryPointFn, linalg::LinalgOp linalgOp,
    const ConvDims &dims, AMDAIEDeviceModel deviceModel, uint32_t numRows,
    uint32_t numCols, uint32_t stackSize, std::string enableAMDAIEUkernels) {
  SmallVector<int64_t> bounds = linalgOp.getStaticLoopRanges();
  if (llvm::any_of(bounds, ShapedType::isDynamic))
    return linalgOp.emitOpError("native conv needs static loop bounds");
  // The pipeline starts the accumulator from a fill and fuses at most a unary
  // elementwise epilogue (see AMDAIEInsertCopyOps). Anything else would fail
  // in a later pass with a message that does not say why.
  if (!linalgOp.getDpsInitOperand(0)->get().getDefiningOp<linalg::FillOp>()) {
    return linalgOp.emitOpError(
        "native conv pipeline: the output must start from a linalg.fill (a "
        "bias or partial sum as the init is not supported; the Flow bias "
        "fold handles a constant bias add)");
  }
  // One output path: the result is stored, or read by one epilogue whose
  // result is stored. AMDAIEInsertCopyOps copies the accumulator out only when
  // no epilogue reads it, so a second reader (another epilogue, or a store of
  // the raw result next to the epilogue) has nowhere to go. Readers are ops,
  // not uses: an in-place epilogue takes the result as input and init.
  auto readersOf = [](Value v) {
    return SmallPtrSet<Operation *, 2>(v.getUsers().begin(),
                                       v.getUsers().end());
  };
  Value convResult = linalgOp->getResult(0);
  SmallPtrSet<Operation *, 2> convReaders = readersOf(convResult);
  if (convReaders.size() != 1) {
    return linalgOp.emitOpError("native conv pipeline: its result has ")
           << convReaders.size()
           << " readers (one store or one unary elementwise epilogue is "
              "supported)";
  }
  Operation *user = *convReaders.begin();
  if (!isa<IREE::TensorExt::DispatchTensorStoreOp>(user)) {
    if (!isUnaryElementwiseEpilogue(user, convResult)) {
      return linalgOp.emitOpError(
                 "native conv pipeline: its result is read by '")
             << user->getName()
             << "', which is not a unary elementwise epilogue with identity "
                "maps (a residual or bias add, or a transposed output, is not "
                "supported)";
    }
    // The epilogue computes a core tile of its own from the accumulator and
    // goes straight to the output, so it may not read its init and its result
    // may only be stored.
    auto epilogue = cast<linalg::GenericOp>(user);
    if (epilogue.payloadUsesValueFromOperand(epilogue.getDpsInitOperand(0))) {
      return linalgOp.emitOpError(
          "native conv pipeline: its epilogue reads its own init (only an "
          "epilogue of the conv result alone is supported)");
    }
    SmallPtrSet<Operation *, 2> epilogueReaders =
        readersOf(epilogue->getResult(0));
    if (epilogueReaders.size() != 1) {
      return linalgOp.emitOpError(
                 "native conv pipeline: its epilogue's result has ")
             << epilogueReaders.size() << " readers (one store is supported)";
    }
    Operation *epilogueUser = *epilogueReaders.begin();
    if (!isa<IREE::TensorExt::DispatchTensorStoreOp>(epilogueUser)) {
      return linalgOp.emitOpError(
                 "native conv pipeline: its epilogue's result is read by '")
             << epilogueUser->getName()
             << "' (a chain of epilogues is not supported; fuse them into one "
                "linalg.generic)";
    }
  }
  auto bytesOf = [](Value v) {
    return cast<ShapedType>(v.getType()).getElementTypeBitWidth() / 8;
  };
  // A fused elementwise epilogue writes its own core tile next to the
  // accumulator (see `AMDAIEInsertCopyOps`), one tile even when it is in place.
  int64_t bytesEpilogue = 0;
  if (auto epilogue = dyn_cast<linalg::GenericOp>(user))
    bytesEpilogue = bytesOf(epilogue.getDpsInitOperand(0)->get());
  int64_t l1Limit = deviceModel.getCoreTileLocalMemorySize() - stackSize;
  // With the conv ukernel the core tile is whole ukernel micro-tiles, which
  // only an FHWC filter gives it (`AMDAIELowerToUKernels`). The Flow phase
  // padded the dispatch for it (`AMDAIEChunkConvDispatches`).
  MLIRContext *context = entryPointFn.getContext();
  DictionaryAttr ukernelConfig = DictionaryAttr::get(
      context,
      {NamedAttribute(StringAttr::get(context, "ukernels"),
                      StringAttr::get(context, enableAMDAIEUkernels))});
  Type inElemType = getElementTypeOrSelf(linalgOp.getDpsInputOperand(0)->get());
  Type filterElemType =
      getElementTypeOrSelf(linalgOp.getDpsInputOperand(1)->get());
  Type outElemType = getElementTypeOrSelf(linalgOp.getDpsInitOperand(0)->get());
  bool wantUKernel = hasConvUKernel(deviceModel.device, ukernelConfig,
                                    inElemType, filterElemType, outElemType);
  bool convUKernel = wantUKernel && dims.filterOcFirst;
  FailureOr<uint16_t> coreDmaMaxWrap = deviceModel.getDmaBdProp<uint16_t>(
      AMDAIETileType::AIETILE, 0, AMDAIEDmaBdProp::WrapMax);
  if (failed(coreDmaMaxWrap))
    return linalgOp.emitOpError("no core tile DMA wrap limit for the device");
  FailureOr<ConvTiling> tiling = chooseConvTiling(
      bounds, dims, bytesOf(linalgOp.getDpsInputOperand(0)->get()),
      bytesOf(linalgOp.getDpsInputOperand(1)->get()),
      bytesOf(linalgOp.getDpsInitOperand(0)->get()), numRows, numCols,
      l1Limit, bytesEpilogue, convUKernel, *coreDmaMaxWrap);
  if (failed(tiling)) {
    return linalgOp.emitOpError("no native conv tiling fits in ")
           << l1Limit << " bytes of core memory";
  }
  // Not silent: a conv the Flow phase could not put in the ukernel's form
  // (see AMDAIENormalizeConvDispatches, `AMDAIEChunkConvDispatches`) runs
  // scalar loops, tens of times slower.
  if (wantUKernel && !dims.filterOcFirst) {
    linalgOp.emitWarning("native conv runs without the conv ukernel: its ")
        << "filter is HWCF, the ukernel takes an FHWC filter";
  } else if (convUKernel && !isConvUKernelTile(tiling->owTile, tiling->ocTile,
                                               tiling->icTile)) {
    linalgOp.emitWarning("native conv runs without the conv ukernel: no core ")
        << "tile of whole micro-tiles (ow % " << kConvUKernelOW << ", oc % "
        << kConvUKernelOC << ", ic % " << kConvUKernelIC << ") fits; picked ow "
        << tiling->owTile << ", oc " << tiling->ocTile << ", ic "
        << tiling->icTile;
  }

  unsigned numLoops = linalgOp.getNumLoops();
  SmallVector<int64_t> blockTiles(numLoops, 0);
  SmallVector<int64_t> channelTiles(numLoops, 0);
  SmallVector<int64_t> coreTiles(numLoops, 0);
  if (dims.n) {
    blockTiles[*dims.n] = tiling->nCores;
    // With one chunk per block the chunk dim stays out of the core forall,
    // which then only spreads output channels, over rows.
    if (tiling->nCores > 1) coreTiles[*dims.n] = 1;
  }
  blockTiles[dims.oh] = tiling->ohTile;
  blockTiles[dims.ow] = tiling->owTile;
  blockTiles[dims.oc] = tiling->ocCores * tiling->ocTile;
  channelTiles[dims.ic] = tiling->icTile;
  coreTiles[dims.oc] = tiling->ocTile;

  auto pipelineConfig = DictionaryAttr::get(
      context, {NamedAttribute(StringAttr::get(context, kTilePipelineOverrideName),
                               StringAttr::get(context, kConvPipelineName))});
  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, linalgOp,
      TileSizesListType{blockTiles, channelTiles, coreTiles},
      IREE::Codegen::DispatchLoweringPassPipeline::Custom,
      /*workgroupSize=*/{}, /*subgroupSize=*/{}, pipelineConfig);
}

/// Returns the conv dims of `linalgOp` when it takes the native conv tile
/// pipeline: the target config enables it (`native_conv`) and the op is a conv
/// `getConvDims` accepts. A conv-decompose global pipeline keeps its convs.
static FailureOr<ConvDims> takesConvPipeline(mlir::FunctionOpInterface fn,
                                              linalg::LinalgOp linalgOp,
                                              TilePassPipeline passPipeline) {
  if (passPipeline == TilePassPipeline::ConvDecomposePipeline ||
      !getConfigNativeConv(IREE::HAL::ExecutableTargetAttr::lookup(fn)))
    return failure();
  return getConvDims(linalgOp);
}

/// Returns true if `linalgOp` takes the GEMV pipeline under `passPipeline`, i.e.
/// the shape qualifies (`isGemvLike`) and the global pipeline is one of the
/// pack-peel variants that pad M otherwise. Checked before the pipeline switch
/// so the per-dispatch override is emitted regardless of which pack-peel
/// variant is selected globally -- the Flow pad pass skips M padding for these
/// shapes based on the shape alone, so codegen must agree with it under every
/// global pipeline.
static bool takesGemvPipeline(linalg::LinalgOp linalgOp,
                              TilePassPipeline passPipeline) {
  // TODO(gemv): the Flow pad pass (AMDAIEPadContractionDispatches.cpp) shares
  // the shape condition (`isGemvShape`) but cannot see the global tile
  // pipeline. A new global pipeline that handles matmuls must be mirrored
  // there, or M == 1 arrives unpadded at a pipeline that expects
  // M % instr_m == 0. Folding the global pipeline into the target attr would
  // let the two sides share this condition too.
  if (passPipeline != TilePassPipeline::PackPeelPipeline &&
      passPipeline != TilePassPipeline::PackPeel4LevelTilingPipeline)
    return false;
  return isGemvLike(linalgOp);
}

static LogicalResult setRootConfigForPackPeelPipeline(
    mlir::FunctionOpInterface entryPointFn, linalg::LinalgOp linalgOp,
    LowerToAIEPassPipeline useLowerToAIEPipeline, AMDAIEDevice targetDevice,
    uint32_t numRows, uint32_t numCols, uint32_t stackSize,
    std::string enableAMDAIEUkernels) {
  AMDAIEDeviceModel deviceModel = getDeviceModel(targetDevice);
  bool isObjectFifo =
      useLowerToAIEPipeline == LowerToAIEPassPipeline::ObjectFifo;
  auto maybePackPeelTiling =
      ParameterSetting::create(linalgOp, isObjectFifo, deviceModel, numRows,
                               numCols, stackSize, enableAMDAIEUkernels);
  if (failed(maybePackPeelTiling)) return failure();
  auto packPeelTiling = maybePackPeelTiling.value();

  // Get M, N, K dimension indices from the input indexing map.
  FailureOr<InputDimsAndSizes> maybeInputDimsAndSizes =
      getInputDimsAndSizes(linalgOp);
  if (failed(maybeInputDimsAndSizes)) return failure();
  SmallVector<unsigned, 2> batchDims = maybeInputDimsAndSizes.value().batchDims;
  SmallVector<unsigned, 2> mDims = maybeInputDimsAndSizes.value().mDims;
  SmallVector<unsigned, 2> nDims = maybeInputDimsAndSizes.value().nDims;
  SmallVector<unsigned, 2> kDims = maybeInputDimsAndSizes.value().kDims;
  if (mDims.empty() || nDims.empty() || kDims.empty()) {
    return linalgOp.emitOpError("failed to fetch m/n/k dims.");
  }

  // ------------------------------------------------------
  // --------------- Set packing config -------------------
  // ------------------------------------------------------
  MLIRContext *context = entryPointFn.getContext();
  unsigned numLoops = linalgOp.getNumLoops();

  // Pack level => 1.
  SmallVector<int64_t> packedSizesL0(numLoops, 0);
  packedSizesL0[mDims.back()] = packPeelTiling.m0Pack;
  packedSizesL0[nDims.back()] = packPeelTiling.n0Pack;
  packedSizesL0[kDims.back()] = packPeelTiling.k0Pack;

  // For matmul, transpose B matrix from [K N n k] to [N K k n]
  // For matmul_transpose_b, we don't have to transpose the B matrix,
  // since it is already [N K n k]
  SmallVector<int64_t> transposePackIndices = {0, 1};
  // There is no corresponding unpack for the specified pack operation
  // 0 is used when unpack is empty
  SmallVector<bool> unpackEmpty = {false, false};
  SmallVector<int64_t> innerPermA = setInnerPermA(isMatmulTransposeA(linalgOp));
  SmallVector<int64_t> innerPermB = setInnerPermB(isMatmulTransposeB(linalgOp));
  SmallVector<SmallVector<int64_t>> innerPerm = {innerPermA, innerPermB};
  bool isBatchMatmul = isa<linalg::BatchMatmulOp>(linalgOp);
  SmallVector<int64_t> outerPermA =
      setOuterPermA(isMatmulTransposeA(linalgOp), isBatchMatmul);
  SmallVector<int64_t> outerPermB =
      setOuterPermB(isMatmulTransposeB(linalgOp), isBatchMatmul);
  SmallVector<SmallVector<int64_t>> outerPerm = {outerPermA, outerPermB};
  if (isObjectFifo) {
    // Add outer permutation for unpack. NOTE: This currently fails for some
    // tests in the AIR pipeline.
    transposePackIndices.push_back(2);
    unpackEmpty.push_back(true);
    innerPerm.push_back({0, 1});
    if (isa<linalg::BatchMatmulOp>(linalgOp)) {
      outerPerm.push_back({0, 2, 1});
    } else {
      outerPerm.push_back({1, 0});
    }
  }

  auto packingConfigLevel0Attr = getPackingConfigPackingLevelAttr(
      context, packedSizesL0, transposePackIndices, unpackEmpty, innerPerm,
      outerPerm);

  // Pack level => 2.
  // The number of loops have increased by 3 due to the first level pack.
  SmallVector<int64_t> packedSizesL1(numLoops + 3, 0);
  packedSizesL1[mDims.back() + 3] = packPeelTiling.m1Pack;
  packedSizesL1[nDims.back() + 3] = packPeelTiling.n1Pack;
  packedSizesL1[kDims.back() + 3] = packPeelTiling.k1Pack;

  // Transpose A matrix from [M K m k m0 k0] to [M K k m m0 k0]
  // Transpose C matrix from [M N m n m0 n0] to [M N n m m0 n0]
  // For matmul, transpose B matrix from [K N k n n0 k0] to [K N n k k0 n0]
  // For matmul_transpose_b, transpose B matrix from [N K n k n0 k0] to
  // [N K k n n0 k0]
  transposePackIndices = {0, 1, 2};
  // Only the third pack operation has a corresponding unpack operation
  unpackEmpty = {false, false, true};
  innerPerm = {innerPermA, innerPermB, {0, 1}};
  if (isa<linalg::BatchMatmulOp>(linalgOp)) {
    outerPerm = {{0, 1, 2, 4, 3}, {0, 1, 2, 4, 3}, {0, 1, 2, 4, 3}};
  } else {
    outerPerm = {{0, 1, 3, 2}, {0, 1, 3, 2}, {0, 1, 3, 2}};
  }
  auto packingConfigLevel1Attr = getPackingConfigPackingLevelAttr(
      context, packedSizesL1, transposePackIndices, unpackEmpty, innerPerm,
      outerPerm);

  SmallVector<PackingConfigPackingLevelAttr> packingConfigLevelsVal = {
      packingConfigLevel0Attr, packingConfigLevel1Attr};
  auto packingConfigLevels =
      PackingConfigPackingLevelsAttr::get(context, packingConfigLevelsVal);
  auto config = PackingConfigAttr::get(context, packingConfigLevels);
  setPackingConfig(linalgOp, config);

  // ------------------------------------------------------
  // -------------- Set lowering config -------------------
  // ------------------------------------------------------
  SmallVector<int64_t> tileSizeLevel0(numLoops, 0);
  if (isa<linalg::BatchMatmulOp>(linalgOp)) {
    assert(!batchDims.empty() && "expected batch dims not empty");
    tileSizeLevel0[batchDims[0]] = 1;
  }
  tileSizeLevel0[mDims[0]] = packPeelTiling.M0;
  tileSizeLevel0[nDims[0]] = packPeelTiling.N0;

  SmallVector<int64_t> tileSizeLevel1(numLoops, 0);
  tileSizeLevel1[kDims[0]] = 1;

  SmallVector<int64_t> tileSizeLevel2(numLoops, 0);
  tileSizeLevel2[mDims[0]] = 1;
  tileSizeLevel2[nDims[0]] = 1;

  TileSizesListType tileSizes = {tileSizeLevel0, tileSizeLevel1,
                                 tileSizeLevel2};
  if (failed(setOpConfigAndEntryPointFnTranslation(
          entryPointFn, linalgOp, tileSizes,
          IREE::Codegen::DispatchLoweringPassPipeline::Custom))) {
    return failure();
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Configuration for Convolution Pipelines
//===----------------------------------------------------------------------===//

static LogicalResult setRootConfigForConvDecomposePipeline(
    mlir::FunctionOpInterface entryPointFn, linalg::LinalgOp linalgOp,
    AMDAIEDevice targetDevice) {
  MLIRContext *context = entryPointFn.getContext();

  AMDAIEDeviceModel deviceModel = getDeviceModel(targetDevice);
  FailureOr<std::array<uint32_t, 3>> maybeInstructionSize =
      getMatmulInstructionSize(linalgOp, deviceModel);
  // TODO: This scalar fallback duplicates `getScalarMatmulPackSize()`. Use the
  // shared helper (and keep it in sync with the padding pass) once conv is
  // lowered directly by this backend instead of through im2col + matmul.
  int64_t OW = 4;
  int64_t OC = 4;
  int64_t IC = 8;
  if (succeeded(maybeInstructionSize)) {
    auto [m, n, k] = maybeInstructionSize.value();
    OW = m;
    OC = n;
    IC = k;
  }

  SmallVector<int64_t> transposePackIndices{0, 1, 2};
  SmallVector<bool> unpackEmpty{false, false, true};

  // Convolution type specific vectors:
  SmallVector<SmallVector<int64_t>> innerPerm;
  SmallVector<SmallVector<int64_t>> outerPerm;
  SmallVector<int64_t> tileSizeLevel0;
  SmallVector<int64_t> tileSizeLevel1;
  SmallVector<int64_t> tileSizeLevel2;
  SmallVector<int64_t> packingSizes;

  // [N, OH, OW, OC, KH, KW, IC].
  if (isConv2DNhwcHwcfOp(linalgOp.getOperation())) {
    // The goal is to pack the input image and kernel as follows, when moving
    // from L2 to L1 (example where there are 32 input channels):
    // Image: memref<1x3x6x32xbf16> ->  memref<1x3x4x6x8xbf16>
    // Kernel: memref<3x3x32x4xbf16> -> memref<3x3x4x1x8x4xbf16>
    innerPerm = {{}, {{1, 0}}, {}};
    outerPerm = {{0, 1, 3, 2}, {}, {0, 1, 2, 3}};
    packingSizes = {0, 0, 0, OC, 0, 0, IC};
    // Target one column of 4 cores, each core processing a different
    // output image row. TODO(newling) use 4x4 array.
    // https://github.com/nod-ai/iree-amd-aie/issues/821
    tileSizeLevel0 = {1, 4, OW, OC, 0, 0, 0};
    tileSizeLevel1 = {1, 1, OW, OC, 0, 0, 0};
    // scf.for tiling of KH, KW, and (packed) IC dimensions:
    tileSizeLevel2 = {0, 0, 0, 0, 1, 1, 1, 0, 0};
  }

  // // [N, OC, OH, OW, IC, KH, KW]
  // TODO(avarma): Currently since we anyway don't support Conv2DNchwFchwOp, the
  // following check has been disabled. else if
  // (isa<linalg::Conv2DNchwFchwOp>(linalgOp)) {
  //   // The matmul reduction dimension is the input channel (IC) dimension.
  //   // For Conv2DNhwcHwcfOp, this dimension is already the inner-most
  //   dimension
  //   // of the input image, and the penultimate dimension of the kernel --
  //   // exactly what we want. For Conv2DNchwFchwOp, can the tensor dimensions
  //   be
  //   // permuted in DMA to get them in the correct positions? For the image
  //   // tensor, only if H*W is a nice power of 2 (DMA constraint). For
  //   kernels,
  //   // it requires h*w is a nice power of 2 -- unlikely, we typically have
  //   // h=w=3. The dimension permutations will therefore often therefore need
  //   to
  //   // be done on the core. We leave this for future work, the expectation
  //   for
  //   // now is that models have been transformed at a high level to avoid
  //   // channel-first convolutions.
  //   return linalgOp.emitError(
  //       "Only channel-last convolution supported currently.");
  // }

  // // [N, OH, OW, C, KW, HW]
  else if (isDepthwiseConv2DNhwcHwcOp(linalgOp.getOperation())) {
    // Notes
    // =====
    // A property of depthwise convolution is that it can't be expressed in
    // terms of matmul, unlike the above (dense) conv-2ds. The tile sizes we
    // choose below are therefore not constrained by AIE matmul instructions.
    //
    // The logic is currently fragile, and there are no guardrails: there are
    // no checks that the data tiles are not too large, or that the input
    // dimensions are perfectly tiled by the hard-coded tile dimensions below.
    // These will be done as a follow-up task.
    auto getElementType = [](Value v) {
      return cast<ShapedType>(v.getType()).getElementType();
    };
    const uint16_t OW_0 = 4;
    const uint16_t OH_1 = 1;

    auto operandType = getElementType(linalgOp->getOperand(0));
    auto maybeMacNumElements = getAIEMacNumElements(
        operandType, getElementType(linalgOp->getResult(0)));
    uint16_t OC_0 = 16;
    if (!failed(maybeMacNumElements)) {
      OC_0 = maybeMacNumElements.value();
    }
    // If the operand type has fewer than 32-bits, we really should be able to
    // get a mac-width for it. Bail because we didn't, there's probably just
    // something missing in a table.
    else if (operandType.getIntOrFloatBitWidth() < 32) {
      return linalgOp.emitError(
          "has an operand type with fewer than 32-bits, but no mac-width "
          "could be determined.");
    }

    const uint16_t OC_1 = OC_0 / 4;
    packingSizes = {0, 0, 0, OC_1, 0, 0};
    innerPerm = {{}, {}, {}};
    outerPerm = {{0, 1, 2, 3}, {0, 1, 2}, {0, 1, 2, 3}};
    // Target one column of 4 cores, each core processing a different
    // output image row. TODO(newling) use 4x4 array.
    // https://github.com/nod-ai/iree-amd-aie/issues/821
    tileSizeLevel0 = {1, 4 * OH_1, OW_0, OC_1, 0, 0};
    tileSizeLevel1 = {1, OH_1, OW_0, OC_1, 0, 0};
    tileSizeLevel2 = {0, 0, 0, 0, 1, 1, 0};
  }

  else {
    return linalgOp.emitError(
        "unrecognised convolution op, cannot set packing config. ");
  }

  assert(!innerPerm.empty() && !outerPerm.empty() && !packingSizes.empty() &&
         !tileSizeLevel0.empty() && !tileSizeLevel1.empty() &&
         "not all vectors for initializing config are non-empty");

  auto packingConfigLevel1Attr = getPackingConfigPackingLevelAttr(
      context, packingSizes, transposePackIndices, unpackEmpty, innerPerm,
      outerPerm);
  SmallVector<PackingConfigPackingLevelAttr> packingConfigLevelsVal{
      packingConfigLevel1Attr};

  auto packingConfigLevels =
      PackingConfigPackingLevelsAttr::get(context, packingConfigLevelsVal);
  auto config = PackingConfigAttr::get(context, packingConfigLevels);
  setPackingConfig(linalgOp, config);

  TileSizesListType tileSizes = {tileSizeLevel0, tileSizeLevel1,
                                 tileSizeLevel2};

  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, linalgOp, tileSizes,
      IREE::Codegen::DispatchLoweringPassPipeline::Custom);
}

//===----------------------------------------------------------------------===//
// Configuration for Copy-based Pipelines
//===----------------------------------------------------------------------===//

/// Note that the following pipeline and configs are still under development,
/// so that some of the tile sizes are hardcoded and may not be optimal.
/// Currently, we only support 2D reduction and softmax ops, and 1D elementwise
/// ops. The tile sizes for parallel dimensions are set the same for these ops,
/// but they might become different eventually.
static LogicalResult setRootConfigForSoftmaxCopyPipeline(
    mlir::FunctionOpInterface entryPointFn, linalg::SoftmaxOp softmaxOp,
    AMDAIEDevice targetDevice, uint32_t numRows, uint32_t numCols,
    uint32_t stackSize, std::string enableAMDAIEUkernels) {
  Value input = softmaxOp.getDpsInputOperand(0)->get();
  Value output = softmaxOp.getDpsInitOperand(0)->get();
  auto inputType = llvm::cast<ShapedType>(input.getType());
  auto outType = llvm::cast<ShapedType>(output.getType());
  // Get the number of bytes per element for input and output types.
  uint32_t nBytesIn = inputType.getElementTypeBitWidth() / 8;
  uint32_t nBytesOut = outType.getElementTypeBitWidth() / 8;
  // Get the device model for the target device.
  AMDAIEDeviceModel deviceModel = getDeviceModel(targetDevice);
  // We don't tile the reduction dim as the softmax op is not a pure reduction
  // op.  For the outer dimension, the maximum tile size is constrained by:
  // - the local memory capacity of the AIE core tile,
  // - the size of local memory reserved for the stack,
  // - the shape of the input tensor (identical to the output shape),
  // - the size of each element in bytes, and
  // - the use of double buffering
  ArrayRef<int64_t> inputShape = inputType.getShape();
  assert(inputShape.size() == 2 && "expected the input as 2D");
  int64_t maxM1Tile = (deviceModel.getCoreTileLocalMemorySize() - stackSize) /
                      (inputShape[1] * (nBytesIn + nBytesOut) * 2);
  if (maxM1Tile <= 0) {
    return softmaxOp.emitError(
        "failed to set the tile size, the reduction dimension is too large to "
        "fit in the local memory");
  }
  // TODO (zhewen): The value `32` is currently an arbitrary choice.
  // Increasing it may improve local memory utilization but could limit
  // parallelism across multiple AIE cores. Decreasing it may allow better
  // parallelization across cores but might result in less efficient data
  // transfer due to smaller tile sizes.
  int64_t m1Tile =
      std::min<int64_t>(findLargestFactor(inputShape[0], maxM1Tile), 32);
  int64_t m0Tile = std::min<int64_t>(inputShape[0], numRows * numCols * m1Tile);

  SmallVector<int64_t> tileSizeLevel0 = {m0Tile, 0};
  SmallVector<int64_t> tileSizeLevel1 = {m1Tile, 0};
  SmallVector<int64_t> tileSizeLevel2 = {0, 0};
  if (failed(setOpConfigAndEntryPointFnTranslation(
          entryPointFn, softmaxOp,
          TileSizesListType{tileSizeLevel0, tileSizeLevel1, tileSizeLevel2},
          IREE::Codegen::DispatchLoweringPassPipeline::Custom))) {
    return failure();
  }
  return success();
}

static LogicalResult setRootConfigForReductionCopyPipeline(
    mlir::FunctionOpInterface entryPointFn, linalg::LinalgOp linalgOp,
    AMDAIEDevice targetDevice, uint32_t numRows, uint32_t numCols,
    std::string enableAMDAIEUkernels) {
  ArrayRef<int64_t> inputShape =
      llvm::cast<ShapedType>(linalgOp.getDpsInputOperand(0)->get().getType())
          .getShape();
  assert(inputShape.size() == 2 && "expected the input as 2D");
  int64_t m1Tile = std::min<int64_t>(inputShape[0], 32);
  int64_t m0Tile = std::min<int64_t>(inputShape[0], numRows * numCols * m1Tile);

  SmallVector<int64_t> tileSizeLevel0 = {m0Tile, 0};
  SmallVector<int64_t> tileSizeLevel1 = {m1Tile, 0};
  SmallVector<int64_t> tileSizeLevel2 = {0, 0};
  if (failed(setOpConfigAndEntryPointFnTranslation(
          entryPointFn, linalgOp,
          TileSizesListType{tileSizeLevel0, tileSizeLevel1, tileSizeLevel2},
          IREE::Codegen::DispatchLoweringPassPipeline::Custom))) {
    return failure();
  }
  return success();
}

static LogicalResult setRootConfigForElementwiseCopyPipeline(
    mlir::FunctionOpInterface entryPointFn, linalg::LinalgOp linalgOp,
    AMDAIEDevice targetDevice, uint32_t numRows, uint32_t numCols,
    std::string enableAMDAIEUkernels) {
  ArrayRef<int64_t> inputShape =
      llvm::cast<ShapedType>(linalgOp.getDpsInputOperand(0)->get().getType())
          .getShape();
  assert(inputShape.size() == 1 && "expected the input as 1D");
  int64_t m1Tile = std::min<int64_t>(inputShape[0], 32);
  int64_t m0Tile = std::min<int64_t>(inputShape[0], numRows * m1Tile);

  SmallVector<int64_t> tileSizeLevel0 = {m0Tile};
  SmallVector<int64_t> tileSizeLevel1 = {m1Tile};
  if (failed(setOpConfigAndEntryPointFnTranslation(
          entryPointFn, linalgOp,
          TileSizesListType{tileSizeLevel0, tileSizeLevel1},
          IREE::Codegen::DispatchLoweringPassPipeline::Custom))) {
    return failure();
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Root Configurations
//===----------------------------------------------------------------------===//

/// Sets the lowering configuration for dispatch region with root op that
/// is a generic op.
static LogicalResult setRootConfigForPoolPipeline(
    mlir::FunctionOpInterface entryPointFn, linalg::LinalgOp linalgOp,
    const MaxPoolingDims &pool, AMDAIEDeviceModel deviceModel,
    uint32_t numRows, uint32_t numCols, uint32_t stackSize,
    PoolCoreSplit poolCoreSplit, PoolColumnsPolicy poolColumnsPolicy);

static LogicalResult setRootConfig(mlir::FunctionOpInterface entryPointFn,
                                   linalg::GenericOp genericOp,
                                   TilePassPipeline passPipeline,
                                   LowerToAIEPassPipeline useLowerToAIEPipeline,
                                   AMDAIEDevice targetDevice, uint32_t numRows,
                                   uint32_t numCols, uint32_t stackSize,
                                   std::string enableAMDAIEUkernels,
                                   PoolCoreSplit poolCoreSplit,
                                   PoolColumnsPolicy poolColumnsPolicy) {
  assert(!getLoweringConfig<IREE::Codegen::LoweringConfigAttr>(genericOp) &&
         "expected lowering_config is not set");

  // Max pooling only reaches the backend when the Flow placement admitted it
  // (`accelerate-pooling`); it always takes the pool pipeline, whatever the
  // global tile pipeline is (a module mixes it with conv matmuls).
  if (FailureOr<MaxPoolingDims> pool = getMaxPoolingDims(genericOp);
      succeeded(pool)) {
    return setRootConfigForPoolPipeline(entryPointFn, genericOp, *pool,
                                        getDeviceModel(targetDevice), numRows,
                                        numCols, stackSize, poolCoreSplit,
                                        poolColumnsPolicy);
  }

  if (FailureOr<ConvDims> conv =
          takesConvPipeline(entryPointFn, genericOp, passPipeline);
      succeeded(conv)) {
    return setRootConfigForConvPipeline(entryPointFn, genericOp, *conv,
                                        getDeviceModel(targetDevice), numRows,
                                        numCols, stackSize,
                                        enableAMDAIEUkernels);
  }

  if (isMatmul(genericOp) || isMatmulTransposeA(genericOp) ||
      isMatmulTransposeB(genericOp)) {
    // M == 1 shapes leave the pack-peel variants here; see `isGemvLike`.
    if (takesGemvPipeline(genericOp, passPipeline)) {
      return setRootConfigForGemvPipeline(entryPointFn, genericOp,
                                          getDeviceModel(targetDevice), numRows,
                                          numCols, stackSize,
                                          enableAMDAIEUkernels);
    }
    if (passPipeline == TilePassPipeline::PackPeelPipeline) {
      return setRootConfigForPackPeelPipeline(
          entryPointFn, genericOp, useLowerToAIEPipeline, targetDevice, numRows,
          numCols, stackSize, enableAMDAIEUkernels);
    }
    if (passPipeline == TilePassPipeline::PackPeel4LevelTilingPipeline) {
      return setRootConfigForPackPeel4LevelTilingPipeline(
          entryPointFn, genericOp, useLowerToAIEPipeline, targetDevice, numRows,
          numCols, stackSize, enableAMDAIEUkernels);
    }
  } else if (isConvOp(genericOp)) {
    // Current tiling strategy is based on llvm-cpu ConvTileAndDecomposeExpert.
    if (passPipeline == TilePassPipeline::ConvDecomposePipeline)
      return setRootConfigForConvDecomposePipeline(
          entryPointFn, cast<linalg::LinalgOp>(genericOp.getOperation()),
          targetDevice);
  } else if (isReductionOp(genericOp)) {
    if (passPipeline == TilePassPipeline::GeneralCopyPipeline) {
      return setRootConfigForReductionCopyPipeline(
          entryPointFn, genericOp, targetDevice, numRows, numCols,
          enableAMDAIEUkernels);
    }
  } else if (isElementwise(genericOp)) {
    if (passPipeline == TilePassPipeline::GeneralCopyPipeline) {
      return setRootConfigForElementwiseCopyPipeline(
          entryPointFn, genericOp, targetDevice, numRows, numCols,
          enableAMDAIEUkernels);
    }
  }
  return genericOp.emitError("Unhandled pass pipeline in setRootConfig.");
}

/// Tile choice for a 2-D max pooling generic (channels-last: `d*stride + k`
/// input maps over the spatial dims, channel indexed directly; `maximumf`
/// body) lowered with the copy-based pool pipeline.
///
/// Two forall levels over the output (parallel) dims only -- L0 is the block a
/// memtile stages, L1 the tile one core computes; the window (reduction) dims
/// are never tiled and stay inside the core op, so the input slice a level
/// moves is the bounding box `(t - 1) * stride + window` (unit stride, which is
/// what the DMA lowering supports). Search, over all divisor tiles:
///   * L1: input slice + output tile, double-buffered, within core memory.
///   * Cores: one output dim `d` is distributed over `n` cores (1-D forall,
///     filled column first like GEMV): `n <= numRows` (one column) or a
///     multiple of numRows filling whole columns. When several columns are
///     used the L2 blocks are split across them along their first non-unit
///     dim, so that dim must be `d`, split evenly, and (for a spatial dim) have
///     non-overlapping windows (window == stride).
///   * Block forall: at most two dims with more than one block (mapping limit).
///   * L2: block input + output, double-buffered, per used column, within a
///     memtile.
/// Ranking: more cores, then a larger tile along the innermost (channel) dim
/// (longer contiguous DMA bursts), then a larger L1 tile, then larger block
/// extents from the innermost dim outwards.
namespace {

/// Output-dim geometry of a max pooling shared by the pool tiling strategies.
/// `bounds`, `window` and `stride` are indexed by output (parallel) dim; a
/// non-spatial dim has window = stride = 1.
struct PoolGeometry {
  SmallVector<int64_t> bounds;
  SmallVector<int64_t> window;
  SmallVector<int64_t> stride;
  int64_t bytesIn;
  int64_t bytesOut;
  int64_t l1Limit;
  int64_t l2Limit;

  unsigned numOut() const { return bounds.size(); }
  /// Input extent needed for `t` outputs along `d` (the bounding box of their
  /// windows; unit stride).
  int64_t inExtent(unsigned d, int64_t t) const {
    return (t - 1) * stride[d] + window[d];
  }
  int64_t prodIn(ArrayRef<int64_t> t) const {
    int64_t p = 1;
    for (unsigned d = 0; d < numOut(); ++d) p *= inExtent(d, t[d]);
    return p;
  }
  int64_t prodOut(ArrayRef<int64_t> t) const {
    int64_t p = 1;
    for (unsigned d = 0; d < numOut(); ++d) p *= t[d];
    return p;
  }
  /// Double-buffered input bounding box + output tile.
  int64_t l1Bytes(ArrayRef<int64_t> t) const {
    return 2 * (prodIn(t) * bytesIn + prodOut(t) * bytesOut);
  }
  /// Double-buffered block, spread over `cols` memtiles.
  int64_t l2BytesPerCol(ArrayRef<int64_t> block, int64_t cols) const {
    return 2 * (prodIn(block) * bytesIn + prodOut(block) * bytesOut) / cols;
  }
  /// Dims the block forall iterates more than once (TileAndFuse maps at most
  /// two of them).
  int nonUnitBlocks(ArrayRef<int64_t> block) const {
    int n = 0;
    for (unsigned d = 0; d < numOut(); ++d)
      if (bounds[d] / block[d] > 1) ++n;
    return n;
  }
};

/// A pool tiling: the core (L1) tile and block (L2) tile over the output dims,
/// the dims the core forall iterates (`coreDims`, each tiled at both levels)
/// and the dim that always keeps a level-0 tile so a block forall exists.
struct PoolTiling {
  SmallVector<int64_t> tile;
  SmallVector<int64_t> block;
  SmallVector<unsigned> coreDims;
  unsigned blockDim;
};

SmallVector<int64_t> divisorsOf(int64_t n) {
  SmallVector<int64_t> r;
  for (int64_t i = 1; i <= n; ++i)
    if (n % i == 0) r.push_back(i);
  return r;
}

/// `PoolCoreSplit::Search`: every divisor combination of the output dims is an
/// L1 tile candidate; cores are spread along exactly one output dim, filling
/// whole columns; when more than one column is used the L2 block must be
/// splittable across the columns' memtiles along that dim (first non-unit
/// dim, even split, non-overlapping windows). Ranked by core count, then the
/// innermost (channel) tile, then L1 bytes, then block extents innermost
/// first.
FailureOr<PoolTiling> searchPoolTiling(const PoolGeometry &g, int64_t numRows,
                                       int64_t numCols) {
  unsigned numOut = g.numOut();
  int64_t numCores = numRows * numCols;
  SmallVector<int64_t> bestKey, bestTile, bestBlock;
  int bestDim = -1;
  auto consider = [&](ArrayRef<int64_t> t) {
    int64_t l1 = g.l1Bytes(t);
    if (l1 > g.l1Limit) return;
    for (unsigned d = 0; d < numOut; ++d) {
      for (int64_t n : divisorsOf(g.bounds[d] / t[d])) {
        int64_t cores = n;
        if (cores > numCores) continue;
        int64_t cols = 1;
        if (cores > numRows) {
          if (cores % numRows != 0) continue;
          cols = cores / numRows;
          if (cols > numCols) continue;
        }
        SmallVector<int64_t> block(t.begin(), t.end());
        block[d] = t[d] * n;
        if (cols > 1) {
          int fin = -1, fout = -1;
          for (unsigned i = 0; i < numOut && fin < 0; ++i)
            if (g.inExtent(i, block[i]) > 1) fin = i;
          for (unsigned i = 0; i < numOut && fout < 0; ++i)
            if (block[i] > 1) fout = i;
          if (fin != static_cast<int>(d) || fout != static_cast<int>(d))
            continue;
          if (g.inExtent(d, block[d]) % cols != 0 || block[d] % cols != 0)
            continue;
          if (g.window[d] != g.stride[d]) continue;
        }
        if (g.nonUnitBlocks(block) > 2) continue;
        if (g.l2BytesPerCol(block, cols) > g.l2Limit) continue;
        SmallVector<int64_t> key = {cores, t[numOut - 1], l1};
        for (int i = numOut - 1; i >= 0; --i) key.push_back(block[i]);
        if (bestKey.empty() ||
            std::lexicographical_compare(bestKey.begin(), bestKey.end(),
                                         key.begin(), key.end())) {
          bestKey = key;
          bestTile.assign(t.begin(), t.end());
          bestBlock = block;
          bestDim = d;
        }
      }
    }
  };
  SmallVector<SmallVector<int64_t>> divs;
  for (unsigned d = 0; d < numOut; ++d) divs.push_back(divisorsOf(g.bounds[d]));
  SmallVector<int64_t> tile(numOut, 1);
  std::function<void(unsigned)> enumerateTiles = [&](unsigned d) {
    if (d == numOut) {
      consider(tile);
      return;
    }
    for (int64_t t : divs[d]) {
      tile[d] = t;
      enumerateTiles(d + 1);
    }
  };
  enumerateTiles(0);
  if (bestKey.empty()) return failure();
  return PoolTiling{bestTile, bestBlock, {static_cast<unsigned>(bestDim)},
                    static_cast<unsigned>(bestDim)};
}

/// `PoolCoreSplit::SpatialChannel`: a fixed 2-D core grid.
///   * columns <- the leading spatial output dim (OH) split by
///     `choosePoolColumns` (its odd factor, else the largest divisor that
///     fits), or, when the pooling carries a leading chunk dim N > 1 (the
///     preprocessing halo split of an overlapping-window pooling), that dim
///     with cols = N;
///   * rows <- the channel dim, `rows` = the largest divisor of C <= numRows,
///     each row taking C / rows channels.
/// The L1 tile is then [tOh, tOw, C / rows] with the largest L1 footprint,
/// preferring a wide OW tile (longer contiguous DMA runs) over a tall OH tile;
/// the block is [cols * tOh, tOw, C] (or [N, tOh, tOw, C]). Remaining OH / OW
/// blocks iterate in time. Fails (caller falls back to the search) when the
/// grid degenerates to one core, the memtile pieces would overlap (window !=
/// stride along OH with OH on the columns), N exceeds the column count, or no
/// tile fits.
FailureOr<PoolTiling> spatialChannelPoolTiling(const PoolGeometry &g,
                                               const MaxPoolingDims &pool,
                                               int64_t numRows, int64_t numCols,
                                               PoolColumnsPolicy policy) {
  unsigned numOut = g.numOut();
  if (pool.spatialDims.size() != 2) return failure();
  unsigned dS = pool.spatialDims[0];
  unsigned dW = pool.spatialDims[1];
  unsigned dC = numOut - 1;
  if (dC == dS || dC == dW) return failure();
  int64_t OH = g.bounds[dS], OW = g.bounds[dW], C = g.bounds[dC];
  // Column dim: a leading non-unit plain dim (halo chunks) if present, else OH.
  int dCol = -1;
  int64_t cols = 1;
  for (unsigned d = 0; d < dS; ++d) {
    if (d != dC && g.bounds[d] > 1) {
      dCol = d;
      break;
    }
  }
  if (dCol >= 0) {
    cols = g.bounds[dCol];
    if (cols > numCols) return failure();
  } else {
    dCol = dS;
    // Same rule and bytes as the preprocessing pass, which has already padded
    // OH when the policy asked for it (so `allowPad = false` here).
    PoolShape shape{OW,          C,           g.window[dS], g.window[dW],
                    g.stride[dS], g.stride[dW], g.bytesIn,   g.bytesOut};
    cols = choosePoolColumns(OH, numCols, policy, shape, /*allowPad=*/false)
               .cols;
    // The L2 block is split along OH across the columns' memtiles: pieces must
    // not overlap.
    if (cols > 1 && g.window[dS] != g.stride[dS]) return failure();
  }
  int64_t rows = findLargestFactor(C, numRows);
  if (cols * rows <= 1) return failure();
  int64_t tC = C / rows;

  const bool colsOnOh = static_cast<unsigned>(dCol) == dS;
  auto makeBlock = [&](ArrayRef<int64_t> tile) {
    SmallVector<int64_t> block(tile.begin(), tile.end());
    block[dC] = C;
    if (colsOnOh)
      block[dS] = cols * tile[dS];
    else
      block[dCol] = cols;
    return block;
  };
  SmallVector<int64_t> bestKey, bestTile;
  for (int64_t tOh : divisorsOf(colsOnOh ? OH / cols : OH)) {
    for (int64_t tOw : divisorsOf(OW)) {
      SmallVector<int64_t> tile(numOut, 1);
      tile[dS] = tOh;
      tile[dW] = tOw;
      tile[dC] = tC;
      int64_t l1 = g.l1Bytes(tile);
      if (l1 > g.l1Limit) continue;
      SmallVector<int64_t> block = makeBlock(tile);
      if (g.nonUnitBlocks(block) > 2) continue;
      if (g.l2BytesPerCol(block, cols) > g.l2Limit) continue;
      // Largest L1 footprint first, then the wider OW tile, then OH.
      SmallVector<int64_t> key = {l1, tOw, tOh};
      if (bestKey.empty() ||
          std::lexicographical_compare(bestKey.begin(), bestKey.end(),
                                       key.begin(), key.end())) {
        bestKey = key;
        bestTile = tile;
      }
    }
  }
  if (bestKey.empty()) return failure();
  // A one-column grid is a plain split of C over the rows: express it as the
  // 1-D core forall over C that `distributeCoresToMultiColumns` lays down
  // column 0 (as the search does). A 2-D forall with a unit OH dim would not
  // work: TileAndFuse hands mapping attributes to the non-unit dims first, so
  // C would take the column mapping and the four cores would land in four
  // columns fed by one memtile ("no consumer DMA channel available").
  if (cols == 1)
    return PoolTiling{bestTile, makeBlock(bestTile), {dC}, dC};
  return PoolTiling{bestTile, makeBlock(bestTile),
                    {static_cast<unsigned>(dCol), dC},
                    static_cast<unsigned>(dCol)};
}

}  // namespace

/// Sets the lowering configuration for a 2-D max pooling: two tile levels over
/// the output dims only (block -> L2, core -> L1), the window untiled, and the
/// `"pool"` tile-pipeline override. `poolCoreSplit` picks how cores are laid
/// out (see `PoolCoreSplit`); the spatial-channel grid falls back to the search
/// when the shape does not admit it.
static LogicalResult setRootConfigForPoolPipeline(
    mlir::FunctionOpInterface entryPointFn, linalg::LinalgOp linalgOp,
    const MaxPoolingDims &pool, AMDAIEDeviceModel deviceModel,
    uint32_t numRows, uint32_t numCols, uint32_t stackSize,
    PoolCoreSplit poolCoreSplit, PoolColumnsPolicy poolColumnsPolicy) {
  SmallVector<int64_t> bounds = linalgOp.getStaticLoopRanges();
  if (llvm::any_of(bounds, ShapedType::isDynamic))
    return linalgOp.emitOpError("pool pipeline expects static shapes");
  unsigned numLoops = bounds.size();
  unsigned numOut = linalgOp.getNumParallelLoops();

  PoolGeometry g;
  g.bounds.assign(bounds.begin(), bounds.begin() + numOut);
  g.window.assign(numOut, 1);
  g.stride.assign(numOut, 1);
  for (auto [i, o] : llvm::enumerate(pool.spatialDims)) {
    g.window[o] = bounds[pool.windowDims[i]];
    g.stride[o] = pool.strides[i];
  }
  g.bytesIn =
      getElementTypeOrSelf(linalgOp.getDpsInputOperand(0)->get().getType())
          .getIntOrFloatBitWidth() /
      8;
  g.bytesOut =
      getElementTypeOrSelf(linalgOp.getDpsInitOperand(0)->get().getType())
          .getIntOrFloatBitWidth() /
      8;
  // The core's stack shares L1 with the tiles, as in the GEMV pipeline.
  g.l1Limit = deviceModel.getCoreTileLocalMemorySize() - stackSize;
  g.l2Limit = deviceModel.getMemTileSizeInBytes();

  FailureOr<PoolTiling> tiling = failure();
  if (poolCoreSplit == PoolCoreSplit::SpatialChannel)
    tiling = spatialChannelPoolTiling(g, pool, numRows, numCols,
                                      poolColumnsPolicy);
  if (failed(tiling)) tiling = searchPoolTiling(g, numRows, numCols);
  if (failed(tiling)) {
    return linalgOp.emitOpError("pool tiles do not fit in core memory (")
           << g.l1Limit << " bytes).";
  }

  // A dim whose tile equals its extent at a level is left untiled there (0),
  // so each forall only carries the dims that actually iterate: with the
  // search the core forall is 1-D over the distributed dim, which is what
  // `distributeCoresToMultiColumns` (row = iv % numRows, col = iv / numRows)
  // recognises; with the spatial-channel grid it is 2-D (OH, C) and the pool
  // pipeline maps OH to columns and C to rows. A forall with extra unit dims
  // would keep every core in column 0 and run past the last row. The core
  // dims are always tiled so a forall exists at both levels even when a dim
  // has a single iteration.
  SmallVector<int64_t> tileSizeLevel0(numLoops, 0);
  SmallVector<int64_t> tileSizeLevel1(numLoops, 0);
  for (unsigned d = 0; d < numOut; ++d) {
    bool coreDim = llvm::is_contained(tiling->coreDims, d);
    tileSizeLevel0[d] =
        (d == tiling->blockDim || tiling->block[d] != bounds[d])
            ? tiling->block[d]
            : 0;
    tileSizeLevel1[d] =
        (coreDim || tiling->tile[d] != tiling->block[d]) ? tiling->tile[d] : 0;
  }
  MLIRContext *context = entryPointFn.getContext();
  auto pipelineConfig = DictionaryAttr::get(
      context, {NamedAttribute(StringAttr::get(context, kTilePipelineOverrideName),
                               StringAttr::get(context, kPoolPipelineName))});
  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, linalgOp, TileSizesListType{tileSizeLevel0, tileSizeLevel1},
      IREE::Codegen::DispatchLoweringPassPipeline::Custom,
      /*workgroupSize=*/{}, /*subgroupSize=*/{}, pipelineConfig);
}

/// Sets the lowering configuration for dispatch region with root op that
/// implements the contraction operation interface.
static LogicalResult setRootConfig(mlir::FunctionOpInterface entryPointFn,
                                   linalg::ContractionOpInterface contractionOp,
                                   TilePassPipeline passPipeline,
                                   LowerToAIEPassPipeline useLowerToAIEPipeline,
                                   AMDAIEDevice targetDevice, uint32_t numRows,
                                   uint32_t numCols, uint32_t stackSize,
                                   std::string enableAMDAIEUkernels) {
  assert(!getLoweringConfig<IREE::Codegen::LoweringConfigAttr>(contractionOp) &&
         "expected lowering_config is not set");
  auto linalgOp = cast<linalg::LinalgOp>(contractionOp.getOperation());

  // M == 1 shapes leave the pack-peel variants here; see `isGemvLike`.
  if (takesGemvPipeline(linalgOp, passPipeline)) {
    return setRootConfigForGemvPipeline(entryPointFn, linalgOp,
                                        getDeviceModel(targetDevice), numRows,
                                        numCols, stackSize,
                                        enableAMDAIEUkernels);
  }
  // TODO (nmeshram) : This needs to be moved in a separate more generalized
  // logic. Also, need a flag to experiment between pad based and pack based
  // approach which will have different tile sizes and pass pipelines
  if (passPipeline == TilePassPipeline::PackPeelPipeline) {
    return setRootConfigForPackPeelPipeline(
        entryPointFn, linalgOp, useLowerToAIEPipeline, targetDevice, numRows,
        numCols, stackSize, enableAMDAIEUkernels);
  }
  if (passPipeline == TilePassPipeline::PackPeel4LevelTilingPipeline) {
    return setRootConfigForPackPeel4LevelTilingPipeline(
        entryPointFn, linalgOp, useLowerToAIEPipeline, targetDevice, numRows,
        numCols, stackSize, enableAMDAIEUkernels);
  }
  return linalgOp.emitError("Unhandled pass pipeline in setRootConfig.");
}

/// Sets the lowering configuration for dispatch region with root op that
/// is a softmax op.
static LogicalResult setRootConfig(mlir::FunctionOpInterface entryPointFn,
                                   linalg::SoftmaxOp softmaxOp,
                                   TilePassPipeline passPipeline,
                                   LowerToAIEPassPipeline useLowerToAIEPipeline,
                                   AMDAIEDevice targetDevice, uint32_t numRows,
                                   uint32_t numCols, uint32_t stackSize,
                                   std::string enableAMDAIEUkernels) {
  assert(!getLoweringConfig<IREE::Codegen::LoweringConfigAttr>(softmaxOp) &&
         "expected lowering_config is not set");
  if (passPipeline == TilePassPipeline::GeneralCopyPipeline)
    return setRootConfigForSoftmaxCopyPipeline(entryPointFn, softmaxOp,
                                               targetDevice, numRows, numCols,
                                               stackSize, enableAMDAIEUkernels);
  return softmaxOp.emitError("Unhandled pass pipeline in setRootConfig.");
}

/// Sets the lowering configuration for dispatch region with root op that
/// implements the convolution operation interface.
static LogicalResult setConvRootConfig(mlir::FunctionOpInterface entryPointFn,
                                       linalg::ConvolutionOpInterface convOp,
                                       TilePassPipeline passPipeline,
                                       AMDAIEDevice targetDevice,
                                       uint32_t numRows, uint32_t numCols,
                                       uint32_t stackSize) {
  assert(!getLoweringConfig<IREE::Codegen::LoweringConfigAttr>(convOp) &&
         "expected lowering_config is not set");
  auto linalgOp = cast<linalg::LinalgOp>(convOp.getOperation());

  if (FailureOr<ConvDims> conv =
          takesConvPipeline(entryPointFn, linalgOp, passPipeline);
      succeeded(conv)) {
    // The pipeline's copy insertion and producer fusion handle the generic
    // form only, which is what iree-compile hands the backend (named convs
    // are generalized before dispatch formation).
    return linalgOp.emitOpError(
        "native conv pipeline: needs the conv as a linalg.generic (generalize "
        "the named op first)");
  }

  // Current tiling strategy is based on llvm-cpu ConvTileAndDecomposeExpert.
  if (passPipeline == TilePassPipeline::ConvDecomposePipeline)
    return setRootConfigForConvDecomposePipeline(entryPointFn, linalgOp,
                                                 targetDevice);
  return linalgOp.emitError("Unhandled pass pipeline in setConvRootConfig.");
}

/// Redirects to methods that set the configuration based on operation type.
static LogicalResult setRootConfigImpl(
    mlir::FunctionOpInterface entryPointFn, Operation *op,
    TilePassPipeline passPipeline, LowerToAIEPassPipeline useLowerToAIEPipeline,
    AMDAIEDevice targetDevice, uint32_t numRows, uint32_t numCols,
    uint32_t stackSize, std::string enableAMDAIEUkernels,
    PoolCoreSplit poolCoreSplit, PoolColumnsPolicy poolColumnsPolicy) {
  auto setRootConfigFn = [&](Operation *op) -> LogicalResult {
    return TypeSwitch<Operation *, LogicalResult>(op)
        // TODO (nmeshram): This is very limited for now, plan is to
        // let it first crash for all the other ops and then consiously
        // add support for them, this way we can verify our work.
        // TODO (vivian): add support for other conv interface ops
        .Case<linalg::Conv2DNhwcHwcfOp, linalg::Conv2DNchwFchwOp,
              linalg::DepthwiseConv2DNhwcHwcOp>([&](auto op) {
          return setConvRootConfig(entryPointFn, op, passPipeline,
                                   targetDevice, numRows, numCols, stackSize);
        })
        .Case<linalg::GenericOp>([&](auto op) {
          return setRootConfig(entryPointFn, op, passPipeline,
                               useLowerToAIEPipeline, targetDevice, numRows,
                               numCols, stackSize, enableAMDAIEUkernels,
                               poolCoreSplit, poolColumnsPolicy);
        })
        .Case<linalg::ContractionOpInterface>([&](auto op) {
          return setRootConfig(entryPointFn, op, passPipeline,
                               useLowerToAIEPipeline, targetDevice, numRows,
                               numCols, stackSize, enableAMDAIEUkernels);
        })
        .Case<linalg::SoftmaxOp>([&](auto op) {
          return setRootConfig(entryPointFn, op, passPipeline,
                               useLowerToAIEPipeline, targetDevice, numRows,
                               numCols, stackSize, enableAMDAIEUkernels);
        })
        .Default([&](Operation *op) { return success(); });
  };
  return setRootConfigFn(op);
}

/// Sets the translation information to use for a dispatch region.
static LogicalResult setTranslationInfoAndRootConfig(
    mlir::FunctionOpInterface entryPointFn, ArrayRef<Operation *> computeOps,
    TilePassPipeline passPipeline, LowerToAIEPassPipeline useLowerToAIEPipeline,
    AMDAIEDevice targetDevice, uint32_t numRows, uint32_t numCols,
    uint32_t stackSize, std::string enableAMDAIEUkernels,
    PoolCoreSplit poolCoreSplit, PoolColumnsPolicy poolColumnsPolicy) {
  // Make sure that lowering_config is not preset on any compute ops.
  for (auto computeOp : computeOps) {
    if (getLoweringConfig<IREE::Codegen::LoweringConfigAttr>(computeOp))
      return failure();
  }

  FailureOr<Operation *> rootOp = getRootOperation(computeOps);
  if (failed(rootOp)) return failure();
  Operation *rootOperation = rootOp.value();

  // TODO (nmeshram): Handle the case with no known root operation.
  if (!rootOperation)
    return entryPointFn.emitError("Case with no root ops not yet supported.");

  if (failed(setRootConfigImpl(entryPointFn, rootOperation, passPipeline,
                               useLowerToAIEPipeline, targetDevice, numRows,
                               numCols, stackSize, enableAMDAIEUkernels,
                               poolCoreSplit, poolColumnsPolicy)))
    return failure();
  return success();
}

//===----------------------------------------------------------------------===//
// Entry Point
//===----------------------------------------------------------------------===//

LogicalResult initAIELaunchConfig(FunctionOpInterface funcOp,
                                  TilePassPipeline passPipeline,
                                  LowerToAIEPassPipeline useLowerToAIEPipeline,
                                  AMDAIEDevice targetDevice, uint32_t numRows,
                                  uint32_t numCols, uint32_t stackSize,
                                  std::string enableAMDAIEUkernels,
                                  PoolCoreSplit poolCoreSplit,
                                  PoolColumnsPolicy poolColumnsPolicy) {
  if (getTranslationInfo(funcOp)) return success();

  // TODO (nmeshram): Need a default pipeline for control flow cases.
  if (funcOp.empty() || !llvm::hasSingleElement(funcOp.getFunctionBody()))
    return funcOp.emitError("Control flow not yet supported.");

  SmallVector<Operation *> computeOps = getComputeOps(funcOp);
  if (failed(setTranslationInfoAndRootConfig(
          funcOp, computeOps, passPipeline, useLowerToAIEPipeline, targetDevice,
          numRows, numCols, stackSize, enableAMDAIEUkernels, poolCoreSplit,
          poolColumnsPolicy)))
    return failure();

  // The root configuration setting introduces `tensor.dim` operations.
  // Resolve those away.
  RewritePatternSet patterns(funcOp.getContext());
  memref::populateResolveRankedShapedTypeResultDimsPatterns(patterns);
  return applyPatternsGreedily(funcOp, std::move(patterns));
}

}  // namespace mlir::iree_compiler::AMDAIE
