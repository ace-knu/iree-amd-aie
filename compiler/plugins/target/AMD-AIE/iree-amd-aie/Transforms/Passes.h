// Copyright 2023 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_AMD_AIE_TRANSFORMS_PASSES_H_
#define IREE_AMD_AIE_TRANSFORMS_PASSES_H_

#include "iree-amd-aie/Transforms/PassDetail.h"
#include "iree-amd-aie/aie_runtime/AMDAIEEnums.h"
#include "mlir/Pass/Pass.h"

namespace mlir::iree_compiler::AMDAIE {

/// Add passes to lower to AIE objectFifos.
void addAMDAIEObjectFifoLoweringPasses(
    OpPassManager &passManager, PacketFlowStrategy packetFlowStrategy,
    TilePassPipeline useTilePipeline, bool enableVectorizationPasses,
    bool enableCoalescingLoops, bool enableCollapsingUnitDims,
    OutliningStrategy enableFunctionOutlining, int outliningLoopInCallCount,
    bool insertLoopAroundCoreBlock, uint32_t numCols, bool emitCtrlPkt,
    uint32_t coreStackSize, bool reprogramDmas, bool liftCoreConstants = false,
    bool vectorizeRequantization = false, bool vectorizeFloatEpilogues = false,
    bool dynamicBufferSelect = false);

/// Add passes to lower from MLIR-AIR through AIE. This is
/// currently the default passes used for lowering after IREEs tiling.
void addMLIRAIRLoweringPasses(OpPassManager &passManager, AMDAIEDevice device,
                              TilePassPipeline useTilePipeline,
                              bool matmulElementwiseFusion,
                              bool enableVectorizationPasses);

/// Add lowering passes from MLIR-AIE. This is
/// currently the default passes used for lowering from AIE dialect.
void addMLIRAIELoweringPasses(OpPassManager &passManager,
                              TilePassPipeline useTilePipeline,
                              bool liftCoreConstants = false,
                              bool vectorizeRequantization = false,
                              bool vectorizeFloatEpilogues = false);

/// Populates passes needed to lower linalg/arith/math ops to LLVM dialect via
/// the structured ops path. The pass manager `pm` here operate on the module
/// within the IREE::HAL::ExecutableOp.
void buildAMDAIETransformPassPipeline(
    OpPassManager &variantPassManager, AMDAIEDevice device, uint32_t numRows,
    uint32_t numCols, TilePassPipeline useTilePipeline,
    LowerToAIEPassPipeline useLowerToAIEPipeline, bool matmulElementwiseFusion,
    bool enableVectorizationPasses, std::string enableAMDAIEUkernels,
    PacketFlowStrategy packetFlowStrategy, bool enableCoalescingLoops,
    bool enableCollapsingUnitDims, OutliningStrategy enableFunctionOutlining,
    int outliningLoopInCallCount, bool insertLoopAroundCoreBlock,
    bool emitCtrlPkt, uint32_t coreStackSize, bool reprogramDmas,
    PoolCoreSplit poolCoreSplit, PoolColumnsPolicy poolColumnsPolicy,
    bool liftCoreConstants = false, bool vectorizeRequantization = false,
    bool vectorizeFloatEpilogues = false, bool dynamicBufferSelect = false);

/// Populates passes needed to lower the IR via a Pack-Peel based approach.
void addPackPeelBasedPassPipeline(OpPassManager &passManager,
                                  TilePassPipeline useTilePipeline,
                                  LowerToAIEPassPipeline useLowerToAIEPipeline);

/// Populates passes needed to lower the IR via a Pack-Peel based approach with
/// 4 levels of tiling.
void addPackPeel4LevelTilingBasedPassPipeline(
    OpPassManager &passManager, TilePassPipeline useTilePipeline,
    Operation *rootOp, LowerToAIEPassPipeline useLowerToAIEPipeline);

/// Populates passes needed to lower the IR via a Conv-Decompose based approach.
void addConvDecomposePassPipeline(OpPassManager &passManager,
                                  TilePassPipeline useTilePipeline);

/// Populates passes needed to lower the IR via a General-Copy based approach.
void addGeneralCopyPassPipeline(OpPassManager &passManager,
                                TilePassPipeline useTilePipeline,
                                Operation *rootOp);

/// Populates passes needed to lower a small-M (GEMV-like) matmul: pack-peel's
/// loop structure with copies in place of packs. Selected per dispatch by the
/// lowering strategy (see `kTilePipelineOverrideName`).
void addGemvPassPipeline(OpPassManager &passManager);

/// Populates passes needed to lower a 2-D max pooling with copies: block and
/// core forall levels over the output dims, the window kept inside the core
/// op. Selected per dispatch by the lowering strategy (`"pool"` override).
void addPoolPassPipeline(OpPassManager &passManager);

/// Populates passes needed to link HAL executables across AIE targets.
void buildAMDAIELinkingPassPipeline(OpPassManager &passManager);

/// Pass to convert logical objectFifo access operations to acquire/release
/// semaphore operations.
std::unique_ptr<Pass> createAMDAIEAccessToAcquireReleasePass();

/// Create a pass to convert logical objectFifo acquire/release ops to
/// `amdaie.use_lock`
std::unique_ptr<Pass> createAMDAIEAcquireReleaseToUseLockPass(
    AMDAIEAcquireReleaseToUseLockOptions options = {});

/// Create a pass to assign channels to connections.
std::unique_ptr<Pass> createAMDAIEAssignChannelsPass();

/// Create a pass to assign per-dispatch device affinities (contraction/conv ->
/// accelerators round-robin, everything else -> host) for heterogeneous
/// execution.
std::unique_ptr<Pass> createAMDAIEAssignDeviceAffinitiesPass(
    AMDAIEAssignDeviceAffinitiesOptions options = {});
std::unique_ptr<Pass> createAMDAIEResolveBufferOwnerPass();

/// Give each distinct NPU dispatch design its own column range.
std::unique_ptr<Pass> createAMDAIEPlanColumnsPass(
    AMDAIEPlanColumnsOptions options = {});

/// Move a dispatch's cores to the column range its design was given.
std::unique_ptr<Pass> createAMDAIEShiftColumnsPass();

/// Move the i64 constants marked amdaie.lift of each AIE core into its data
/// memory.
std::unique_ptr<Pass> createAMDAIELiftCoreConstantsPass();

/// Write the constants moved by AMDAIELiftCoreConstants from the npu
/// instructions.
std::unique_ptr<Pass> createAMDAIEWriteLiftedConstantsPass();

/// Expand arith float min/max ops into compare + select.
std::unique_ptr<Pass> createAMDAIEExpandFloatMinMaxPass();

/// Expand math.roundeven into integer operations on the float bits.
std::unique_ptr<Pass> createAMDAIEExpandRoundEvenPass();

/// Rewrite constant-scale float requantization tails as integer arithmetic.
std::unique_ptr<Pass> createAMDAIEIntegerRequantizationPass(
    AMDAIEIntegerRequantizationOptions options = {});

/// Vectorize elementwise contraction epilogues in core code.
std::unique_ptr<Pass> createAMDAIEVectorizeEpiloguesPass(
    AMDAIEVectorizeEpiloguesOptions options = {});

/// Replace transcendental math ops with polynomial approximations.
std::unique_ptr<Pass> createAMDAIEApproximateMathFunctionsPass();

std::unique_ptr<Pass> createAMDAIEFoldBiasIntoReductionPass(
    AMDAIEFoldBiasIntoReductionOptions options = {});

/// Keep the tensor inputs of an NPU contraction dispatch within the core
/// tile's input DMA channels by not fusing the epilogue op that exceeds them.
std::unique_ptr<Pass> createAMDAIELimitFusedInputsPass();

/// Pad the M dim of NPU contraction roots before dispatch region formation, so
/// the padding fuses into the producer's dispatch and the crop into the
/// consumers' (no host pad / crop dispatch).
std::unique_ptr<Pass> createAMDAIEPadRootContractionsPass(
    AMDAIEPadRootContractionsOptions options = {});

/// Create a pass that, before dispatch region formation, tags root-like ops
/// with their kind and (for the selected kinds) the NPU affinity.
std::unique_ptr<Pass> createAMDAIEAnnotateRootDevicesPass(
    AMDAIEAnnotateRootDevicesOptions options = {});

/// Create a pass that records per-argument input device IDs
/// (`amdaie.input_devices`) in the reflection of public entry points.
std::unique_ptr<Pass> createAMDAIEAnnotateInputDevicesPass();

/// Create a pass to pad the operands of NPU contraction dispatches up to the
/// target's pack-peel tile multiples (so divisibility holds inside the
/// dispatch), inserting the padding at the Flow dispatch boundary.
std::unique_ptr<Pass> createAMDAIEPadContractionDispatchesPass();

/// Create a preprocessing pass that rewrites NCHW max pooling as NHWC max
/// pooling wrapped in transposes (channels-last, matching the convs).
std::unique_ptr<Pass> createAMDAIEConvertPoolingToChannelsLastPass(
    AMDAIEConvertPoolingToChannelsLastOptions options = {});

/// Create a pass to pad NPU max pooling dispatches' OH at the Flow dispatch
/// boundary per the target's pool column policy.
std::unique_ptr<Pass> createAMDAIEPadPoolingDispatchesPass();

/// Create a pass to fold the constant bias of NPU contraction dispatches into
/// K at the Flow dispatch boundary, so they keep two inputs.
std::unique_ptr<Pass> createAMDAIEFoldBiasIntoContractionDispatchesPass();

/// Create a pass to assign types to `amdaie.connection` ops.
std::unique_ptr<Pass> createAMDAIEAssignConnectionTypesPass(
    AMDAIEAssignConnectionTypesOptions options = {});

/// Create a pass to assign a buffer depth to
/// `amdaie.logicalobjectfifo.from_memref` ops.
std::unique_ptr<Pass> createAMDAIEAssignLogicalObjectFifoDepthPass(
    AMDAIEAssignLogicalObjectFifoDepthOptions options = {});

/// Create a pass to assign BD ids to `amdaie.npu.dma_cpy_nd` operations.
std::unique_ptr<Pass> createAMDAIEAssignNpuDmaBdIdsPass();

/// Create a pass to assign BD ids to `amdaie.npu.dma_cpy_nd` operations for
/// L2/L1.
std::unique_ptr<Pass> createAMDAIEAssignBDIDsPass();

/// Create a pass to assign buffer addresses to DMA BD ops.
std::unique_ptr<Pass> createAMDAIEAssignBufferAddressPass(
    AMDAIEAssignBufferAddressOptions options = {});

/// Create a pass to assign packet ids to `amdaie.flow` operations.
std::unique_ptr<Pass> createAMDAIEAssignPacketIdsPass();

/// Create a pass to assign physical tile locations to logical objFifos.
std::unique_ptr<Pass> createAMDAIEAssignTilesPass();

/// Create a pass to do some rewrites that help bridging the path to AIR/AIE
/// lowering.
std::unique_ptr<Pass> createAMDAIEBridgeToAIRPass();

/// Pass to bufferize the targeted operation and materialize the result in a
/// new allocation.
std::unique_ptr<Pass> createAMDAIEBufferizeToAllocationPass(
    AMDAIEBufferizeToAllocationOptions options = {});

/// Create pass to canonicalize `amdaie.npu.dma_cpy_nd` operations.
std::unique_ptr<Pass> createAMDAIECanonicalizeNpuDmaCpyNdPass();

/// Create pass to canonicalize doubly strided operations.
std::unique_ptr<Pass> createAMDAIECanonicalizeDoublyStridedOpPass(
    AMDAIECanonicalizeDoublyStridedOpOptions options = {});

/// Create pass to create `amdaie.flow` ops for connections.
std::unique_ptr<Pass> createAMDAIEConnectionToFlowPass();

/// Pass to convert `scf.forall` to `scf.for` within `amdaie.controlcode`.
std::unique_ptr<Pass> createAMDAIEControlCodeForallToForPass();

/// Pass to unroll the loops within the control code regions.
std::unique_ptr<Pass> createAMDAIEControlCodeLoopUnrollPass();

/// Pass to convert control code HalfDmaCpyNd into NPU WriteBd, AddressPatch,
/// PushToQueue operations.
std::unique_ptr<Pass> createAMDAIEControlCodeLoweringPass(
    AMDAIEControlCodeLoweringOptions options = {});

/// Pass to convert control code into a transaction binary.
std::unique_ptr<Pass> createAMDAIEControlCodeToTransactionPass(
    AMDAIEControlCodeToTransactionOptions options = {});

/// Pass to convert `amdaie.npu.control_packet` to
/// `amdaie.npu.dma_cpy_nd` operations.
std::unique_ptr<Pass> createAMDAIEControlPacketToNpuDmaPass(
    AMDAIEControlPacketToNpuDmaOptions options = {});

/// Pass to convert `scf.forall` to `scf.for` within `aie.core`.
std::unique_ptr<Pass> createAMDAIEConvertCoreForallToForPass();

/// Pass to convert `aie.device`to a sequence of `amdaie.npu.control_packet`
/// ops.
std::unique_ptr<Pass> createAMDAIEConvertDeviceToControlPacketsPass(
    AMDAIEConvertDeviceToControlPacketsOptions options = {});

/// Pass to insert an infinite loop around each `amdaie.core`'s block.
std::unique_ptr<Pass> createAMDAIEInsertInfiniteLoopAroundCoreBlockPass(
    AMDAIEInsertInfiniteLoopAroundCoreBlockOptions options = {});

/// Pass to create a single AIE workgroup.
std::unique_ptr<Pass> createAMDAIECreateAIEWorkgroupPass(
    AMDAIECreateAIEWorkgroupOptions options = {});

/// Pass to create references to allocations in L1 memory space.
std::unique_ptr<Pass> createAMDAIECreateReferenceToAllocationPass();

/// Create a pass to vectorize operations.
std::unique_ptr<Pass> createAMDAIEVectorizationPass();

/// Create pass to invoke several cleanup and canonicalization patterns.
std::unique_ptr<Pass> createAMDAIECleanupPass();

/// Create pass to combine strided ops within the same block if access patterns
/// are compatible.
std::unique_ptr<Pass> createAMDAIECombineStridedOpsPass();

/// Create a pass decomposing iree_linalg_ext.pack and unpack ops to AIR
/// dialect.
std::unique_ptr<Pass> createAMDAIEDecomposeLinalgExtPackUnPackToAIRPass();

/// Create pass to unroll the scf.forall operations around `amdaie.core`
/// operations and distribute the logical objectFifos.
std::unique_ptr<Pass> createAMDAIEDistributeCoresAndObjectFifosPass();

/// Create pass to distribute/privatize/localize memory alloocations in L1
/// memory
std::unique_ptr<Pass> createAMDAIEDistributeL1AllocationsPass();

/// Create a pass to compose more complex DMA operations, e.g. by combining DMA
/// operations and/or subsuming loop iterations into the strided access
/// patterns.
std::unique_ptr<Pass> createAMDAIEDmaCompositionPass(
    AMDAIEDmaCompositionOptions options = {});

/// Create a pass for common sub-expression elimination for AMDAIE DMA ops.
std::unique_ptr<Pass> createAMDAIEDmaCSEPass();

/// Create a pass to subsume loop iterations into DMA operations' access
/// patterns.
std::unique_ptr<Pass> createAMDAIEDmaLoopSubsumptionPass(
    AMDAIEDmaLoopSubsumptionOptions options = {});

/// Create a pass to convert dma operations to circular dma operations.
std::unique_ptr<Pass> createAMDAIEDmaToCircularDmaPass();

/// Create a pass to flatten the logical objectFifos.
std::unique_ptr<Pass> createAMDAIEFlattenLogicalObjectFifoPass();

/// Create a pass for function outlining.
std::unique_ptr<Pass> createAMDAIELinalgFunctionOutliningPass(
    AMDAIELinalgFunctionOutliningOptions = {});

/// Create a pass to fuse the consumer op into the innermost last scf loop.
std::unique_ptr<Pass> createAMDAIEFuseConsumerIntoLoopPass(
    AMDAIEFuseConsumerIntoLoopOptions options = {});

/// Create a pass to fuse the linalg.fill into the forall loops.
std::unique_ptr<Pass> createAMDAIEFuseFillIntoForallPass();

/// Create a pass to resolve the slices of a constant pad after peeling.
std::unique_ptr<Pass> createAMDAIEResolvePadSlicesPass();

/// Create a pass to move a constant pad dispatch into the NPU dispatches that
/// read it.
std::unique_ptr<Pass> createAMDAIESinkPadIntoDispatchesPass();

/// Create pass to generate packet-flow routings for control packets entering or
/// leaving each tile.
std::unique_ptr<Pass> createAMDAIEGenerateControlOverlayPass(
    AMDAIEGenerateControlOverlayOptions options = {});

/// Hoist an affine.apply op on a scf.for op's induction variable.
std::unique_ptr<Pass> createAMDAIEHoistForLoopAffineApplyPass();

/// Create a pass to hoist logical objectFifo operations to the scope of its
/// operands.
std::unique_ptr<Pass> createAMDAIEHoistLogicalObjFifoPass();

/// Create pass to chain DMA BD IDs by updating next_bd operands.
std::unique_ptr<Pass> createAMDAIEInsertDmaBdChainPass();

/// Create a pass to generate out-of-order blocks for DMA S2MM channels.
std::unique_ptr<Pass> createAMDAIEInsertDmaOutOfOrderBlockPass();

/// Create a pass to transform linalg.generics into a form which benefits later
/// vectorization passes (to vector and aievec dialects).
std::unique_ptr<Pass> createAMDAIEInsertLoopsForVectorizationPass(
    AMDAIEInsertLoopsForVectorizationOptions options = {});

/// Create a pass to remove redundant DMA wait operations.
std::unique_ptr<Pass> createAMDAIEFoldDmaWaitsPass();

/// Create a pass to fuse the producer operations into the scf loops.
std::unique_ptr<Pass> createAMDAIEFuseProducerIntoLoopPass(
    AMDAIEFuseProducerIntoLoopOptions options = {});

/// Create a pass to insert copy operations on inputs and results of the
/// targeted operation.
std::unique_ptr<Pass> createAMDAIEInsertCopyOpsPass(
    AMDAIEInsertCopyOpsOptions options = {});

/// Create pass to insert `amdaie.core` operations inside the innermost
/// `scf.forall` operations selected for parallel execution.
std::unique_ptr<Pass> createAMDAIEInsertCoresPass(
    AMDAIEInsertCoresOptions = {});

/// Links AMDAIE HAL executables within the top-level program module.
std::unique_ptr<OperationPass<mlir::ModuleOp>>
createAMDAIELinkExecutablesPass();

/// Create a pass to localize logical objectfifos to local parallel loop scopes.
std::unique_ptr<Pass> createAMDAIELocalizeLogicalObjectFifoPass();

/// Create pass calling the dynamic pipeline for AMDAIE.
std::unique_ptr<InterfacePass<FunctionOpInterface>>
createAMDAIELowerExecutableTargetPass(
    AMDAIELowerExecutableTargetOptions options = {});

/// Create pass for adding lowering strategy configurations.
std::unique_ptr<OperationPass<ModuleOp>> createAMDAIELoweringStrategyPass(
    AMDAIELoweringStrategyOptions options = {});

/// Create pass to lower function arguments.
std::unique_ptr<Pass> createAMDAIELowerFuncArgsPass();

/// Create pass to lower from the AMDAIE dialect to the AIE/AIEX dialects.
void addAMDAIEToAIEPasses(OpPassManager &pm, bool reprogramDmas);
std::unique_ptr<Pass> createAMDAIELowerToAIEPass(
    AMDAIELowerToAIEOptions options = {});

/// Create pass to lower a sequence of operation(s) to a iree_codegen.ukernel.*
/// operation.
std::unique_ptr<Pass> createAMDAIELowerToUKernelsPass();

/// Create a pass to lower workgroup count region of entry point operations.
std::unique_ptr<Pass> createAMDAIELowerWorkgroupCountPass();

/// Create a pass to map scf.forall ops to blocks and cores.
std::unique_ptr<Pass> createAMDAIEMapForallToCoresPass(
    AMDAIEMapForallToCoresOptions options = {});

/// Create a pass to insert a temporary buffer and replace the `None` type
/// logical objectFifo access op usage.
std::unique_ptr<Pass> createAMDAIENoneAccessToTemporaryBufferPass();

/// Normalize the loop bounds of `scf.for` and `scf.forall`.
std::unique_ptr<Pass> createAMDAIENormalizeLoopBoundsPass();

/// Pass to convert control code DMA operations into HalfDmaCpyNd.
std::unique_ptr<Pass> createAMDAIENpuDmaToHalfDmaCpyNdPass();

/// Create a pass to bufferize logical objectFifos.
std::unique_ptr<Pass> createAMDAIEObjFifoBufferizationPass();

/// Create a pass to pack and transpose the linalg op.
std::unique_ptr<Pass> createAMDAIEPackAndTransposePass(
    AMDAIEPackAndTransposeOptions options = {});

/// Create pass to lower copy/pack/unpack ops to AMDAIE DMA ops operating on
/// logical objectFifos.
std::unique_ptr<Pass> createAMDAIEConvertToDmaPass(
    AMDAIEConvertToDmaOptions options = {});

/// Create a pass to pad MatmulOp.
std::unique_ptr<Pass> createAMDAIEPadPass(AMDAIEPadOptions options = {});

/// Create a pass to peel the first iteration out of the scf.for loop.
std::unique_ptr<Pass> createAMDAIEPeelForLoopPass(
    AMDAIEPeelForLoopOptions options = {});

/// Create a pass to remove memory space annotation from all types.
std::unique_ptr<Pass> createAMDAIERemoveMemorySpacePass();

/// Create a pass for function outlining.
std::unique_ptr<Pass> createAMDAIEReplicateCallsPass(
    AMDAIEReplicateCallsOptions = {});

/// Create a pass to sink all dependencies into `amdaie.core` operations.
std::unique_ptr<Pass> createAMDAIESinkIntoCorePass();

/// Create a pass to split control packet data into smaller chunks.
std::unique_ptr<Pass> createAMDAIESplitControlPacketDataPass();

/// Create a pass to split logicalobjectfifos for shimTile/memTile distribution.
std::unique_ptr<Pass> createAMDAIESplitLogicalObjFifosPass();

/// Create a pass to split logicalobjectfifos for connection reuse.
std::unique_ptr<Pass> createAMDAIESplitLogicalObjFifosForConnectionReusePass();

/// Create a pass to bufferize temporary alloc ops.
std::unique_ptr<Pass> createAMDAIETemporaryAllocBufferizationPass();

/// Create pass to tile TilingInterface operations.
std::unique_ptr<Pass> createAMDAIETilePass(AMDAIETileOptions options = {});

/// Create pass to tile and fuse TilingInterface operations.
std::unique_ptr<Pass> createAMDAIETileAndFusePass(
    AMDAIETileAndFuseOptions options = {});

/// Create pass to add the llvm.noalias attribute to function arguments
/// where it is safe to do so.
std::unique_ptr<Pass> createAMDAIEAddNoAliasFunctionArgumentsPass();

/// Create pass to propagate pack/unpack ops using upstream patterns.
std::unique_ptr<Pass> createAMDAIEPropagateDataLayoutPass();

/// Create pass to reset the alignment of LLVM load operations.
std::unique_ptr<Pass> createAMDAIELoadStoreAlignmentResetPass();

/// Create pass to remove the wrap-flag attribute from all llvm getelementptr
/// (GEP) operations.
std::unique_ptr<Pass> createAMDAIERemoveWrapFlagFromGepPass();

void registerAMDAIEPasses();

}  // namespace mlir::iree_compiler::AMDAIE

#endif  // IREE_AMD_AIE_TRANSFORMS_PASSES_H_
