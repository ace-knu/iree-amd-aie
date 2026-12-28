// Copyright 2023 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_AMD_AIE_TARGET_AIETARGET_H_
#define IREE_AMD_AIE_TARGET_AIETARGET_H_

#include <string>

#include "iree-amd-aie/Transforms/KernelDispatch.h"
#include "iree-amd-aie/aie_runtime/iree_aie_runtime.h"
#include "iree/compiler/Dialect/HAL/Target/TargetBackend.h"
#include "iree/compiler/Dialect/HAL/Target/TargetDevice.h"
#include "iree/compiler/Utils/OptionUtils.h"

namespace mlir::iree_compiler::AMDAIE {

struct AMDAIEOptions {
  std::string amdAieInstallDir;

  // Path to Peano installation directory.
  std::string peanoInstallDir;

  // Path to Vitis installation directory.
  std::string vitisInstallDir;

  // Dump system commands used during compilation
  bool showInvokedCommands{false};

  // Use the chess compiler. The default is to use peano.
  bool useChess{false};

  // Use the chess compiler for ukernel. The default is to use peano.
  bool useChessForUKernel{false};

  // Additional flags to run peano's opt with (if peano is the backend compiler
  // selected). These are mostly appended on the end of the default flags, but
  // some flags may replace existing flags if they conflict.
  std::string additionalPeanoOptFlags;

  // Print IR after all MLIR passes run in aie2xclbin (to stderr).
  bool aie2xclbinPrintIrAfterAll{false};

  // Print IR before all MLIR passes run in aie2xclbin (to stderr).
  bool aie2xclbinPrintIrBeforeAll{false};

  // Print IR at module scope in MLIR passes in aie2xclbin.
  bool aie2xclbinPrintIrModuleScope{false};

  // Print MLIR timing summary for the MLIR passes in aie2xclbin.
  bool aie2xclbinTiming{false};

  LowerToAIEPassPipeline useLowerToAIEPipeline{
      LowerToAIEPassPipeline::ObjectFifo};
  TilePassPipeline useTilePipeline{TilePassPipeline::PackPeelPipeline};
  bool enableVectorizationPasses{true};

  // Demote the inputs of contraction ops (matmul + convolution) from f32 to
  // bf16 during preprocessing; accumulation stays f32. npu4 (AIE2P) has no f32
  // vector path, so f32 conv aborts and f32 matmul only runs scalar; demoting
  // makes them run as bf16. Applied in preprocessing (before named ops are
  // generalized) because the upstream demote pass only matches named ops.
  // Note this is module-wide and runs before device placement, so in a
  // heterogeneous compile a contraction that ends up on the host is demoted
  // too. Harmless while every contraction is placed on the accelerator; revisit
  // if the placement rules change.
  bool demoteContractionInputsToBf16{false};
  // With the demotion above, whether convolutions are demoted too (matmuls
  // always are). Off keeps convolutions f32, which then stay on the host
  // under root placement (npu4 has no f32 matmul instruction). The demote
  // pass in the current IREE drops the strides and dilations of a demoted
  // convolution (fixed upstream in iree-org/iree 1d34a283f), so a strided
  // convolution (e.g. a ViT patch embedding) computes the wrong windows.
  bool demoteConvolutions{true};
  // Experiment (default empty = off): pins dispatches to devices by dispatch
  // number / name rules, e.g. "d2=npu;~matmul=gpu;*=cpu" or "@<file>". See the
  // `placement-map` option of AMDAIEAssignDeviceAffinities.
  std::string placementMap;
  // Root-based placement (default empty = off, the contraction/conv rule
  // above stays). Comma-separated root kinds (contraction, softmax, reduction,
  // other) that are placed on the NPU before dispatch region formation; every
  // dispatch whose root is not one of them goes to the host.
  std::string rootPlacement;
  // With rootPlacement: which non-root ops may be fused into an NPU root's
  // dispatch (none / elementwise). See AMDAIEAnnotateRootDevices.
  std::string rootPlacementNpuFusion{"none"};
  // With rootPlacement: fold the bias of an NPU contraction into K.
  // See AMDAIEFoldBiasIntoReduction.
  bool rootPlacementFoldBias{true};
  // Also fold a K merged from several dims, padded by a dispatch of its own.
  bool rootPlacementFoldBiasStandalonePad{false};
  bool rootPlacementFoldBiasInDispatch{false};
  int64_t rootPlacementFoldBiasInDispatchMinM{0};
  std::string rootPadAxes;
  bool rootPadReusePadded{false};
  bool rootPadReuseZeroPadded{false};
  int rootPadReuseLimit{-1};
  bool rootPadRemarks{false};
  bool enableCoalescingLoops{false};
  bool enableCollapsingUnitDims{false};
  OutliningStrategy enableFunctionOutlining{OutliningStrategy::Balanced};
  int callReplication{1};
  bool insertLoopAroundCoreBlock{false};
  // See AMDAIEPlanColumns and the merge in AIETargetBackend::
  // serializeExecutable.
  bool mergePdis{false};
  bool mergePdisWiden{false};
  std::string mergePdisWidths;
  bool mergePdisAuto{false};
  std::string mergePdisCostTable;
  bool liftCoreConstants{false};
  bool vectorizeRequantization{false};
  bool vectorizeFloatEpilogues{false};
  bool dynamicBufferSelect{false};
  bool matmulElementwiseFusion{false};
  // Bound to a single global flag, and this options struct is per plugin
  // session rather than per declared device, so every amd-aie device global in
  // a compile gets the same target_device / num_rows / num_cols. Declaring two
  // amd-aie devices of *different* models (say an npu4 and an npu1_4col in one
  // compile) is therefore not expressible today. A second NPU from another
  // vendor is fine -- that is a separate plugin with its own options struct --
  // so this only binds when two devices of this plugin need to differ.
  AMDAIEDevice AMDAIETargetDevice{AMDAIEDevice::npu1_4col};

  // Enable/Disable reprogramming of DMAs.
  bool reprogramDmas{false};

  // The number of rows for the compiler to target. '0' denotes 'all'.
 private:
  unsigned AMDAIENumRows{0};

 public:
  unsigned getNumRows(const AMDAIEDeviceModel &model) const {
    return AMDAIENumRows == 0 ? model.getNumCoreRows() : AMDAIENumRows;
  }

  // The number of rows for the compiler to target. '0' denotes 'all'.
 private:
  unsigned AMDAIENumCols{0};

 public:
  unsigned getNumCols(const AMDAIEDeviceModel &model) const {
    return AMDAIENumCols == 0 ? model.getNumCoreCols() : AMDAIENumCols;
  }

  std::string enableAMDAIEUkernels{"none"};
  // Let the Flow pad pass grow a GEMV's N (host pad + crop) to a multiple of
  // every core times 8 outputs (N=1000 -> 1024: 20 -> 32 cores). The padded
  // weight rows are zero.
  bool gemvPadN{true};
  // Per-core N tile cap of the GEMV tiling when N reaches every core (outputs
  // per core per block); 32 is the fc1 tile the pipeline was measured with.
  int64_t gemvN1{32};
  // Preprocessing: rewrite NCHW max pooling as NHWC (channels-last) pooling
  // wrapped in transposes, so pooling matches the NHWC convs and the transposes
  // around each pool cancel. Stage 0 of the NPU pooling work; default off.
  bool poolingChannelsLast{false};
  // Count 2-D max pooling as accelerator work in the Flow-phase device
  // placement, so it is placed round-robin on the accelerators like
  // contractions/convs (the NPU lowers it with the pool tile pipeline). See the
  // `accelerate-pooling` option of AMDAIEAssignDeviceAffinities. Default off.
  bool acceleratePooling{false};
  PacketFlowStrategy packetFlowStrategy{PacketFlowStrategy::None};

  // How the pool pipeline lays max pooling out on the core array (see
  // `PoolCoreSplit`). Only matters with `--iree-amdaie-accelerate-pooling`.
  PoolCoreSplit poolCoreSplit{PoolCoreSplit::SpatialChannel};
  // How many columns the pool pipeline uses for a pooling (and whether the
  // preprocessing pads OH to get there); see `PoolColumnsPolicy`.
  PoolColumnsPolicy poolColumnsPolicy{PoolColumnsPolicy::Max};
  bool enableCtrlPkt{false};

  enum class DeviceHAL { XRT, AMDXDNA };
  DeviceHAL deviceHal{DeviceHAL::AMDXDNA};

  // The default stack size for all cores is 1024 bytes.
  uint32_t coreStackSize{1024};

  void bindOptions(OptionsBinder &binder) {
    static llvm::cl::OptionCategory category("AMD AIE Options");

    binder.opt<std::string>(
        "iree-amd-aie-additional-peano-opt-flags", additionalPeanoOptFlags,
        llvm::cl::cat(category),
        llvm::cl::desc("Additional flags for peano's opt. Example: "
                       "\"-O3 --magic-flag\"."));

    binder.opt<std::string>(
        "iree-amd-aie-install-dir", amdAieInstallDir, llvm::cl::cat(category),
        llvm::cl::desc("Path to AMDAIE installation directory (typically the "
                       "IREE install directory)"));

    binder.opt<std::string>(
        "iree-amd-aie-peano-install-dir", peanoInstallDir,
        llvm::cl::cat(category),
        llvm::cl::desc("Path to Peano installation directory"));

    binder.opt<bool>(
        "aie2xclbin-print-ir-after-all", aie2xclbinPrintIrAfterAll,
        llvm::cl::cat(category),
        llvm::cl::desc(
            "If true, print the IR after all MLIR passes run in aie2xclbin"));

    binder.opt<bool>(
        "aie2xclbin-print-ir-before-all", aie2xclbinPrintIrBeforeAll,
        llvm::cl::cat(category),
        llvm::cl::desc(
            "If true, print the IR before all MLIR passes run in aie2xclbin"));

    binder.opt<bool>(
        "aie2xclbin-print-ir-module-scope", aie2xclbinPrintIrModuleScope,
        llvm::cl::cat(category),
        llvm::cl::desc(
            "If true, when printing the IR do so at the module scope"));

    binder.opt<bool>(
        "aie2xclbin-timing", aie2xclbinTiming, llvm::cl::cat(category),
        llvm::cl::desc("If true, print MLIR timing summary for the MLIR passes "
                       "in aie2xclbin"));

    binder.opt<bool>(
        "iree-amd-aie-show-invoked-commands", showInvokedCommands,
        llvm::cl::cat(category),
        llvm::cl::desc("Show commands invoked during binary generation"));

    binder.opt<std::string>(
        "iree-amd-aie-vitis-install-dir", vitisInstallDir,
        llvm::cl::cat(category),
        llvm::cl::desc("Path to aietools in Vitis installation"));

    binder.opt<bool>("iree-amd-aie-enable-chess", useChess,
                     llvm::cl::cat(category),
                     llvm::cl::desc("Use the legacy chess compiler"));

    binder.opt<bool>(
        "iree-amdaie-demote-contraction-inputs-to-bf16",
        demoteContractionInputsToBf16, llvm::cl::cat(category),
        llvm::cl::desc(
            "Demote the inputs of contraction ops (matmul + convolution) from "
            "f32 to bf16 during preprocessing (accumulation stays f32). Needed "
            "to run f32 models on npu4, which has no f32 vector path."));

    binder.opt<bool>(
        "iree-amdaie-demote-convolutions", demoteConvolutions,
        llvm::cl::cat(category),
        llvm::cl::desc(
            "With --iree-amdaie-demote-contraction-inputs-to-bf16, demote "
            "convolutions too (default). Off demotes matmuls only and keeps "
            "convolutions f32 (the current IREE demote pass drops a "
            "convolution's strides and dilations)."));

    binder.opt<std::string>(
        "iree-amdaie-placement-map", placementMap, llvm::cl::cat(category),
        llvm::cl::desc(
            "Experiment: in the Flow-phase device placement, pin dispatches by "
            "rules '<selector>=<device>' separated by ';' (or '@<file>', one "
            "rule per line, '#' comments); the first matching rule wins. "
            "Selectors: dN, dN-dM, dA,dB (dispatch number from the executable "
            "name '_dispatch_N'), ~substr (executable/export name), *. "
            "Devices: npu, gpu, cpu (first amd-aie / vulkan-spirv / llvm-cpu "
            "device) or @<device global>. Unmatched dispatches are placed as "
            "before. Prints the placement to stderr. Empty = off."));

    binder.opt<std::string>(
        "iree-amdaie-root-placement", rootPlacement, llvm::cl::cat(category),
        llvm::cl::desc(
            "Root-based device placement: comma-separated dispatch root kinds "
            "(contraction, softmax, reduction, other) to place on the NPU. "
            "Roots are tagged right before dispatch region formation; the "
            "Flow-phase placement then follows the tags and puts "
            "every other dispatch on the host. Empty = off (contraction/conv "
            "dispatches go to the accelerators)."));

    binder.opt<std::string>(
        "iree-amdaie-root-placement-npu-fusion", rootPlacementNpuFusion,
        llvm::cl::cat(category),
        llvm::cl::desc(
            "With --iree-amdaie-root-placement: which non-root ops may be "
            "fused into an NPU root's dispatch. none (default: the dispatch "
            "is the root alone, what amd-aie codegen supports for "
            "contractions today), elementwise (every all-parallel "
            "linalg.generic) or cheap-elementwise (those without a "
            "transcendental math op such as erf or exp, which the NPU runs "
            "as scalar code). Dispatches rooted on the host fuse as usual. "
            "Replaces --iree-dispatch-creation-no-fuse-into-contraction-conv-"
            "roots, which also stops host dispatches from fusing."));

    binder.opt<bool>(
        "iree-amdaie-root-placement-fold-bias", rootPlacementFoldBias,
        llvm::cl::cat(category),
        llvm::cl::desc(
            "With --iree-amdaie-root-placement: fold the per-output bias of an "
            "NPU contraction whose epilogue joins its dispatch into the "
            "reduction (K) dimension, so the dispatch reads two tensors "
            "(K-fold). For int8 this drops the requantize/dequantize round "
            "trip before the bias add. See AMDAIEFoldBiasIntoReduction."));

    binder.opt<bool>(
        "iree-amdaie-root-placement-fold-bias-standalone-pad",
        rootPlacementFoldBiasStandalonePad, llvm::cl::cat(category),
        llvm::cl::desc(
            "With --iree-amdaie-root-placement-fold-bias: also fold when K is "
            "several dims merged by a collapse_shape (an im2col convolution), "
            "padding the activation with a host dispatch of its own. Off by "
            "default: that copy costs more than the fold saves."));

    binder.opt<bool>(
        "iree-amdaie-root-placement-fold-bias-in-dispatch",
        rootPlacementFoldBiasInDispatch, llvm::cl::cat(category),
        llvm::cl::desc(
            "With --iree-amdaie-root-placement-fold-bias: pad the activation "
            "inside the NPU contraction dispatch (the padded K tile is filled "
            "on the core) instead of in the producer's dispatch or a dispatch "
            "of its own. Needs K to be a multiple of the reduction tile."));

    binder.opt<int64_t>(
        "iree-amdaie-root-placement-fold-bias-in-dispatch-min-m",
        rootPlacementFoldBiasInDispatchMinM, llvm::cl::cat(category),
        llvm::cl::desc("Experiment: in-dispatch K-fold only when M is at "
                       "least this."));

    binder.opt<std::string>(
        "iree-amdaie-root-pad-axes", rootPadAxes, llvm::cl::cat(category),
        llvm::cl::desc(
            "With --iree-amdaie-root-placement: the dims (a subset of \"mnk\") "
            "of an NPU contraction padded to the tile multiples before "
            "dispatch region formation (AMDAIEPadRootContractions), with the "
            "result cropped back to its logical shape; a root that needs "
            "another dim padded is left to the Flow pad pass. Empty: off."));
    binder.opt<bool>(
        "iree-amdaie-root-pad-reuse-padded", rootPadReusePadded,
        llvm::cl::cat(category),
        llvm::cl::desc("With --iree-amdaie-root-pad-axes: read the padded "
                       "tensor a crop comes from instead of copying the crop "
                       "into a new padded tensor, for an operand grown along "
                       "M / N only."));
    binder.opt<bool>(
        "iree-amdaie-root-pad-reuse-zero-padded", rootPadReuseZeroPadded,
        llvm::cl::cat(category),
        llvm::cl::desc("With --iree-amdaie-root-pad-axes: read the padded "
                       "tensor a crop comes from when its padded part is "
                       "provably zero, instead of copying the crop into a "
                       "new zero-filled tensor."));
    binder.opt<int>(
        "iree-amdaie-root-pad-reuse-limit", rootPadReuseLimit,
        llvm::cl::cat(category),
        llvm::cl::desc("Experiment: reuse at most this many padded tensors "
                       "(-1: no limit)."));
    binder.opt<bool>(
        "iree-amdaie-root-pad-remarks", rootPadRemarks,
        llvm::cl::cat(category),
        llvm::cl::desc("With --iree-amdaie-root-pad-axes: a remark per "
                       "misaligned NPU contraction on how it was padded or "
                       "why it was left to the Flow pad pass."));

    binder.opt<bool>(
        "iree-amd-aie-enable-chess-for-ukernel", useChessForUKernel,
        llvm::cl::cat(category),
        llvm::cl::desc("Use the chess compiler for compiling ukernels"));

    binder.opt<std::string>(
        "iree-amdaie-enable-ukernels", enableAMDAIEUkernels,
        llvm::cl::cat(category),
        llvm::cl::desc("Enables microkernels in the amdaie backend. May be "
                       "`none`, `all`, or a comma-separated list of specific "
                       "unprefixed microkernels to enable, e.g. `matmul`."));

    binder.opt<bool>(
        "iree-amdaie-gemv-pad-n", gemvPadN, llvm::cl::cat(category),
        llvm::cl::desc("Pad a GEMV's N on the host (Flow pad pass, with a "
                       "crop) to a multiple of every core times 8 outputs so "
                       "the GEMV pipeline uses every core. Default true."));

    binder.opt<int64_t>(
        "iree-amdaie-gemv-n1", gemvN1, llvm::cl::cat(category),
        llvm::cl::desc("Per-core N tile cap of the GEMV tiling: when N "
                       "reaches every core, the per-core tile is the largest "
                       "divisor <= this that fits the L1 budget. Default 32."));

    binder.opt<bool>(
        "iree-amdaie-accelerate-pooling", acceleratePooling,
        llvm::cl::cat(category),
        llvm::cl::desc("In the Flow-phase device placement, count 2-D max "
                       "pooling as accelerator work: it is placed round-robin "
                       "on the accelerators like contractions/convs (the NPU "
                       "lowers it with the copy-based pool tile pipeline). "
                       "Default false (pooling stays on the host)."));

    binder.opt<bool>(
        "iree-amdaie-pooling-channels-last", poolingChannelsLast,
        llvm::cl::cat(category),
        llvm::cl::desc("Rewrite NCHW max pooling as NHWC (channels-last) "
                       "pooling in preprocessing, matching the channels-last "
                       "convs so the transposes around each pool cancel. "
                       "Default false."));

    /// Command line option for selecting the lowering pipeline to use to
    /// generate AIE DMA configurations, core code and control code.
    binder.opt<LowerToAIEPassPipeline>(
        "iree-amdaie-lower-to-aie-pipeline", useLowerToAIEPipeline,
        llvm::cl::cat(category),
        llvm::cl::desc("Pick the lowering pipeline to use"),
        llvm::cl::values(
            clEnumValN(LowerToAIEPassPipeline::AIR, "air",
                       "Use the IREE lowering through AIR"),
            clEnumValN(LowerToAIEPassPipeline::ObjectFifo, "objectFifo",
                       "Use the IREE lowering to objectFifos")));

    /// Command line option for selecting the lowering pipeline to use tiling
    /// computations and packing data.
    binder.opt<TilePassPipeline>(
        "iree-amdaie-tile-pipeline", useTilePipeline, llvm::cl::cat(category),
        llvm::cl::desc("Pick the lowering pipeline to use"),
        llvm::cl::values(
            clEnumValN(TilePassPipeline::PackPeelPipeline, "pack-peel",
                       "Use the pack-peel based lowering strategy for "
                       "matmul-like ops"),
            clEnumValN(TilePassPipeline::PackPeel4LevelTilingPipeline,
                       "pack-peel-4-level-tiling",
                       "Use the pack-peel based lowering strategy with 4 "
                       "levels of tiling for "
                       "matmul-like ops"),
            clEnumValN(TilePassPipeline::ConvDecomposePipeline,
                       "conv-decompose",
                       "Use the conv-decompose based lowering strategy for "
                       "convolution interface ops"),
            clEnumValN(TilePassPipeline::GeneralCopyPipeline, "general-copy",
                       "Use the copy based lowering strategy for elementwise "
                       "or reduction ops")));

    binder.opt<bool>(
        "iree-amdaie-enable-vectorization-passes", enableVectorizationPasses,
        llvm::cl::cat(category),
        llvm::cl::desc(
            "Some pipelines (see iree-amdaie-tile-pipeline) may include "
            "vectorization passes. This option enables or disables "
            "these vectorization passes. It is intended for development "
            "purposes only."));

    binder.opt<bool>(
        "iree-amdaie-enable-coalescing-loops", enableCoalescingLoops,
        llvm::cl::cat(category),
        llvm::cl::desc(
            "Pass insert-loops-for-vectorization may disable/enable loop "
            "coalescing depending on this pass flag. It is intended for "
            "development purposes only."));

    binder.opt<bool>(
        "iree-amdaie-enable-collapsing-unit-dims", enableCollapsingUnitDims,
        llvm::cl::cat(category),
        llvm::cl::desc(
            "Pass insert-loops-for-vectorization may disable/enable collapsing "
            "unit dims of a tensor/memref depending on this pass flag. It is "
            "intended for development purposes only."));

    binder.opt<OutliningStrategy>(
        "iree-amdaie-enable-function-outlining", enableFunctionOutlining,
        llvm::cl::cat(category),
        llvm::cl::desc("Flag to enable/disable linalg-function-outlining pass."
                       "It is intended for development purposes only."),
        llvm::cl::values(clEnumValN(OutliningStrategy::None, "none",
                                    "No linalg ops will be outlined."),
                         clEnumValN(OutliningStrategy::All, "all",
                                    "All linalg ops will be outlined."),
                         clEnumValN(OutliningStrategy::Balanced, "balanced",
                                    "Will outline some ops, to try to achieve "
                                    "a good balance between "
                                    "performance and program size.")));

    binder.opt<int>(
        "iree-amdaie-call-replication", callReplication,
        llvm::cl::cat(category),
        llvm::cl::desc(
            "The number of calls to outlined function. n!=1 will result "
            "in numerical errors. Useful for benchmarking data movement "
            "(n=0) and core performance (n>>1). For development purposes "
            "only."));

    binder.opt<bool>(
        "iree-amdaie-enable-infinite-loop-around-core-block",
        insertLoopAroundCoreBlock, llvm::cl::cat(category),
        llvm::cl::desc("Flag to enable/disable insertion of loops around the "
                       "core blocks. Typically only used for granular "
                       "peformance measurement purposes."));

    binder.opt<bool>(
        "iree-amdaie-merge-pdis", mergePdis, llvm::cl::cat(category),
        llvm::cl::desc(
            "Place each distinct NPU dispatch design in its own column range "
            "and serialize the designs that fit side by side as one PDI, so "
            "the runtime (with --amdxdna_context_reuse) keeps one hardware "
            "context and never reloads the array between them. Needs "
            "--iree-amdaie-enable-infinite-loop-around-core-block and "
            "designs narrower than the array (--iree-amdaie-num-cols)."));

    binder.opt<bool>(
        "iree-amdaie-merge-pdis-widen", mergePdisWiden,
        llvm::cl::cat(category),
        llvm::cl::desc(
            "With --iree-amdaie-merge-pdis: columns the designs leave free go "
            "to the design with the most contraction work per column, "
            "doubling its width while it fits."));

    binder.opt<std::string>(
        "iree-amdaie-merge-pdis-widths", mergePdisWidths,
        llvm::cl::cat(category),
        llvm::cl::desc(
            "Experiment, with --iree-amdaie-merge-pdis: comma-separated column "
            "count per NPU design in order of first dispatch. The designs fill "
            "the array in that order; one that does not fit starts a new PDI "
            "group at column 0. Overrides --iree-amdaie-merge-pdis-widen."));

    binder.opt<bool>(
        "iree-amdaie-merge-pdis-auto", mergePdisAuto, llvm::cl::cat(category),
        llvm::cl::desc(
            "With --iree-amdaie-merge-pdis: choose each design's columns and "
            "the PDI groups with the cost function (docs/2026-11-16_npu_fixed_"
            "cost_and_cost_function.md). Overrides -widen."));

    binder.opt<std::string>(
        "iree-amdaie-cost-table", mergePdisCostTable, llvm::cl::cat(category),
        llvm::cl::desc(
            "Comma-separated JSON files of measured steady dispatch times "
            "(arrays of {m, k, n, \"1\", \"2\", \"4\", \"8\"} in ms) used by "
            "--iree-amdaie-merge-pdis-auto before its roofline estimate."));

    binder.opt<bool>(
        "iree-amdaie-vectorize-requantization", vectorizeRequantization,
        llvm::cl::cat(category),
        llvm::cl::desc(
            "Vectorize the int8 requantization epilogue of contractions (16 "
            "lanes: int32 x int16 multiply, then shift, round half to even "
            "and saturate) instead of leaving it a scalar loop."));

    binder.opt<bool>(
        "iree-amdaie-vectorize-float-epilogues", vectorizeFloatEpilogues,
        llvm::cl::cat(category),
        llvm::cl::desc(
            "Vectorize f32 multiply/add/subtract epilogues of contractions "
            "(e.g. an attention scale; with a final truncf to bf16) instead of "
            "leaving them a scalar loop with a soft-float call per op."));

    binder.opt<bool>(
        "iree-amdaie-dynamic-buffer-select", dynamicBufferSelect,
        llvm::cl::cat(category),
        llvm::cl::desc(
            "Pick the ping/pong buffer of a core's double-buffered objFifos at "
            "run time from a counter, instead of unrolling the core loops by "
            "the objFifo depths. Keeps one copy of the core code."));

    binder.opt<bool>(
        "iree-amdaie-lift-core-constants", liftCoreConstants,
        llvm::cl::cat(category),
        llvm::cl::desc(
            "Move the per-layer int8 requantization multipliers and shifts of "
            "each core into its data memory, written by each "
            "dispatch's npu instructions, so that dispatches differing only in "
            "them share core code and PDI bytes. With --iree-amdaie-merge-pdis, "
            "such dispatches also count as one design."));

    binder.opt<bool>(
        "iree-amdaie-matmul-elementwise-fusion", matmulElementwiseFusion,
        llvm::cl::cat(category),
        llvm::cl::desc(
            "This option enables/disables special passes in MLIR-AIR "
            "for matmul-elementwise fusion. It is currently added for "
            "development purpose and should be removed in the future."));

    binder.opt<bool>(
        "iree-amdaie-reprogram-dmas", reprogramDmas, llvm::cl::cat(category),
        llvm::cl::desc(
            "Flag used to enable/disable reprogramming of DMAs. "
            "By default it'll be disabled, so we would have circular "
            "DMAs for L2/L1 cache."));

    /// Command line option for selecting the target AIE device.
    binder.opt<AMDAIEDevice>(
        "iree-amdaie-target-device", AMDAIETargetDevice,
        llvm::cl::cat(category),
        llvm::cl::desc("Sets the target device architecture."),
        llvm::cl::values(
            clEnumValN(AMDAIEDevice::xcvc1902, "xcvc1902",
                       "The xcvc1902 device"),
            clEnumValN(AMDAIEDevice::xcve2302, "xcve2302",
                       "The xcve2302 device"),
            clEnumValN(AMDAIEDevice::xcve2802, "xcve2802",
                       "The xcve2802 device"),
            clEnumValN(AMDAIEDevice::npu1, "npu1", "Default Phoenix NPU"),
            clEnumValN(AMDAIEDevice::npu1_1col, "npu1_1col",
                       "Phoenix NPU with a single column"),
            clEnumValN(AMDAIEDevice::npu1_2col, "npu1_2col",
                       "Phoenix NPU with two columns"),
            clEnumValN(AMDAIEDevice::npu1_3col, "npu1_3col",
                       "Phoenix NPU with three columns"),
            clEnumValN(AMDAIEDevice::npu1_4col, "npu1_4col",
                       "Phoenix NPU with four columns"),
            clEnumValN(AMDAIEDevice::npu4, "npu4",
                       "Strix B0 NPU with 8 columns and 6 rows")));

    binder.opt<unsigned>(
        "iree-amdaie-num-rows", AMDAIENumRows, llvm::cl::cat(category),
        llvm::cl::desc(
            "Number of rows used in an AIE core array. The compiler will "
            "choose a tiling strategy that uses no more than this number of "
            "rows. However, some workloads (like convolution) currently ignore "
            "this flag, and use a hardcoded number of rows."));

    binder.opt<unsigned>(
        "iree-amdaie-num-cols", AMDAIENumCols, llvm::cl::cat(category),
        llvm::cl::desc(
            "Number of columns used in an AIE core array. The compiler will "
            "choose a tiling strategy that uses no more than this number of "
            "columns. However, some workloads (like convolution) currently "
            "ignore this flag, and use a hardcoded number of cols."));

    binder.opt<PoolCoreSplit>(
        "iree-amdaie-pool-core-split", poolCoreSplit, llvm::cl::cat(category),
        llvm::cl::desc("How the pool pipeline spreads a max pooling over the "
                       "core array (with --iree-amdaie-accelerate-pooling)"),
        llvm::cl::values(
            clEnumValN(PoolCoreSplit::SpatialChannel, "spatial-channel",
                       "Columns take the leading spatial output dim (as many "
                       "as --iree-amdaie-pool-columns-policy gives), rows "
                       "take the channel dim."),
            clEnumValN(PoolCoreSplit::Search, "search",
                       "Search one distributed output dim, ranked by core "
                       "count, channel tile and L1 bytes.")));
    binder.opt<PoolColumnsPolicy>(
        "iree-amdaie-pool-columns-policy", poolColumnsPolicy,
        llvm::cl::cat(category),
        llvm::cl::desc("How many array columns a max pooling is spread over "
                       "(with --iree-amdaie-accelerate-pooling)"),
        llvm::cl::values(
            clEnumValN(PoolColumnsPolicy::Odd, "odd",
                       "OH's odd factor (7 for VGG-16), never pads OH."),
            clEnumValN(PoolColumnsPolicy::Cost, "cost",
                       "The divisor of OH (padded when cheaper) that "
                       "minimises the per-column cost model."),
            clEnumValN(PoolColumnsPolicy::Full, "full",
                       "All columns; OH is padded on the host to a multiple "
                       "of the column count."),
            clEnumValN(PoolColumnsPolicy::Max, "max",
                       "OH's largest divisor that fits the array (all "
                       "columns when OH divides by the column count); "
                       "never pads OH. The default.")));
    binder.opt<PacketFlowStrategy>(
        "iree-amdaie-packet-flow-strategy", packetFlowStrategy,
        llvm::cl::cat(category),
        llvm::cl::desc("Enable packet routing data movements"),
        llvm::cl::values(clEnumValN(PacketFlowStrategy::None, "none",
                                    "No packet flow will be used."),
                         clEnumValN(PacketFlowStrategy::Auto, "auto",
                                    "Congestion-aware packet flow assignment."),
                         clEnumValN(PacketFlowStrategy::Inputs, "inputs",
                                    "Use packet mode on all input flows."),
                         clEnumValN(PacketFlowStrategy::Outputs, "outputs",
                                    "Use packet mode on all output flows."),
                         clEnumValN(PacketFlowStrategy::All, "all",
                                    "Use packet mode on all flows.")));

    binder.opt<DeviceHAL>(
        "iree-amdaie-device-hal", deviceHal, llvm::cl::cat(category),
        llvm::cl::desc("Sets the target device HAL."),
        llvm::cl::values(
            clEnumValN(DeviceHAL::XRT, "xrt", "xrt device HAL"),
            clEnumValN(DeviceHAL::AMDXDNA, "amdxdna", "amdxdna device HAL")));

    binder.opt<bool>(
        "iree-amdaie-enable-control-packet", enableCtrlPkt,
        llvm::cl::cat(category),
        llvm::cl::desc(
            "Enable conversion of `aie.device` "
            "operations into control packets for fast reconfiguration."));

    binder.opt<unsigned>(
        "iree-amdaie-stack-size", coreStackSize, llvm::cl::cat(category),
        llvm::cl::desc("The stack size to be used for the AIE cores."));
  }
};

// Creates the default AIE target.
std::shared_ptr<IREE::HAL::TargetDevice> createTarget(
    const AMDAIEOptions &options);

// Creates the default AIE backend.
std::shared_ptr<IREE::HAL::TargetBackend> createBackend(
    const AMDAIEOptions &options);

}  // namespace mlir::iree_compiler::AMDAIE

#endif  // IREE_AMD_AIE_TARGET_AIETARGET_H_
