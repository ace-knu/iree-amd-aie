// Copyright 2023 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "aie/AIEDialect.h"
#include "aie/AIEXDialect.h"
#include "aie/Passes.h"
#include "aievec/AIEVecDialect.h"
#include "aievec/Passes.h"
#include "air/Dialect/AIR/AIRDialect.h"
#include "air/Passes.h"
#include "iree-amd-aie/IR/AMDAIEDialect.h"
#include "iree-amd-aie/Target/AIETarget.h"
#include "iree-amd-aie/Transforms/Passes.h"
#include "iree/compiler/Dialect/HAL/Target/TargetRegistry.h"
#include "iree/compiler/GlobalOptimization/Passes.h"
#include "iree/compiler/PluginAPI/Client.h"

namespace mlir::iree_compiler {
namespace {

namespace {
#define GEN_PASS_REGISTRATION
#include "aie/Passes.h.inc"
}  // namespace

struct AMDAIESession
    : public PluginSession<AMDAIESession, AMDAIE::AMDAIEOptions,
                           PluginActivationPolicy::DefaultActivated> {
  static void registerPasses() {
    AMDAIE::registerAMDAIEPasses();
    registerAMDAIEAssignBufferAddresses();
    AMDAIE::registerAMDAIEAssignBufferDescriptorIDs();
    registerAMDAIECoreToStandard();
    AMDAIE::registerAMDAIELocalizeLocks();
    AMDAIE::registerAMDAIENormalizeAddressSpaces();
    registerAMDAIERouteFlowsWithPathfinder();
    AMDAIE::registerAMDAIEDmaToNpu();
    AMDAIE::registerAMDAIEIncrementRepeatCount();
    AMDAIE::registerAIRConversionPasses();
    AMDAIE::registerAIRTransformPasses();
    aievec::registerConvertAIEVecToLLVMPass();
    aievec::registerAlignTransferReadsPass();
    aievec::registerCanonicalizeVectorForAIEVecPass();
    aievec::registerLowerVectorToAIEVecPass();
  }

  void onRegisterDialects(DialectRegistry &registry) override {
    registry.insert<AMDAIE::AMDAIEDialect, xilinx::AIE::AIEDialect,
                    aievec::AIEVecDialect, xilinx::AIEX::AIEXDialect,
                    xilinx::air::airDialect>();
  }

  void extendPreprocessingPassPipeline(OpPassManager &passManager) override {
    // Demote contraction (matmul + conv) inputs f32 -> bf16 before the named
    // ops are generalized (the upstream demote pass only matches named ops).
    // npu4 has no f32 vector path, so this is required to run f32 models.
    if (options.demoteContractionInputsToBf16) {
      passManager.addPass(GlobalOptimization::createDemoteContractionInputsPass(
          GlobalOptimization::DemoteType::BF16,
          GlobalOptimization::DemoteOperation::All));
    }
    // Move NCHW max pooling to NHWC so it matches the channels-last convs
    // (the upstream channels-last pass skips pooling); the transposes this
    // inserts cancel against the conv-side ones downstream.
    // When pooling runs on the NPU (`acceleratePooling`), the pool pipeline
    // splits C over the array rows, so C is padded up to a multiple of the row
    // count here (channels are independent under max, the extra ones are
    // sliced off the result), and an overlapping window is pre-split over the
    // columns. A host pool only changes layout.
    if (options.poolingChannelsLast) {
      AMDAIE::AMDAIEConvertPoolingToChannelsLastOptions poolOptions;
      if (options.acceleratePooling) {
        AMDAIE::AMDAIEDeviceModel deviceModel =
            AMDAIE::getDeviceModel(options.AMDAIETargetDevice);
        poolOptions.channelMultiple = options.getNumRows(deviceModel);
        poolOptions.haloSplitColumns = options.getNumCols(deviceModel);
      }
      poolOptions.columnsPolicy = options.poolColumnsPolicy;
      passManager.addPass(
          AMDAIE::createAMDAIEConvertPoolingToChannelsLastPass(poolOptions));
    }
    // Inject the device topology now, while both device globals still exist
    // (an unused CPU device global would otherwise be DCE'd before the Flow
    // phase). The topology's symbol references keep the CPU device global
    // alive through SymbolDCE. No dispatches exist yet, so no affinity is set
    // here. Requires a host device; the topology is injected only when two or
    // more devices are used.
    passManager.addPass(AMDAIE::createAMDAIEAssignDeviceAffinitiesPass());
  }

  void extendStreamTransformPassPipeline(OpPassManager &passManager) override {
    // Resolve optimal<[...]> buffer owners from stream.topology (replaces the
    // runtime "amdxdna" rule). No-op without a topology or on ties.
    passManager.addPass(AMDAIE::createAMDAIEResolveBufferOwnerPass());
    // Record per-argument input devices (amdaie.input_devices reflection) from
    // the now-final stream.tensor.import affinities, so tooling can place
    // inputs without --input_device. Attribute-only; no-op without topology.
    passManager.addPass(AMDAIE::createAMDAIEAnnotateInputDevicesPass());
  }

  void extendFlowTransformPassPipeline(OpPassManager &passManager) override {
    // Heterogeneous placement: pin contraction/conv dispatches to the
    // accelerators (round-robin) and everything else (transposes, casts) to the
    // host. Requires a host device.
    // --iree-amdaie-placement-map (experiment, default empty) pins dispatches
    // by number/name rules. --iree-amdaie-accelerate-pooling adds max pooling
    // to the accelerator work.
    AMDAIE::AMDAIEAssignDeviceAffinitiesOptions placementOptions;
    placementOptions.placementMap = options.placementMap;
    placementOptions.acceleratePooling = options.acceleratePooling;
    passManager.addPass(
        AMDAIE::createAMDAIEAssignDeviceAffinitiesPass(placementOptions));
    // An NPU contraction or conv dispatch whose epilogue has several results
    // (an activation read in two element types: f32 and its bf16 truncf, as a
    // ResNet block input feeding both branches) stores the one the others are
    // computed from, and host dispatches compute the others, since the NPU
    // pipelines write one output. No-op without such a dispatch.
    passManager.addPass(
        AMDAIE::createAMDAIESplitEpilogueResultsDispatchesPass());
    // An NPU contraction or conv dispatch whose result IREE stores transposed
    // (the channels-last conv's NHWC -> NCHW fused into its epilogue, when the
    // conv's result is the graph's) stores its own layout instead, and a host
    // dispatch transposes it, so the passes below and the NPU pipelines see an
    // epilogue with identity maps. No-op without such a dispatch.
    passManager.addPass(
        AMDAIE::createAMDAIESplitOutputTransposeDispatchesPass());
    // An NPU contraction or conv dispatch whose epilogue also reads a second
    // full-size tensor (a residual add, `Conv -> Add(skip) -> Relu`) keeps the
    // part of its epilogue before the add (the bias add, for the fold below)
    // and a host dispatch does the add and what follows it, since the NPU
    // pipelines take an epilogue of the accumulator alone. No-op without such
    // a dispatch.
    passManager.addPass(AMDAIE::createAMDAIESplitResidualDispatchesPass());
    // A 1-D vector-matrix product on the NPU (a conv with a 1x1 output whose
    // window covers its input, unit dims folded by IREE) gets its unit M dim
    // back, so it is the [1, K] x [N, K] matmul the GEMV pipeline takes (and
    // the bias fold below sees). No-op without such a dispatch.
    passManager.addPass(AMDAIE::createAMDAIEExpandVecmatDispatchesPass());
    // Rewrite the conv of native conv dispatches (`native_conv`) into the form
    // the native conv pipeline takes: unit window loops IREE folded away (1xK,
    // Kx1, 1x1 convs) put back, the filter relaid out to FHWC (the HWCF of the
    // channels-last preprocessing, or an OIHW filter that is not a constant).
    // No-op without such a dispatch.
    passManager.addPass(AMDAIE::createAMDAIENormalizeConvDispatchesPass());
    // Fold a constant bias fused into an NPU contraction dispatch into K, so
    // the dispatch keeps two inputs (then padded like any other K below).
    // No-op without such a dispatch.
    passManager.addPass(
        AMDAIE::createAMDAIEFoldBiasIntoContractionDispatchesPass());
    // Spread native conv dispatches (`native_conv`) over the array columns:
    // their output rows are split into chunks with a host gather of the input
    // rows each chunk reads (merged with the fold's ones-channel pad), the
    // filter constant becomes FHWC, and the chunked output is read back as
    // rows. No-op without such a dispatch.
    passManager.addPass(AMDAIE::createAMDAIEChunkConvDispatchesPass());
    // With affinity known per-dispatch, pad NPU contraction operands up to the
    // target's pack-peel tile multiples so divisibility holds inside the
    // dispatch. No-op for dispatches already divisible / not on amd-aie.
    passManager.addPass(AMDAIE::createAMDAIEPadContractionDispatchesPass());
    // Likewise pad NPU max pooling dispatches' OH up to what the target's pool
    // column policy asks for (`full`: a multiple of the column count), so the
    // pool pipeline can spread OH over every column. Done here, not in the
    // preprocessing, because the dispatch's init fill is already inside the
    // dispatch and just grows in place (a fill created before dispatch
    // formation gets hoisted out as a splat the pool pipeline cannot take).
    passManager.addPass(AMDAIE::createAMDAIEPadPoolingDispatchesPass());
  }

  void populateHALTargetDevices(IREE::HAL::TargetDeviceList &targets) override {
    // #hal.device.target<"xrt", ...
    targets.add("xrt", [=] {
      options.deviceHal = AMDAIE::AMDAIEOptions::DeviceHAL::XRT;
      return AMDAIE::createTarget(options);
    });
    // #hal.device.target<"amdxdna", ...
    targets.add("amdxdna", [=] {
      options.deviceHal = AMDAIE::AMDAIEOptions::DeviceHAL::AMDXDNA;
      return AMDAIE::createTarget(options);
    });
  }

  void populateHALTargetBackends(
      IREE::HAL::TargetBackendList &targets) override {
    targets.add("amd-aie", [=]() { return AMDAIE::createBackend(options); });
  }
};

}  // namespace
}  // namespace mlir::iree_compiler

IREE_DEFINE_COMPILER_OPTION_FLAGS(::mlir::iree_compiler::AMDAIE::AMDAIEOptions);

extern "C" bool iree_register_compiler_plugin_amd_aie(
    mlir::iree_compiler::PluginRegistrar *registrar) {
  registrar->registerPlugin<::mlir::iree_compiler::AMDAIESession>("amd_aie");
  return true;
}
