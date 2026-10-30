// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-amdaie-limit-fused-inputs)' %s | FileCheck %s

// An npu4 core tile has two input DMA channels. The contraction reads two
// tensors; its requantization reads nothing more and stays fusable on the
// NPU; the next op reads a residual, a third tensor, so it loses its NPU
// fusion mark (it becomes a dispatch of its own). A splat constant is not
// counted.

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#npu = #hal.device.affinity<@npu>
// CHECK-LABEL: util.func public @residual_over_limit
//       CHECK:   %[[MM:.+]] = linalg.matmul
//       CHECK:   %[[Q:.+]] = linalg.generic {{.*}}ins(%[[MM]], %{{.+}} : tensor<64x64xi32>, tensor<64x64xi32>)
//  CHECK-SAME:       dispatch_creation.fusable_devices = [#hal.device.affinity<@npu>]
//       CHECK:   linalg.generic {{.*}}ins(%[[Q]], %{{.+}} : tensor<64x64xf32>, tensor<64x64xf32>)
//   CHECK-NOT:       dispatch_creation.fusable_devices
//       CHECK:   util.return
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "none"}>]> : !hal.device
  util.func public @residual_over_limit(%x: tensor<64x64xi8>, %w: tensor<64x64xi8>, %r: tensor<64x64xf32>) -> tensor<64x64xf32> {
    %c0 = arith.constant 0 : i32
    %splat = arith.constant dense<3> : tensor<64x64xi32>
    %e = tensor.empty() : tensor<64x64xi32>
    %f = linalg.fill ins(%c0 : i32) outs(%e : tensor<64x64xi32>) -> tensor<64x64xi32>
    %mm = linalg.matmul {dispatch_creation.root_device = #npu} ins(%x, %w : tensor<64x64xi8>, tensor<64x64xi8>) outs(%f : tensor<64x64xi32>) -> tensor<64x64xi32>
    %ef = tensor.empty() : tensor<64x64xf32>
    %q = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]} ins(%mm, %splat : tensor<64x64xi32>, tensor<64x64xi32>) outs(%ef : tensor<64x64xf32>) attrs = {dispatch_creation.fusable_devices = [#npu]} {
    ^bb0(%in: i32, %s: i32, %out: f32):
      %0 = arith.addi %in, %s : i32
      %1 = arith.sitofp %0 : i32 to f32
      linalg.yield %1 : f32
    } -> tensor<64x64xf32>
    %y = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]} ins(%q, %r : tensor<64x64xf32>, tensor<64x64xf32>) outs(%ef : tensor<64x64xf32>) attrs = {dispatch_creation.fusable_devices = [#npu]} {
    ^bb0(%in: f32, %res: f32, %out: f32):
      %0 = arith.addf %in, %res : f32
      linalg.yield %0 : f32
    } -> tensor<64x64xf32>
    util.return %y : tensor<64x64xf32>
  }
}

// -----

// A contraction whose epilogue reads only the accumulator keeps it fusable.

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#npu = #hal.device.affinity<@npu>
// CHECK-LABEL: util.func public @within_limit
//       CHECK:   linalg.generic
//  CHECK-SAME:       dispatch_creation.fusable_devices = [#hal.device.affinity<@npu>]
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "none"}>]> : !hal.device
  util.func public @within_limit(%x: tensor<64x64xi8>, %w: tensor<64x64xi8>) -> tensor<64x64xi8> {
    %c0 = arith.constant 0 : i32
    %e = tensor.empty() : tensor<64x64xi32>
    %f = linalg.fill ins(%c0 : i32) outs(%e : tensor<64x64xi32>) -> tensor<64x64xi32>
    %mm = linalg.matmul {dispatch_creation.root_device = #npu} ins(%x, %w : tensor<64x64xi8>, tensor<64x64xi8>) outs(%f : tensor<64x64xi32>) -> tensor<64x64xi32>
    %e8 = tensor.empty() : tensor<64x64xi8>
    %q = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]} ins(%mm : tensor<64x64xi32>) outs(%e8 : tensor<64x64xi8>) attrs = {dispatch_creation.fusable_devices = [#npu]} {
    ^bb0(%in: i32, %out: i8):
      %0 = arith.trunci %in : i32 to i8
      linalg.yield %0 : i8
    } -> tensor<64x64xi8>
    util.return %q : tensor<64x64xi8>
  }
}
