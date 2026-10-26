// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-amdaie-assign-device-affinities{use-root-annotations=true})' %s | FileCheck %s

// use-root-annotations: a dispatch goes where the dispatch_creation.root_device inside
// it says, not by the contraction rule. Here the matmul root was not tagged
// (its kind was not selected), so it goes to the host, while the tagged
// reduction goes to the NPU.

module {
  util.global private @cpu = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>]> : !hal.device
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "none"}>]> : !hal.device
  flow.executable private @dispatch_0 {
    flow.executable.export public @reduce workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @reduce(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x768xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [32, 768], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x768xf32>> -> tensor<32x768xf32>
        %1 = tensor.empty() : tensor<32xf32>
        %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<32xf32>) -> tensor<32xf32>
        %3 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%0 : tensor<32x768xf32>) outs(%2 : tensor<32xf32>) attrs = {amdaie.root = "reduction", dispatch_creation.root_device = #hal.device.affinity<@npu>} {
        ^bb0(%in: f32, %out: f32):
          %4 = arith.addf %in, %out : f32
          linalg.yield %4 : f32
        } -> tensor<32xf32>
        iree_tensor_ext.dispatch.tensor.store %3, %arg1, offsets = [0], sizes = [32], strides = [1] : tensor<32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32xf32>>
        return
      }
    }
  }
  flow.executable private @dispatch_1 {
    flow.executable.export public @matmul workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @matmul(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x128xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x128xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x128xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [128, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x128xf32>> -> tensor<128x128xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [128, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x128xf32>> -> tensor<128x128xf32>
        %2 = tensor.empty() : tensor<128x128xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<128x128xf32>) -> tensor<128x128xf32>
        %4 = linalg.matmul {amdaie.root = "contraction"} ins(%0, %1 : tensor<128x128xf32>, tensor<128x128xf32>) outs(%3 : tensor<128x128xf32>) -> tensor<128x128xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0], sizes = [128, 128], strides = [1, 1] : tensor<128x128xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x128xf32>>
        return
      }
    }
  }
  util.func public @roots(%arg0: tensor<32x768xf32>, %arg1: tensor<128x128xf32>) -> (tensor<32xf32>, tensor<128x128xf32>) {
    // CHECK: flow.dispatch @dispatch_0::@reduce
    // CHECK-SAME: {stream.affinity = #hal.device.affinity<@npu>}
    %0 = flow.dispatch @dispatch_0::@reduce(%arg0) : (tensor<32x768xf32>) -> tensor<32xf32>
    // CHECK: flow.dispatch @dispatch_1::@matmul
    // CHECK-SAME: {stream.affinity = #hal.device.affinity<@cpu>}
    %1 = flow.dispatch @dispatch_1::@matmul(%arg1, %arg1) : (tensor<128x128xf32>, tensor<128x128xf32>) -> tensor<128x128xf32>
    util.return %0, %1 : tensor<32xf32>, tensor<128x128xf32>
  }
}
