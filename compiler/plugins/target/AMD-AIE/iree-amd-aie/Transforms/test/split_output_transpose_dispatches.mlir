// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-amdaie-split-output-transpose-dispatches)' %s | FileCheck %s

// A channels-last conv whose result is the graph's: IREE fused the NHWC ->
// NCHW transpose into the consumer that adds the bias and applies the ReLU.
// The consumer keeps the conv's [OH, OW, OC] order (identity output map, the
// bias read by its own channel dim), the dispatch stores [OH, OW, OC], and a
// host dispatch lays it out as [OC, OH, OW].

// CHECK-DAG:   #[[$ID:map[0-9]*]] = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK-DAG:   #[[$BIAS:map[0-9]*]] = affine_map<(d0, d1, d2) -> (d2)>
// CHECK-DAG:   #[[$SRC:map[0-9]*]] = affine_map<(d0, d1, d2) -> (d1, d2, d0)>
// CHECK-LABEL: func.func @conv
// CHECK-SAME:    %{{.+}}: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xf32>>
// CHECK:         %[[CONV:.+]] = linalg.generic
// CHECK:         %[[EMPTY:.+]] = tensor.empty() : tensor<4x8x16xf32>
// CHECK:         %[[EPI:.+]] = linalg.generic {indexing_maps = [#[[$ID]], #[[$BIAS]], #[[$ID]]], iterator_types = ["parallel", "parallel", "parallel"]} ins(%[[CONV]], %{{.+}} : tensor<4x8x16xf32>, tensor<16xf32>) outs(%[[EMPTY]] : tensor<4x8x16xf32>)
// CHECK:           arith.addf
// CHECK:           arith.select
// CHECK:         iree_tensor_ext.dispatch.tensor.store %[[EPI]], %{{.+}}, offsets = [0, 0, 0], sizes = [4, 8, 16], strides = [1, 1, 1] : tensor<4x8x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xf32>>
// CHECK:       flow.executable private @relayout_executable_0
// CHECK:         linalg.generic {indexing_maps = [#[[$SRC]], #[[$ID]]], {{.*}} ins(%{{.+}} : tensor<4x8x16xf32>) outs(%{{.+}} : tensor<16x4x8xf32>)
// CHECK-LABEL: util.func public @main
// CHECK:         %[[R:.+]] = flow.dispatch @dispatch_0::@conv(%arg0, %arg1) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<6x10x8xbf16>, tensor<16x3x3x8xbf16>) -> tensor<4x8x16xf32>
// CHECK:         %[[T:.+]] = flow.dispatch @relayout_executable_0::@relayout_dispatch_0(%[[R]]) {stream.affinity = #hal.device.affinity<@cpu>} : (tensor<4x8x16xf32>) -> tensor<16x4x8xf32>
// CHECK:         util.return %[[T]] : tensor<16x4x8xf32>
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {native_conv = true, num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "all"}>]> : !hal.device
  util.global private @cpu = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>]> : !hal.device
  flow.executable private @dispatch_0 {
    flow.executable.export public @conv workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @conv(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x10x8xbf16>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x3x3x8xbf16>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x8xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %bias = arith.constant dense<1.000000e+00> : tensor<16xf32>
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0], sizes = [6, 10, 8], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x10x8xbf16>> -> tensor<6x10x8xbf16>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [16, 3, 3, 8], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x3x3x8xbf16>> -> tensor<16x3x3x8xbf16>
        %2 = tensor.empty() : tensor<16x4x8xf32>
        %3 = tensor.empty() : tensor<4x8x16xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<4x8x16xf32>) -> tensor<4x8x16xf32>
        %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0 + d3, d1 + d4, d5)>, affine_map<(d0, d1, d2, d3, d4, d5) -> (d2, d3, d4, d5)>, affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%0, %1 : tensor<6x10x8xbf16>, tensor<16x3x3x8xbf16>) outs(%4 : tensor<4x8x16xf32>) {
        ^bb0(%in: bf16, %in_1: bf16, %out: f32):
          %7 = arith.extf %in : bf16 to f32
          %8 = arith.extf %in_1 : bf16 to f32
          %9 = arith.mulf %7, %8 : f32
          %10 = arith.addf %out, %9 : f32
          linalg.yield %10 : f32
        } -> tensor<4x8x16xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d2, d0, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%5, %bias : tensor<4x8x16xf32>, tensor<16xf32>) outs(%2 : tensor<16x4x8xf32>) {
        ^bb0(%in: f32, %in_1: f32, %out: f32):
          %7 = arith.addf %in, %in_1 : f32
          %8 = arith.cmpf ugt, %7, %cst : f32
          %9 = arith.select %8, %7, %cst : f32
          linalg.yield %9 : f32
        } -> tensor<16x4x8xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %arg2, offsets = [0, 0, 0], sizes = [16, 4, 8], strides = [1, 1, 1] : tensor<16x4x8xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x8xf32>>
        return
      }
    }
  }
  util.func public @main(%arg0: tensor<6x10x8xbf16>, %arg1: tensor<16x3x3x8xbf16>) -> tensor<16x4x8xf32> {
    %0 = flow.dispatch @dispatch_0::@conv(%arg0, %arg1) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<6x10x8xbf16>, tensor<16x3x3x8xbf16>) -> tensor<16x4x8xf32>
    util.return %0 : tensor<16x4x8xf32>
  }
}

// -----

// A 1x1 conv IREE runs as a matmul, its result transposed [M, N] -> [N, M]
// by the consumer: the dispatch stores [M, N] and the host transposes it.

// CHECK-DAG:   #[[$ID2:map[0-9]*]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-LABEL: func.func @matmul
// CHECK-SAME:    %{{.+}}: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x16xf32>>
// CHECK:         linalg.generic {indexing_maps = [#[[$ID2]], #[[$ID2]]]{{.*}} outs(%{{.+}} : tensor<32x16xf32>)
// CHECK:           arith.maximumf
// CHECK:         sizes = [32, 16]
// CHECK-LABEL: util.func public @main
// CHECK:         %[[R:.+]] = flow.dispatch @dispatch_0::@matmul{{.*}} -> tensor<32x16xf32>
// CHECK:         flow.dispatch @relayout_executable_0::@relayout_dispatch_0(%[[R]]) {{.*}} : (tensor<32x16xf32>) -> tensor<16x32xf32>
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "all"}>]> : !hal.device
  util.global private @cpu = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>]> : !hal.device
  flow.executable private @dispatch_0 {
    flow.executable.export public @matmul workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @matmul(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xbf16>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xbf16>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x32xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [32, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xbf16>> -> tensor<32x64xbf16>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [16, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xbf16>> -> tensor<16x64xbf16>
        %2 = tensor.empty() : tensor<16x32xf32>
        %3 = tensor.empty() : tensor<32x16xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<32x16xf32>) -> tensor<32x16xf32>
        %5 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%0, %1 : tensor<32x64xbf16>, tensor<16x64xbf16>) outs(%4 : tensor<32x16xf32>) -> tensor<32x16xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%5 : tensor<32x16xf32>) outs(%2 : tensor<16x32xf32>) {
        ^bb0(%in: f32, %out: f32):
          %7 = arith.maximumf %in, %cst : f32
          linalg.yield %7 : f32
        } -> tensor<16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %arg2, offsets = [0, 0], sizes = [16, 32], strides = [1, 1] : tensor<16x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x32xf32>>
        return
      }
    }
  }
  util.func public @main(%arg0: tensor<32x64xbf16>, %arg1: tensor<16x64xbf16>) -> tensor<16x32xf32> {
    %0 = flow.dispatch @dispatch_0::@matmul(%arg0, %arg1) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<32x64xbf16>, tensor<16x64xbf16>) -> tensor<16x32xf32>
    util.return %0 : tensor<16x32xf32>
  }
}

// -----

// The consumer already writes the matmul's layout (a plain ReLU): nothing
// changes, and no relayout dispatch is added.

// CHECK-LABEL: func.func @plain
// CHECK-SAME:    %{{.+}}: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x16xf32>>
// CHECK-NOT:   relayout_executable
// CHECK-LABEL: util.func public @main
// CHECK:         %[[R:.+]] = flow.dispatch @dispatch_0::@plain
// CHECK-NEXT:    util.return %[[R]]
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "all"}>]> : !hal.device
  util.global private @cpu = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>]> : !hal.device
  flow.executable private @dispatch_0 {
    flow.executable.export public @plain workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @plain(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xbf16>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xbf16>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x16xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [32, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xbf16>> -> tensor<32x64xbf16>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [16, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xbf16>> -> tensor<16x64xbf16>
        %3 = tensor.empty() : tensor<32x16xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<32x16xf32>) -> tensor<32x16xf32>
        %5 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%0, %1 : tensor<32x64xbf16>, tensor<16x64xbf16>) outs(%4 : tensor<32x16xf32>) -> tensor<32x16xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%5 : tensor<32x16xf32>) outs(%3 : tensor<32x16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %7 = arith.maximumf %in, %cst : f32
          linalg.yield %7 : f32
        } -> tensor<32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %arg2, offsets = [0, 0], sizes = [32, 16], strides = [1, 1] : tensor<32x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x16xf32>>
        return
      }
    }
  }
  util.func public @main(%arg0: tensor<32x64xbf16>, %arg1: tensor<16x64xbf16>) -> tensor<32x16xf32> {
    %0 = flow.dispatch @dispatch_0::@plain(%arg0, %arg1) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<32x64xbf16>, tensor<16x64xbf16>) -> tensor<32x16xf32>
    util.return %0 : tensor<32x16xf32>
  }
}
