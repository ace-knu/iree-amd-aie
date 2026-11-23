// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-amdaie-split-epilogue-results-dispatches)' %s | FileCheck %s

// A conv activation read in f32 and in bf16 (a ResNet block input feeding
// both branches): the epilogue yields relu(conv + bias) and its truncf. The
// dispatch keeps the f32 result (bias add and ReLU stay), its bf16 binding is
// gone, and a host dispatch truncates the f32 result. The caller is a new
// one-result dispatch.

// CHECK-DAG:   #[[$ID:map[0-9]*]] = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK-DAG:   #[[$BIAS:map[0-9]*]] = affine_map<(d0, d1, d2) -> (d2)>
// CHECK-LABEL: func.func @conv
// CHECK-SAME:    (%{{.+}}: !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x10x8xbf16>>, %{{.+}}: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x3x3x8xbf16>>, %[[OUT:.+]]: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xf32>>)
// CHECK:         %[[CONV:.+]] = linalg.generic
// CHECK:         %[[EPI:.+]] = linalg.generic {indexing_maps = [#[[$ID]], #[[$BIAS]], #[[$ID]]], {{.*}} ins(%[[CONV]], %{{.+}} : tensor<4x8x16xf32>, tensor<16xf32>) outs(%{{.+}} : tensor<4x8x16xf32>)
// CHECK:           arith.addf
// CHECK-NEXT:      arith.cmpf
// CHECK-NEXT:      %[[R:.+]] = arith.select
// CHECK-NEXT:      linalg.yield %[[R]] : f32
// CHECK:         iree_tensor_ext.dispatch.tensor.store %[[EPI]], %[[OUT]]
// CHECK-NOT:     iree_tensor_ext.dispatch.tensor.store
// CHECK:       flow.executable private @results_executable_0
// CHECK:         func.func @results_dispatch_0(%{{.+}}: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x8x16xf32>>, %{{.+}}: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xbf16>>)
// CHECK:           linalg.generic {indexing_maps = [#[[$ID]], #[[$ID]]]
// CHECK-NEXT:      ^bb0(%[[X:.+]]: f32, %{{.+}}: bf16):
// CHECK-NEXT:        %[[T:.+]] = arith.truncf %[[X]] : f32 to bf16
// CHECK-NEXT:        linalg.yield %[[T]] : bf16
// CHECK-LABEL: util.func public @main
// CHECK:         %[[D:.+]] = flow.dispatch @dispatch_0::@conv(%arg0, %arg1) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<6x10x8xbf16>, tensor<16x3x3x8xbf16>) -> tensor<4x8x16xf32>
// CHECK:         %[[H:.+]] = flow.dispatch @results_executable_0::@results_dispatch_0(%[[D]]) {stream.affinity = #hal.device.affinity<@cpu>} : (tensor<4x8x16xf32>) -> tensor<4x8x16xbf16>
// CHECK:         util.return %[[D]], %[[H]]
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {native_conv = true, num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "all"}>]> : !hal.device
  util.global private @cpu = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>]> : !hal.device
  flow.executable private @dispatch_0 {
    flow.executable.export public @conv workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @conv(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x10x8xbf16>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x3x3x8xbf16>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xbf16>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %bias = arith.constant dense<1.000000e+00> : tensor<16xf32>
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0], sizes = [6, 10, 8], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x10x8xbf16>> -> tensor<6x10x8xbf16>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [16, 3, 3, 8], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x3x3x8xbf16>> -> tensor<16x3x3x8xbf16>
        %2 = tensor.empty() : tensor<4x8x16xbf16>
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
        %6:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%5, %bias : tensor<4x8x16xf32>, tensor<16xf32>) outs(%3, %2 : tensor<4x8x16xf32>, tensor<4x8x16xbf16>) {
        ^bb0(%in: f32, %in_1: f32, %out: f32, %out_2: bf16):
          %7 = arith.addf %in, %in_1 : f32
          %8 = arith.cmpf ugt, %7, %cst : f32
          %9 = arith.select %8, %7, %cst : f32
          %10 = arith.truncf %9 : f32 to bf16
          linalg.yield %9, %10 : f32, bf16
        } -> (tensor<4x8x16xf32>, tensor<4x8x16xbf16>)
        iree_tensor_ext.dispatch.tensor.store %6#0, %arg2, offsets = [0, 0, 0], sizes = [4, 8, 16], strides = [1, 1, 1] : tensor<4x8x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %6#1, %arg3, offsets = [0, 0, 0], sizes = [4, 8, 16], strides = [1, 1, 1] : tensor<4x8x16xbf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xbf16>>
        return
      }
    }
  }
  util.func public @main(%arg0: tensor<6x10x8xbf16>, %arg1: tensor<16x3x3x8xbf16>) -> (tensor<4x8x16xf32>, tensor<4x8x16xbf16>) {
    %0:2 = flow.dispatch @dispatch_0::@conv(%arg0, %arg1) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<6x10x8xbf16>, tensor<16x3x3x8xbf16>) -> (tensor<4x8x16xf32>, tensor<4x8x16xbf16>)
    util.return %0#0, %0#1 : tensor<4x8x16xf32>, tensor<4x8x16xbf16>
  }
}

// -----

// Neither result is computed from the other alone (the bf16 one truncates
// the raw conv, the f32 one adds the bias): left as it is.

// CHECK-LABEL: func.func @conv
// CHECK-SAME:    !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xbf16>>
// CHECK-NOT:   results_executable
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {native_conv = true, num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "all"}>]> : !hal.device
  util.global private @cpu = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>]> : !hal.device
  flow.executable private @dispatch_0 {
    flow.executable.export public @conv workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @conv(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x10x8xbf16>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x3x3x8xbf16>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xbf16>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %bias = arith.constant dense<1.000000e+00> : tensor<16xf32>
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0], sizes = [6, 10, 8], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x10x8xbf16>> -> tensor<6x10x8xbf16>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [16, 3, 3, 8], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x3x3x8xbf16>> -> tensor<16x3x3x8xbf16>
        %2 = tensor.empty() : tensor<4x8x16xbf16>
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
        %6:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%5, %bias : tensor<4x8x16xf32>, tensor<16xf32>) outs(%3, %2 : tensor<4x8x16xf32>, tensor<4x8x16xbf16>) {
        ^bb0(%in: f32, %in_1: f32, %out: f32, %out_2: bf16):
          %7 = arith.addf %in, %in_1 : f32
          %8 = arith.truncf %in : f32 to bf16
          linalg.yield %7, %8 : f32, bf16
        } -> (tensor<4x8x16xf32>, tensor<4x8x16xbf16>)
        iree_tensor_ext.dispatch.tensor.store %6#0, %arg2, offsets = [0, 0, 0], sizes = [4, 8, 16], strides = [1, 1, 1] : tensor<4x8x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %6#1, %arg3, offsets = [0, 0, 0], sizes = [4, 8, 16], strides = [1, 1, 1] : tensor<4x8x16xbf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xbf16>>
        return
      }
    }
  }
  util.func public @main(%arg0: tensor<6x10x8xbf16>, %arg1: tensor<16x3x3x8xbf16>) -> (tensor<4x8x16xf32>, tensor<4x8x16xbf16>) {
    %0:2 = flow.dispatch @dispatch_0::@conv(%arg0, %arg1) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<6x10x8xbf16>, tensor<16x3x3x8xbf16>) -> (tensor<4x8x16xf32>, tensor<4x8x16xbf16>)
    util.return %0#0, %0#1 : tensor<4x8x16xf32>, tensor<4x8x16xbf16>
  }
}
