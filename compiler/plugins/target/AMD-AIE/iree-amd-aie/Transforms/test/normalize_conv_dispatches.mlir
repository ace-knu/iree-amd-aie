// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-amdaie-normalize-conv-dispatches)' %s | FileCheck %s

// A 1x3 conv whose unit kh loop IREE folded away: the input reads row `oh` and
// the constant filter is [KW, IC, OC]. The conv gets its kh loop back (size
// 1) and the filter becomes an FHWC [OC, 1, KW, IC] constant.

// CHECK-DAG:   #[[$IN:.+]] = affine_map<(d0, d1, d2, d3, d4, d5) -> (d0 + d3, d1 + d4, d5)>
// CHECK-DAG:   #[[$FHWC:.+]] = affine_map<(d0, d1, d2, d3, d4, d5) -> (d2, d3, d4, d5)>
// CHECK-DAG:   #[[$OUT:.+]] = affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2)>
// CHECK-LABEL: util.global private @__relaid_constant_0
// CHECK-SAME:    dense<{{\[\[\[}}[1.000000e+00], [3.000000e+00], [5.000000e+00]]], {{\[\[}}[2.000000e+00], [4.000000e+00], [6.000000e+00]]]]> : tensor<2x1x3x1xbf16>
// CHECK-NOT:   util.global private @weight
// CHECK-LABEL: func.func @conv_1x3
// CHECK-SAME:    %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x1x3x1xbf16>>
// CHECK:         linalg.generic {indexing_maps = [#[[$IN]], #[[$FHWC]], #[[$OUT]]]
// CHECK-SAME:      iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]
// CHECK-SAME:      ins(%{{.+}}, %{{.+}} : tensor<4x4x1xbf16>, tensor<2x1x3x1xbf16>)
// CHECK:           arith.mulf
// CHECK-LABEL: util.func public @main
// CHECK:         %[[W:.+]] = util.global.load immutable @__relaid_constant_0 : tensor<2x1x3x1xbf16>
// CHECK:         flow.dispatch @dispatch_0::@conv_1x3(%arg0, %[[W]])
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {native_conv = true, num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "none"}>]> : !hal.device
  util.global private @cpu = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>]> : !hal.device
  util.global private @weight {stream.affinity.default = #hal.device.affinity<@cpu>} = dense<[[[1.0, 2.0]], [[3.0, 4.0]], [[5.0, 6.0]]]> : tensor<3x1x2xbf16>
  flow.executable private @dispatch_0 {
    flow.executable.export public @conv_1x3 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @conv_1x3(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x4x1xbf16>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x1x2xbf16>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x2x2xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0], sizes = [4, 4, 1], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x4x1xbf16>> -> tensor<4x4x1xbf16>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0], sizes = [3, 1, 2], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x1x2xbf16>> -> tensor<3x1x2xbf16>
        %2 = tensor.empty() : tensor<4x2x2xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<4x2x2xf32>) -> tensor<4x2x2xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1 + d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d3, d4, d2)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction"]} ins(%0, %1 : tensor<4x4x1xbf16>, tensor<3x1x2xbf16>) outs(%3 : tensor<4x2x2xf32>) {
        ^bb0(%in: bf16, %in_0: bf16, %out: f32):
          %5 = arith.extf %in : bf16 to f32
          %6 = arith.extf %in_0 : bf16 to f32
          %7 = arith.mulf %5, %6 : f32
          %8 = arith.addf %out, %7 : f32
          linalg.yield %8 : f32
        } -> tensor<4x2x2xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0, 0], sizes = [4, 2, 2], strides = [1, 1, 1] : tensor<4x2x2xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x2x2xf32>>
        return
      }
    }
  }
  util.func public @main(%arg0: tensor<4x4x1xbf16>) -> tensor<4x2x2xf32> {
    %w = util.global.load immutable @weight : tensor<3x1x2xbf16>
    %0 = flow.dispatch @dispatch_0::@conv_1x3(%arg0, %w) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<4x4x1xbf16>, tensor<3x1x2xbf16>) -> tensor<4x2x2xf32>
    util.return %0 : tensor<4x2x2xf32>
  }
}

// -----

// A 3x3 conv whose filter is not a constant and kept ONNX's OIHW order
// (oc, ic, kh, kw): a host dispatch relays it out to FHWC at run time, reading
// it through (oc, kh, kw, ic) -> (oc, ic, kh, kw).

// CHECK-DAG:   #[[$FHWC:.+]] = affine_map<(d0, d1, d2, d3, d4, d5) -> (d2, d3, d4, d5)>
// CHECK-DAG:   #[[$OIHW:.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d3, d1, d2)>
// CHECK-DAG:   #[[$ID:.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
// CHECK-LABEL: func.func @conv_oihw
// CHECK-SAME:    %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x3x3x4xbf16>>
// CHECK:         linalg.generic {indexing_maps = [#{{[a-z0-9]+}}, #[[$FHWC]], #{{[a-z0-9]+}}]
// CHECK-SAME:      ins(%{{.+}}, %{{.+}} : tensor<6x6x4xbf16>, tensor<2x3x3x4xbf16>)
// CHECK-LABEL: func.func @relayout_dispatch_0
// CHECK-SAME:    %arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x4x3x3xbf16>>
// CHECK-SAME:    %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2x3x3x4xbf16>>
// CHECK:         linalg.generic {indexing_maps = [#[[$OIHW]], #[[$ID]]]
// CHECK-LABEL: util.func public @main
// CHECK:         %[[W:.+]] = flow.dispatch @relayout_executable_0::@relayout_dispatch_0(%arg1) {stream.affinity = #hal.device.affinity<@cpu>} : (tensor<2x4x3x3xbf16>) -> tensor<2x3x3x4xbf16>
// CHECK:         flow.dispatch @dispatch_0::@conv_oihw(%arg0, %[[W]]) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<6x6x4xbf16>, tensor<2x3x3x4xbf16>)
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {native_conv = true, num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "none"}>]> : !hal.device
  util.global private @cpu = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>]> : !hal.device
  flow.executable private @dispatch_0 {
    flow.executable.export public @conv_oihw workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @conv_oihw(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x6x4xbf16>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x4x3x3xbf16>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x4x2xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0], sizes = [6, 6, 4], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x6x4xbf16>> -> tensor<6x6x4xbf16>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [2, 4, 3, 3], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x4x3x3xbf16>> -> tensor<2x4x3x3xbf16>
        %2 = tensor.empty() : tensor<4x4x2xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<4x4x2xf32>) -> tensor<4x4x2xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0 + d4, d1 + d5, d3)>, affine_map<(d0, d1, d2, d3, d4, d5) -> (d2, d3, d4, d5)>, affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%0, %1 : tensor<6x6x4xbf16>, tensor<2x4x3x3xbf16>) outs(%3 : tensor<4x4x2xf32>) {
        ^bb0(%in: bf16, %in_0: bf16, %out: f32):
          %5 = arith.extf %in : bf16 to f32
          %6 = arith.extf %in_0 : bf16 to f32
          %7 = arith.mulf %5, %6 : f32
          %8 = arith.addf %out, %7 : f32
          linalg.yield %8 : f32
        } -> tensor<4x4x2xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0, 0], sizes = [4, 4, 2], strides = [1, 1, 1] : tensor<4x4x2xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x4x2xf32>>
        return
      }
    }
  }
  util.func public @main(%arg0: tensor<6x6x4xbf16>, %arg1: tensor<2x4x3x3xbf16>) -> tensor<4x4x2xf32> {
    %0 = flow.dispatch @dispatch_0::@conv_oihw(%arg0, %arg1) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<6x6x4xbf16>, tensor<2x4x3x3xbf16>) -> tensor<4x4x2xf32>
    util.return %0 : tensor<4x4x2xf32>
  }
}

// -----

// The OIHW filter of a conv with IC == KH == KW (2x3x3x3) has the type of its
// FHWC form, but still needs the relayout: the pass decides by the dims'
// roles, not by the type.

// CHECK-DAG:   #[[$FHWC:.+]] = affine_map<(d0, d1, d2, d3, d4, d5) -> (d2, d3, d4, d5)>
// CHECK-DAG:   #[[$OIHW:.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d3, d1, d2)>
// CHECK-DAG:   #[[$ID:.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
// CHECK-LABEL: func.func @conv_oihw_same_shape
// CHECK-SAME:    %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x3x3x3xbf16>>
// CHECK:         linalg.generic {indexing_maps = [#{{[a-z0-9]+}}, #[[$FHWC]], #{{[a-z0-9]+}}]
// CHECK-SAME:      ins(%{{.+}}, %{{.+}} : tensor<6x6x3xbf16>, tensor<2x3x3x3xbf16>)
// CHECK-LABEL: func.func @relayout_dispatch_0
// CHECK-SAME:    %arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x3x3x3xbf16>>
// CHECK-SAME:    %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2x3x3x3xbf16>>
// CHECK:         linalg.generic {indexing_maps = [#[[$OIHW]], #[[$ID]]]
// CHECK-LABEL: util.func public @main
// CHECK:         %[[W:.+]] = flow.dispatch @relayout_executable_0::@relayout_dispatch_0(%arg1) {stream.affinity = #hal.device.affinity<@cpu>} : (tensor<2x3x3x3xbf16>) -> tensor<2x3x3x3xbf16>
// CHECK:         flow.dispatch @dispatch_0::@conv_oihw_same_shape(%arg0, %[[W]]) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<6x6x3xbf16>, tensor<2x3x3x3xbf16>)
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {native_conv = true, num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "none"}>]> : !hal.device
  util.global private @cpu = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>]> : !hal.device
  flow.executable private @dispatch_0 {
    flow.executable.export public @conv_oihw_same_shape workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @conv_oihw_same_shape(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x6x3xbf16>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x3x3x3xbf16>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x4x2xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0], sizes = [6, 6, 3], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x6x3xbf16>> -> tensor<6x6x3xbf16>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [2, 3, 3, 3], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x3x3x3xbf16>> -> tensor<2x3x3x3xbf16>
        %2 = tensor.empty() : tensor<4x4x2xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<4x4x2xf32>) -> tensor<4x4x2xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0 + d4, d1 + d5, d3)>, affine_map<(d0, d1, d2, d3, d4, d5) -> (d2, d3, d4, d5)>, affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%0, %1 : tensor<6x6x3xbf16>, tensor<2x3x3x3xbf16>) outs(%3 : tensor<4x4x2xf32>) {
        ^bb0(%in: bf16, %in_0: bf16, %out: f32):
          %5 = arith.extf %in : bf16 to f32
          %6 = arith.extf %in_0 : bf16 to f32
          %7 = arith.mulf %5, %6 : f32
          %8 = arith.addf %out, %7 : f32
          linalg.yield %8 : f32
        } -> tensor<4x4x2xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0, 0], sizes = [4, 4, 2], strides = [1, 1, 1] : tensor<4x4x2xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x4x2xf32>>
        return
      }
    }
  }
  util.func public @main(%arg0: tensor<6x6x3xbf16>, %arg1: tensor<2x3x3x3xbf16>) -> tensor<4x4x2xf32> {
    %0 = flow.dispatch @dispatch_0::@conv_oihw_same_shape(%arg0, %arg1) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<6x6x3xbf16>, tensor<2x3x3x3xbf16>) -> tensor<4x4x2xf32>
    util.return %0 : tensor<4x4x2xf32>
  }
}

// -----

// A 1x1 conv that kept its spatial dims (no window loop) with an [OC, IC]
// filter that is not a constant: the filter dims already keep the FHWC order,
// so a reshape gives it the unit window dims (no data moves).

// CHECK-DAG:   #[[$IN:.+]] = affine_map<(d0, d1, d2, d3, d4, d5) -> (d0 + d3, d1 + d4, d5)>
// CHECK-LABEL: func.func @conv_1x1
// CHECK-SAME:    %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x1x1x4xbf16>>
// CHECK:         linalg.generic {indexing_maps = [#[[$IN]], #{{[a-z0-9]+}}, #{{[a-z0-9]+}}]
// CHECK-SAME:      iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]
// CHECK-SAME:      ins(%{{.+}}, %{{.+}} : tensor<4x4x4xbf16>, tensor<2x1x1x4xbf16>)
// CHECK-LABEL: util.func public @main
// CHECK:         %[[W:.+]] = flow.tensor.reshape %arg1 : tensor<2x4xbf16> -> tensor<2x1x1x4xbf16>
// CHECK:         flow.dispatch @dispatch_0::@conv_1x1(%arg0, %[[W]])
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {native_conv = true, num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "none"}>]> : !hal.device
  util.global private @cpu = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>]> : !hal.device
  flow.executable private @dispatch_0 {
    flow.executable.export public @conv_1x1 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @conv_1x1(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x4x4xbf16>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x4xbf16>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x4x2xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0], sizes = [4, 4, 4], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x4x4xbf16>> -> tensor<4x4x4xbf16>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [2, 4], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x4xbf16>> -> tensor<2x4xbf16>
        %2 = tensor.empty() : tensor<4x4x2xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<4x4x2xf32>) -> tensor<4x4x2xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%0, %1 : tensor<4x4x4xbf16>, tensor<2x4xbf16>) outs(%3 : tensor<4x4x2xf32>) {
        ^bb0(%in: bf16, %in_0: bf16, %out: f32):
          %5 = arith.extf %in : bf16 to f32
          %6 = arith.extf %in_0 : bf16 to f32
          %7 = arith.mulf %5, %6 : f32
          %8 = arith.addf %out, %7 : f32
          linalg.yield %8 : f32
        } -> tensor<4x4x2xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0, 0], sizes = [4, 4, 2], strides = [1, 1, 1] : tensor<4x4x2xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x4x2xf32>>
        return
      }
    }
  }
  util.func public @main(%arg0: tensor<4x4x4xbf16>, %arg1: tensor<2x4xbf16>) -> tensor<4x4x2xf32> {
    %0 = flow.dispatch @dispatch_0::@conv_1x1(%arg0, %arg1) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<4x4x4xbf16>, tensor<2x4xbf16>) -> tensor<4x4x2xf32>
    util.return %0 : tensor<4x4x2xf32>
  }
}

// -----

// A conv already in the pipeline's form (FHWC filter, both window loops) is
// left as is.

// CHECK-LABEL: func.func @conv_fhwc
// CHECK-SAME:    %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x3x3x4xbf16>>
// CHECK-LABEL: util.func public @main
// CHECK-NOT:     flow.dispatch @relayout_executable
// CHECK-NOT:     flow.tensor.reshape
// CHECK:         flow.dispatch @dispatch_0::@conv_fhwc(%arg0, %arg1)
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {native_conv = true, num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "none"}>]> : !hal.device
  util.global private @cpu = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>]> : !hal.device
  flow.executable private @dispatch_0 {
    flow.executable.export public @conv_fhwc workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @conv_fhwc(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x6x4xbf16>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x3x3x4xbf16>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x4x2xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0], sizes = [6, 6, 4], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x6x4xbf16>> -> tensor<6x6x4xbf16>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [2, 3, 3, 4], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x3x3x4xbf16>> -> tensor<2x3x3x4xbf16>
        %2 = tensor.empty() : tensor<4x4x2xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<4x4x2xf32>) -> tensor<4x4x2xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0 + d3, d1 + d4, d5)>, affine_map<(d0, d1, d2, d3, d4, d5) -> (d2, d3, d4, d5)>, affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%0, %1 : tensor<6x6x4xbf16>, tensor<2x3x3x4xbf16>) outs(%3 : tensor<4x4x2xf32>) {
        ^bb0(%in: bf16, %in_0: bf16, %out: f32):
          %5 = arith.extf %in : bf16 to f32
          %6 = arith.extf %in_0 : bf16 to f32
          %7 = arith.mulf %5, %6 : f32
          %8 = arith.addf %out, %7 : f32
          linalg.yield %8 : f32
        } -> tensor<4x4x2xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0, 0], sizes = [4, 4, 2], strides = [1, 1, 1] : tensor<4x4x2xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x4x2xf32>>
        return
      }
    }
  }
  util.func public @main(%arg0: tensor<6x6x4xbf16>, %arg1: tensor<2x3x3x4xbf16>) -> tensor<4x4x2xf32> {
    %0 = flow.dispatch @dispatch_0::@conv_fhwc(%arg0, %arg1) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<6x6x4xbf16>, tensor<2x3x3x4xbf16>) -> tensor<4x4x2xf32>
    util.return %0 : tensor<4x4x2xf32>
  }
}

// -----

// A conv with one input channel, which IREE folded away: the input reads
// (oh + kh, ow + kw) and the filter is (kh, kw, oc). The ic loop comes back,
// of size 1: the input binding gets its unit channel dim (the dispatch operand
// is reshaped, no data moves) and the filter becomes FHWC [OC, KH, KW, 1].

// CHECK-LABEL: func.func @conv_ic1
// CHECK-SAME:    %arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x6x1xbf16>>
// CHECK-SAME:    %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x3x3x1xbf16>>
// CHECK:         linalg.generic {{.*}} iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]
// CHECK-SAME:      ins(%{{.+}}, %{{.+}} : tensor<6x6x1xbf16>, tensor<2x3x3x1xbf16>) outs(%{{.+}} : tensor<4x4x2xf32>)
// CHECK-LABEL: util.func public @main
// CHECK:         %[[IN:.+]] = flow.tensor.reshape %arg0 : tensor<6x6xbf16> -> tensor<6x6x1xbf16>
// CHECK:         flow.dispatch @dispatch_0::@conv_ic1(%[[IN]], %{{.+}}) {{.*}} : (tensor<6x6x1xbf16>, tensor<2x3x3x1xbf16>) -> tensor<4x4x2xf32>
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {native_conv = true, num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "none"}>]> : !hal.device
  util.global private @cpu = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>]> : !hal.device
  flow.executable private @dispatch_0 {
    flow.executable.export public @conv_ic1 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @conv_ic1(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x6xbf16>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x2xbf16>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x4x2xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [6, 6], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x6xbf16>> -> tensor<6x6xbf16>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0], sizes = [3, 3, 2], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x2xbf16>> -> tensor<3x3x2xbf16>
        %2 = tensor.empty() : tensor<4x4x2xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<4x4x2xf32>) -> tensor<4x4x2xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0 + d3, d1 + d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d3, d4, d2)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction"]} ins(%0, %1 : tensor<6x6xbf16>, tensor<3x3x2xbf16>) outs(%3 : tensor<4x4x2xf32>) {
        ^bb0(%in: bf16, %in_0: bf16, %out: f32):
          %5 = arith.extf %in : bf16 to f32
          %6 = arith.extf %in_0 : bf16 to f32
          %7 = arith.mulf %5, %6 : f32
          %8 = arith.addf %out, %7 : f32
          linalg.yield %8 : f32
        } -> tensor<4x4x2xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0, 0], sizes = [4, 4, 2], strides = [1, 1, 1] : tensor<4x4x2xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x4x2xf32>>
        return
      }
    }
  }
  util.func public @main(%arg0: tensor<6x6xbf16>, %arg1: tensor<3x3x2xbf16>) -> tensor<4x4x2xf32> {
    %0 = flow.dispatch @dispatch_0::@conv_ic1(%arg0, %arg1) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<6x6xbf16>, tensor<3x3x2xbf16>) -> tensor<4x4x2xf32>
    util.return %0 : tensor<4x4x2xf32>
  }
}

// -----

// A conv with one output channel, which IREE folded away (and its bias add
// into the fill value): the output is (oh, ow) and the filter (kh, kw, ic).
// The oc loop comes back, of size 1: the fill (same value), the conv, its
// Relu consumer and the store write [4, 4, 1], the filter only gains its unit
// OC dim (a reshape), and the dispatch result is reshaped back.

// CHECK-LABEL: func.func @conv_oc1
// CHECK-SAME:    %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x3x3x4xbf16>>
// CHECK-SAME:    %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x4x1xf32>>
// CHECK:         %[[FILL:.+]] = linalg.fill ins(%{{.+}} : f32) outs(%{{.+}} : tensor<4x4x1xf32>)
// CHECK:         %[[CONV:.+]] = linalg.generic {{.*}} ins(%{{.+}}, %{{.+}} : tensor<6x6x4xbf16>, tensor<1x3x3x4xbf16>) outs(%[[FILL]] : tensor<4x4x1xf32>)
// CHECK:         %[[RELU:.+]] = linalg.generic {indexing_maps = [#[[$ID3:.+]], #[[$ID3]]], iterator_types = ["parallel", "parallel", "parallel"]} ins(%[[CONV]] : tensor<4x4x1xf32>) outs(%{{.+}} : tensor<4x4x1xf32>)
// CHECK:         iree_tensor_ext.dispatch.tensor.store %[[RELU]], %arg2, offsets = [0, 0, 0], sizes = [4, 4, 1]
// CHECK-LABEL: util.func public @main
// CHECK:         %[[W:.+]] = flow.tensor.reshape %arg1 : tensor<3x3x4xbf16> -> tensor<1x3x3x4xbf16>
// CHECK:         %[[R:.+]] = flow.dispatch @dispatch_0::@conv_oc1(%arg0, %[[W]]) {{.*}} -> tensor<4x4x1xf32>
// CHECK:         %[[OUT:.+]] = flow.tensor.reshape %[[R]] : tensor<4x4x1xf32> -> tensor<4x4xf32>
// CHECK:         util.return %[[OUT]]
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {native_conv = true, num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "none"}>]> : !hal.device
  util.global private @cpu = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>]> : !hal.device
  flow.executable private @dispatch_0 {
    flow.executable.export public @conv_oc1 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @conv_oc1(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x6x4xbf16>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x4xbf16>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x4xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %bias = arith.constant 5.000000e-01 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0], sizes = [6, 6, 4], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x6x4xbf16>> -> tensor<6x6x4xbf16>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0], sizes = [3, 3, 4], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x4xbf16>> -> tensor<3x3x4xbf16>
        %2 = tensor.empty() : tensor<4x4xf32>
        %3 = linalg.fill ins(%bias : f32) outs(%2 : tensor<4x4xf32>) -> tensor<4x4xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0 + d2, d1 + d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%0, %1 : tensor<6x6x4xbf16>, tensor<3x3x4xbf16>) outs(%3 : tensor<4x4xf32>) {
        ^bb0(%in: bf16, %in_0: bf16, %out: f32):
          %7 = arith.extf %in : bf16 to f32
          %8 = arith.extf %in_0 : bf16 to f32
          %9 = arith.mulf %7, %8 : f32
          %10 = arith.addf %out, %9 : f32
          linalg.yield %10 : f32
        } -> tensor<4x4xf32>
        %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%4 : tensor<4x4xf32>) outs(%2 : tensor<4x4xf32>) {
        ^bb0(%in: f32, %out: f32):
          %7 = arith.cmpf ugt, %in, %cst : f32
          %8 = arith.select %7, %in, %cst : f32
          linalg.yield %8 : f32
        } -> tensor<4x4xf32>
        iree_tensor_ext.dispatch.tensor.store %5, %arg2, offsets = [0, 0], sizes = [4, 4], strides = [1, 1] : tensor<4x4xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x4xf32>>
        return
      }
    }
  }
  util.func public @main(%arg0: tensor<6x6x4xbf16>, %arg1: tensor<3x3x4xbf16>) -> tensor<4x4xf32> {
    %0 = flow.dispatch @dispatch_0::@conv_oc1(%arg0, %arg1) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<6x6x4xbf16>, tensor<3x3x4xbf16>) -> tensor<4x4xf32>
    util.return %0 : tensor<4x4xf32>
  }
}

// -----

// A conv of output height 1 (an input of height 1, padded to the window):
// IREE folded the oh loop away, so the input reads its rows through kh alone,
// (kh, ow + kw, ic), and the output is (ow, oc). The oh loop comes back, of
// size 1; the input keeps its shape, the output and the store get a unit row
// dim, the HWCF filter becomes FHWC (a host relayout), and the dispatch result
// is reshaped back.

// CHECK-DAG:   #[[$IN:.+]] = affine_map<(d0, d1, d2, d3, d4, d5) -> (d0 + d3, d1 + d4, d5)>
// CHECK-LABEL: func.func @conv_oh1
// CHECK-SAME:    %arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x6x4xbf16>>
// CHECK-SAME:    %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x3x3x4xbf16>>
// CHECK-SAME:    %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1x4x2xf32>>
// CHECK:         %[[CONV:.+]] = linalg.generic {indexing_maps = [#[[$IN]], #{{.+}}, #{{.+}}]
// CHECK-SAME:      ins(%{{.+}}, %{{.+}} : tensor<3x6x4xbf16>, tensor<2x3x3x4xbf16>) outs(%{{.+}} : tensor<1x4x2xf32>)
// CHECK:         iree_tensor_ext.dispatch.tensor.store %[[CONV]], %arg2, offsets = [0, 0, 0], sizes = [1, 4, 2]
// CHECK-LABEL: util.func public @main
// CHECK:         %[[W:.+]] = flow.dispatch @relayout_executable_0::@relayout_dispatch_0(%arg1)
// CHECK:         %[[R:.+]] = flow.dispatch @dispatch_0::@conv_oh1(%arg0, %[[W]]) {{.*}} -> tensor<1x4x2xf32>
// CHECK:         %[[OUT:.+]] = flow.tensor.reshape %[[R]] : tensor<1x4x2xf32> -> tensor<4x2xf32>
// CHECK:         util.return %[[OUT]]
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {native_conv = true, num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "none"}>]> : !hal.device
  util.global private @cpu = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>]> : !hal.device
  flow.executable private @dispatch_0 {
    flow.executable.export public @conv_oh1 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @conv_oh1(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x6x4xbf16>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x4x2xbf16>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x2xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0], sizes = [3, 6, 4], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x6x4xbf16>> -> tensor<3x6x4xbf16>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [3, 3, 4, 2], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x4x2xbf16>> -> tensor<3x3x4x2xbf16>
        %2 = tensor.empty() : tensor<4x2xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<4x2xf32>) -> tensor<4x2xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d2, d0 + d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d2, d3, d4, d1)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%0, %1 : tensor<3x6x4xbf16>, tensor<3x3x4x2xbf16>) outs(%3 : tensor<4x2xf32>) {
        ^bb0(%in: bf16, %in_0: bf16, %out: f32):
          %5 = arith.extf %in : bf16 to f32
          %6 = arith.extf %in_0 : bf16 to f32
          %7 = arith.mulf %5, %6 : f32
          %8 = arith.addf %out, %7 : f32
          linalg.yield %8 : f32
        } -> tensor<4x2xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0], sizes = [4, 2], strides = [1, 1] : tensor<4x2xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x2xf32>>
        return
      }
    }
  }
  util.func public @main(%arg0: tensor<3x6x4xbf16>, %arg1: tensor<3x3x4x2xbf16>) -> tensor<4x2xf32> {
    %0 = flow.dispatch @dispatch_0::@conv_oh1(%arg0, %arg1) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<3x6x4xbf16>, tensor<3x3x4x2xbf16>) -> tensor<4x2xf32>
    util.return %0 : tensor<4x2xf32>
  }
}

// -----

// A 1x1 conv over the flattened pixels is a matmul, here with the LHS [K, M]
// (ic, hw). It could also read as a conv whose one input row is K, which it is
// not meant to be: the pass leaves it to the matmul path.

// CHECK-LABEL: func.func @conv1x1_matmul
// CHECK-SAME:    %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x4xbf16>>
// CHECK:         linalg.generic {indexing_maps = [#{{.+}}, #{{.+}}, #{{.+}}], iterator_types = ["parallel", "parallel", "reduction"]}
// CHECK-LABEL: util.func public @main
// CHECK:         flow.dispatch @dispatch_0::@conv1x1_matmul(%arg0, %arg1)
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {native_conv = true, num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "none"}>]> : !hal.device
  util.global private @cpu = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>]> : !hal.device
  flow.executable private @dispatch_0 {
    flow.executable.export public @conv1x1_matmul workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @conv1x1_matmul(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x16xbf16>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x4xbf16>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x2xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [4, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x16xbf16>> -> tensor<4x16xbf16>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [2, 4], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x4xbf16>> -> tensor<2x4xbf16>
        %2 = tensor.empty() : tensor<16x2xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<16x2xf32>) -> tensor<16x2xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2, d0)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%0, %1 : tensor<4x16xbf16>, tensor<2x4xbf16>) outs(%3 : tensor<16x2xf32>) {
        ^bb0(%in: bf16, %in_0: bf16, %out: f32):
          %5 = arith.extf %in : bf16 to f32
          %6 = arith.extf %in_0 : bf16 to f32
          %7 = arith.mulf %5, %6 : f32
          %8 = arith.addf %out, %7 : f32
          linalg.yield %8 : f32
        } -> tensor<16x2xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0], sizes = [16, 2], strides = [1, 1] : tensor<16x2xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x2xf32>>
        return
      }
    }
  }
  util.func public @main(%arg0: tensor<4x16xbf16>, %arg1: tensor<2x4xbf16>) -> tensor<16x2xf32> {
    %0 = flow.dispatch @dispatch_0::@conv1x1_matmul(%arg0, %arg1) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<4x16xbf16>, tensor<2x4xbf16>) -> tensor<16x2xf32>
    util.return %0 : tensor<16x2xf32>
  }
}
