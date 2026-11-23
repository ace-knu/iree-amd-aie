// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-amdaie-split-residual-dispatches)' %s | FileCheck %s

// A residual block: the conv's consumer adds the bias, the skip (a full-size
// tensor from its own binding) and applies the ReLU. The dispatch keeps the
// bias add (for the bias fold) and stores conv + bias; the skip binding is
// gone, and a host dispatch adds the skip and applies the ReLU.

// CHECK-DAG:   #[[$ID:map[0-9]*]] = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK-DAG:   #[[$BIAS:map[0-9]*]] = affine_map<(d0, d1, d2) -> (d2)>
// CHECK-LABEL: func.func @conv
// CHECK-SAME:    (%{{.+}}: !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x10x8xbf16>>, %{{.+}}: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x3x3x8xbf16>>, %[[OUT:.+]]: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xf32>>)
// CHECK:         %[[CONV:.+]] = linalg.generic
// CHECK:         %[[EPI:.+]] = linalg.generic {indexing_maps = [#[[$ID]], #[[$BIAS]], #[[$ID]]], iterator_types = ["parallel", "parallel", "parallel"]} ins(%[[CONV]], %{{.+}} : tensor<4x8x16xf32>, tensor<16xf32>)
// CHECK-NEXT:    ^bb0(%[[A:.+]]: f32, %[[B:.+]]: f32, %{{.+}}: f32):
// CHECK-NEXT:      %[[S:.+]] = arith.addf %[[A]], %[[B]] : f32
// CHECK-NEXT:      linalg.yield %[[S]] : f32
// CHECK:         iree_tensor_ext.dispatch.tensor.store %[[EPI]], %[[OUT]]
// CHECK:       flow.executable private @residual_executable_0
// CHECK:         func.func @residual_dispatch_0
// CHECK:           linalg.generic {indexing_maps = [#[[$ID]], #[[$ID]], #[[$ID]]], {{.*}} ins(%{{.+}}, %{{.+}} : tensor<4x8x16xf32>, tensor<4x8x16xf32>)
// CHECK-NEXT:      ^bb0(%[[X:.+]]: f32, %[[K:.+]]: f32, %{{.+}}: f32):
// CHECK-NEXT:        %[[Y:.+]] = arith.addf %[[X]], %[[K]] : f32
// CHECK-NEXT:        %[[Z:.+]] = arith.constant 0.000000e+00 : f32
// CHECK-NEXT:        %[[C:.+]] = arith.cmpf ugt, %[[Y]], %[[Z]] : f32
// CHECK-NEXT:        %[[R:.+]] = arith.select %[[C]], %[[Y]], %[[Z]] : f32
// CHECK-NEXT:        linalg.yield %[[R]] : f32
// CHECK-LABEL: util.func public @main
// CHECK:         %[[D:.+]] = flow.dispatch @dispatch_0::@conv(%arg0, %arg1) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<6x10x8xbf16>, tensor<16x3x3x8xbf16>) -> tensor<4x8x16xf32>
// CHECK:         %[[H:.+]] = flow.dispatch @residual_executable_0::@residual_dispatch_0(%[[D]], %arg2) {stream.affinity = #hal.device.affinity<@cpu>} : (tensor<4x8x16xf32>, tensor<4x8x16xf32>) -> tensor<4x8x16xf32>
// CHECK:         util.return %[[H]]
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {native_conv = true, num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "all"}>]> : !hal.device
  util.global private @cpu = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>]> : !hal.device
  flow.executable private @dispatch_0 {
    flow.executable.export public @conv workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @conv(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x10x8xbf16>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x3x3x8xbf16>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x8x16xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %bias = arith.constant dense<1.000000e+00> : tensor<16xf32>
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0], sizes = [6, 10, 8], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x10x8xbf16>> -> tensor<6x10x8xbf16>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [16, 3, 3, 8], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x3x3x8xbf16>> -> tensor<16x3x3x8xbf16>
        %skip = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0, 0, 0], sizes = [4, 8, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x8x16xf32>> -> tensor<4x8x16xf32>
        %2 = tensor.empty() : tensor<4x8x16xf32>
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
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%5, %bias, %skip : tensor<4x8x16xf32>, tensor<16xf32>, tensor<4x8x16xf32>) outs(%2 : tensor<4x8x16xf32>) {
        ^bb0(%in: f32, %in_1: f32, %in_2: f32, %out: f32):
          %7 = arith.addf %in, %in_1 : f32
          %8 = arith.addf %7, %in_2 : f32
          %9 = arith.cmpf ugt, %8, %cst : f32
          %10 = arith.select %9, %8, %cst : f32
          linalg.yield %10 : f32
        } -> tensor<4x8x16xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %arg3, offsets = [0, 0, 0], sizes = [4, 8, 16], strides = [1, 1, 1] : tensor<4x8x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xf32>>
        return
      }
    }
  }
  util.func public @main(%arg0: tensor<6x10x8xbf16>, %arg1: tensor<16x3x3x8xbf16>, %arg2: tensor<4x8x16xf32>) -> tensor<4x8x16xf32> {
    %0 = flow.dispatch @dispatch_0::@conv(%arg0, %arg1, %arg2) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<6x10x8xbf16>, tensor<16x3x3x8xbf16>, tensor<4x8x16xf32>) -> tensor<4x8x16xf32>
    util.return %0 : tensor<4x8x16xf32>
  }
}

// -----

// No bias: nothing is left of the consumer, the dispatch stores the conv
// result and the host adds the skip.

// CHECK-LABEL: func.func @conv
// CHECK-SAME:    %[[OUT:[a-z0-9]+]]: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xf32>>)
// CHECK:         %[[CONV:.+]] = linalg.generic
// CHECK-NOT:     linalg.generic
// CHECK:         iree_tensor_ext.dispatch.tensor.store %[[CONV]], %[[OUT]]
// CHECK:       func.func @residual_dispatch_0
// CHECK:           arith.addf
// CHECK-LABEL: util.func public @main
// CHECK:         %[[D:.+]] = flow.dispatch @dispatch_0::@conv(%arg0, %arg1)
// CHECK:         flow.dispatch @residual_executable_0::@residual_dispatch_0(%[[D]], %arg2)
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {native_conv = true, num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "all"}>]> : !hal.device
  util.global private @cpu = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>]> : !hal.device
  flow.executable private @dispatch_0 {
    flow.executable.export public @conv workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @conv(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x10x8xbf16>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x3x3x8xbf16>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x8x16xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %bias = arith.constant dense<1.000000e+00> : tensor<16xf32>
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0], sizes = [6, 10, 8], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x10x8xbf16>> -> tensor<6x10x8xbf16>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [16, 3, 3, 8], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x3x3x8xbf16>> -> tensor<16x3x3x8xbf16>
        %skip = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0, 0, 0], sizes = [4, 8, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x8x16xf32>> -> tensor<4x8x16xf32>
        %2 = tensor.empty() : tensor<4x8x16xf32>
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
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%5, %skip : tensor<4x8x16xf32>, tensor<4x8x16xf32>) outs(%2 : tensor<4x8x16xf32>) {
        ^bb0(%in: f32, %in_1: f32, %out: f32):
          %7 = arith.addf %in, %in_1 : f32
          linalg.yield %7 : f32
        } -> tensor<4x8x16xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %arg3, offsets = [0, 0, 0], sizes = [4, 8, 16], strides = [1, 1, 1] : tensor<4x8x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xf32>>
        return
      }
    }
  }
  util.func public @main(%arg0: tensor<6x10x8xbf16>, %arg1: tensor<16x3x3x8xbf16>, %arg2: tensor<4x8x16xf32>) -> tensor<4x8x16xf32> {
    %0 = flow.dispatch @dispatch_0::@conv(%arg0, %arg1, %arg2) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<6x10x8xbf16>, tensor<16x3x3x8xbf16>, tensor<4x8x16xf32>) -> tensor<4x8x16xf32>
    util.return %0 : tensor<4x8x16xf32>
  }
}

// -----

// The bias is added after the skip: `(conv + skip) + bias`. Nothing is left
// in the dispatch but the conv; the host gets the skip and the bias constant.

// CHECK-LABEL: func.func @conv
// CHECK-SAME:    %[[OUT:[a-z0-9]+]]: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xf32>>)
// CHECK:         %[[CONV:.+]] = linalg.generic
// CHECK-NOT:     linalg.generic
// CHECK:         iree_tensor_ext.dispatch.tensor.store %[[CONV]], %[[OUT]]
// CHECK:       func.func @residual_dispatch_0
// CHECK:           arith.constant dense<1.000000e+00> : tensor<16xf32>
// CHECK:           ^bb0(%[[X:.+]]: f32, %[[K:.+]]: f32, %[[B:.+]]: f32, %{{.+}}: f32):
// CHECK-NEXT:        %[[Y:.+]] = arith.addf %[[X]], %[[K]] : f32
// CHECK-NEXT:        %[[Z:.+]] = arith.addf %[[Y]], %[[B]] : f32
// CHECK-LABEL: util.func public @main
// CHECK:         %[[D:.+]] = flow.dispatch @dispatch_0::@conv(%arg0, %arg1)
// CHECK:         flow.dispatch @residual_executable_0::@residual_dispatch_0(%[[D]], %arg2)
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {native_conv = true, num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "all"}>]> : !hal.device
  util.global private @cpu = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>]> : !hal.device
  flow.executable private @dispatch_0 {
    flow.executable.export public @conv workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @conv(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x10x8xbf16>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x3x3x8xbf16>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x8x16xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %bias = arith.constant dense<1.000000e+00> : tensor<16xf32>
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0], sizes = [6, 10, 8], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x10x8xbf16>> -> tensor<6x10x8xbf16>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [16, 3, 3, 8], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x3x3x8xbf16>> -> tensor<16x3x3x8xbf16>
        %skip = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0, 0, 0], sizes = [4, 8, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x8x16xf32>> -> tensor<4x8x16xf32>
        %2 = tensor.empty() : tensor<4x8x16xf32>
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
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%5, %bias, %skip : tensor<4x8x16xf32>, tensor<16xf32>, tensor<4x8x16xf32>) outs(%2 : tensor<4x8x16xf32>) {
        ^bb0(%in: f32, %in_1: f32, %in_2: f32, %out: f32):
          %7 = arith.addf %in, %in_2 : f32
          %8 = arith.addf %7, %in_1 : f32
          linalg.yield %8 : f32
        } -> tensor<4x8x16xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %arg3, offsets = [0, 0, 0], sizes = [4, 8, 16], strides = [1, 1, 1] : tensor<4x8x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xf32>>
        return
      }
    }
  }
  util.func public @main(%arg0: tensor<6x10x8xbf16>, %arg1: tensor<16x3x3x8xbf16>, %arg2: tensor<4x8x16xf32>) -> tensor<4x8x16xf32> {
    %0 = flow.dispatch @dispatch_0::@conv(%arg0, %arg1, %arg2) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<6x10x8xbf16>, tensor<16x3x3x8xbf16>, tensor<4x8x16xf32>) -> tensor<4x8x16xf32>
    util.return %0 : tensor<4x8x16xf32>
  }
}

// -----

// The skip's own bias fused in too (a ResNet projection: IREE puts the add in
// the 1x1 conv's dispatch, with the bias of the 3x3 conv whose raw result is
// the skip): `(skip + bias) + (conv + bias2)`. The dispatch keeps
// `conv + bias2`; the host gets the skip and its bias constant.

// CHECK-DAG:   #[[$ID:map[0-9]*]] = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK-DAG:   #[[$BIAS:map[0-9]*]] = affine_map<(d0, d1, d2) -> (d2)>
// CHECK-LABEL: func.func @conv
// CHECK-SAME:    (%{{.+}}: !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x10x8xbf16>>, %{{.+}}: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x3x3x8xbf16>>, %[[OUT:.+]]: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xf32>>)
// CHECK:         %[[B2:.+]] = arith.constant dense<2.000000e+00>
// CHECK:         %[[CONV:.+]] = linalg.generic
// CHECK:         %[[EPI:.+]] = linalg.generic {indexing_maps = [#[[$ID]], #[[$BIAS]], #[[$ID]]], {{.*}} ins(%[[CONV]], %[[B2]] : tensor<4x8x16xf32>, tensor<16xf32>)
// CHECK-NEXT:    ^bb0(%[[A:.+]]: f32, %[[B:.+]]: f32, %{{.+}}: f32):
// CHECK-NEXT:      %[[S:.+]] = arith.addf %[[A]], %[[B]] : f32
// CHECK-NEXT:      linalg.yield %[[S]] : f32
// CHECK:         iree_tensor_ext.dispatch.tensor.store %[[EPI]], %[[OUT]]
// CHECK:       func.func @residual_dispatch_0
// CHECK:           %[[B1:.+]] = arith.constant dense<1.000000e+00> : tensor<16xf32>
// CHECK:           linalg.generic {indexing_maps = [#[[$ID]], #[[$ID]], #[[$BIAS]], #[[$ID]]], {{.*}} ins(%{{.+}}, %{{.+}}, %[[B1]] : tensor<4x8x16xf32>, tensor<4x8x16xf32>, tensor<16xf32>)
// CHECK-NEXT:      ^bb0(%[[X:.+]]: f32, %[[K:.+]]: f32, %[[KB:.+]]: f32, %{{.+}}: f32):
// CHECK-NEXT:        %[[Y:.+]] = arith.addf %[[K]], %[[KB]] : f32
// CHECK-NEXT:        %[[Z:.+]] = arith.addf %[[Y]], %[[X]] : f32
// CHECK-NEXT:        linalg.yield %[[Z]] : f32
// CHECK-LABEL: util.func public @main
// CHECK:         %[[D:.+]] = flow.dispatch @dispatch_0::@conv(%arg0, %arg1)
// CHECK:         flow.dispatch @residual_executable_0::@residual_dispatch_0(%[[D]], %arg2)
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {native_conv = true, num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "all"}>]> : !hal.device
  util.global private @cpu = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>]> : !hal.device
  flow.executable private @dispatch_0 {
    flow.executable.export public @conv workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @conv(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x10x8xbf16>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x3x3x8xbf16>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x8x16xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %bias = arith.constant dense<1.000000e+00> : tensor<16xf32>
        %bias2 = arith.constant dense<2.000000e+00> : tensor<16xf32>
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0], sizes = [6, 10, 8], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x10x8xbf16>> -> tensor<6x10x8xbf16>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [16, 3, 3, 8], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x3x3x8xbf16>> -> tensor<16x3x3x8xbf16>
        %skip = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0, 0, 0], sizes = [4, 8, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x8x16xf32>> -> tensor<4x8x16xf32>
        %2 = tensor.empty() : tensor<4x8x16xf32>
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
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%skip, %bias, %5, %bias2 : tensor<4x8x16xf32>, tensor<16xf32>, tensor<4x8x16xf32>, tensor<16xf32>) outs(%2 : tensor<4x8x16xf32>) {
        ^bb0(%in: f32, %in_1: f32, %in_2: f32, %in_3: f32, %out: f32):
          %7 = arith.addf %in_2, %in_3 : f32
          %8 = arith.addf %in, %in_1 : f32
          %9 = arith.addf %8, %7 : f32
          linalg.yield %9 : f32
        } -> tensor<4x8x16xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %arg3, offsets = [0, 0, 0], sizes = [4, 8, 16], strides = [1, 1, 1] : tensor<4x8x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xf32>>
        return
      }
    }
  }
  util.func public @main(%arg0: tensor<6x10x8xbf16>, %arg1: tensor<16x3x3x8xbf16>, %arg2: tensor<4x8x16xf32>) -> tensor<4x8x16xf32> {
    %0 = flow.dispatch @dispatch_0::@conv(%arg0, %arg1, %arg2) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<6x10x8xbf16>, tensor<16x3x3x8xbf16>, tensor<4x8x16xf32>) -> tensor<4x8x16xf32>
    util.return %0 : tensor<4x8x16xf32>
  }
}

// -----

// An FC layer (M = 1): its bias [1, 16] has the output's shape and is read
// through the identity map, like a skip, but every caller passes a model
// constant (an immutable global). It is not a residual: nothing changes.

// CHECK-LABEL: func.func @fc
// CHECK-SAME:    %{{.+}}: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16xf32>>, %{{.+}}: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1x16xbf16>>)
// CHECK:         arith.truncf
// CHECK-NOT:   residual_executable
// CHECK-LABEL: util.func public @main
// CHECK:         %[[B:.+]] = util.global.load immutable @bias
// CHECK:         flow.dispatch @dispatch_0::@fc(%arg0, %arg1, %[[B]])
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "all"}>]> : !hal.device
  util.global private @cpu = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>]> : !hal.device
  util.global private @bias = dense<1.000000e+00> : tensor<1x16xf32>
  flow.executable private @dispatch_0 {
    flow.executable.export public @fc workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @fc(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x32xbf16>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32xbf16>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1x16xbf16>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [1, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x32xbf16>> -> tensor<1x32xbf16>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [16, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32xbf16>> -> tensor<16x32xbf16>
        %2 = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0, 0], sizes = [1, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16xf32>> -> tensor<1x16xf32>
        %3 = tensor.empty() : tensor<1x16xbf16>
        %4 = tensor.empty() : tensor<1x16xf32>
        %5 = linalg.fill ins(%cst : f32) outs(%4 : tensor<1x16xf32>) -> tensor<1x16xf32>
        %6 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%0, %1 : tensor<1x32xbf16>, tensor<16x32xbf16>) outs(%5 : tensor<1x16xf32>) -> tensor<1x16xf32>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%6, %2 : tensor<1x16xf32>, tensor<1x16xf32>) outs(%3 : tensor<1x16xbf16>) {
        ^bb0(%in: f32, %in_0: f32, %out: bf16):
          %8 = arith.addf %in, %in_0 : f32
          %9 = arith.cmpf ugt, %8, %cst : f32
          %10 = arith.select %9, %8, %cst : f32
          %11 = arith.truncf %10 : f32 to bf16
          linalg.yield %11 : bf16
        } -> tensor<1x16xbf16>
        iree_tensor_ext.dispatch.tensor.store %7, %arg3, offsets = [0, 0], sizes = [1, 16], strides = [1, 1] : tensor<1x16xbf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1x16xbf16>>
        return
      }
    }
  }
  util.func public @main(%arg0: tensor<1x32xbf16>, %arg1: tensor<16x32xbf16>) -> tensor<1x16xbf16> {
    %b = util.global.load immutable @bias : tensor<1x16xf32>
    %0 = flow.dispatch @dispatch_0::@fc(%arg0, %arg1, %b) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<1x32xbf16>, tensor<16x32xbf16>, tensor<1x16xf32>) -> tensor<1x16xbf16>
    util.return %0 : tensor<1x16xbf16>
  }
}

// -----

// A residual block whose consumer ends in a truncf to bf16 (the next layer's
// input type): the dispatch stores the f32 conv result, so its output binding
// and its function type become f32; the host dispatch returns bf16.

// CHECK-LABEL: func.func @conv
// CHECK-SAME:    %[[OUT:[a-z0-9]+]]: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xf32>>)
// CHECK:         iree_tensor_ext.dispatch.tensor.store %{{.+}}, %[[OUT]]{{.*}} : tensor<4x8x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xf32>>
// CHECK:       func.func @residual_dispatch_0
// CHECK:           arith.truncf
// CHECK-LABEL: util.func public @main
// CHECK:         %[[D:.+]] = flow.dispatch @dispatch_0::@conv(%arg0, %arg1) {{.*}} -> tensor<4x8x16xf32>
// CHECK:         flow.dispatch @residual_executable_0::@residual_dispatch_0(%[[D]], %arg2) {{.*}} -> tensor<4x8x16xbf16>
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {native_conv = true, num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "all"}>]> : !hal.device
  util.global private @cpu = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>]> : !hal.device
  flow.executable private @dispatch_0 {
    flow.executable.export public @conv workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @conv(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x10x8xbf16>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x3x3x8xbf16>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x8x16xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xbf16>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0], sizes = [6, 10, 8], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x10x8xbf16>> -> tensor<6x10x8xbf16>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [16, 3, 3, 8], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x3x3x8xbf16>> -> tensor<16x3x3x8xbf16>
        %skip = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0, 0, 0], sizes = [4, 8, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x8x16xf32>> -> tensor<4x8x16xf32>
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
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%5, %skip : tensor<4x8x16xf32>, tensor<4x8x16xf32>) outs(%2 : tensor<4x8x16xbf16>) {
        ^bb0(%in: f32, %in_1: f32, %out: bf16):
          %7 = arith.addf %in, %in_1 : f32
          %8 = arith.cmpf ugt, %7, %cst : f32
          %9 = arith.select %8, %7, %cst : f32
          %10 = arith.truncf %9 : f32 to bf16
          linalg.yield %10 : bf16
        } -> tensor<4x8x16xbf16>
        iree_tensor_ext.dispatch.tensor.store %6, %arg3, offsets = [0, 0, 0], sizes = [4, 8, 16], strides = [1, 1, 1] : tensor<4x8x16xbf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8x16xbf16>>
        return
      }
    }
  }
  util.func public @main(%arg0: tensor<6x10x8xbf16>, %arg1: tensor<16x3x3x8xbf16>, %arg2: tensor<4x8x16xf32>) -> tensor<4x8x16xbf16> {
    %0 = flow.dispatch @dispatch_0::@conv(%arg0, %arg1, %arg2) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<6x10x8xbf16>, tensor<16x3x3x8xbf16>, tensor<4x8x16xf32>) -> tensor<4x8x16xbf16>
    util.return %0 : tensor<4x8x16xbf16>
  }
}
