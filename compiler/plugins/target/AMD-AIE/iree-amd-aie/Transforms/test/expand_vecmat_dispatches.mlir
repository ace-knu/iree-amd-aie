// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-amdaie-expand-vecmat-dispatches)' %s | FileCheck %s

// A 3x3 "valid" conv on a 1x8x3x3 graph input (1x1 output): IREE folded every
// unit dim, leaving x[72] . W[16, 72] -> y[16] with a bias add and a ReLU.
// The dispatch gets M back: x is [1, 72], the product a named transpose-B
// matmul, the epilogue [1, 16] (the bias read through (d0, d1) -> (d1)), the
// output [1, 16]; the caller reshapes x and the result.

// CHECK-DAG:   #[[$A:map[0-9]*]] = affine_map<(d0, d1, d2) -> (d0, d2)>
// CHECK-DAG:   #[[$B:map[0-9]*]] = affine_map<(d0, d1, d2) -> (d1, d2)>
// CHECK-DAG:   #[[$C:map[0-9]*]] = affine_map<(d0, d1, d2) -> (d0, d1)>
// CHECK-DAG:   #[[$ID:map[0-9]*]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-DAG:   #[[$COL:map[0-9]*]] = affine_map<(d0, d1) -> (d1)>
// CHECK-LABEL: func.func @vecmat
// CHECK-SAME:    %[[X:[a-z0-9]+]]: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x72xbf16>>
// CHECK-SAME:    %[[OUT:[a-z0-9]+]]: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1x16xf32>>
// CHECK:         %[[XV:.+]] = iree_tensor_ext.dispatch.tensor.load %[[X]], offsets = [0, 0], sizes = [1, 72], strides = [1, 1]
// CHECK:         %[[W:.+]] = iree_tensor_ext.dispatch.tensor.load
// CHECK:         %[[FILL:.+]] = linalg.fill ins(%{{.+}} : f32) outs(%{{.+}} : tensor<1x16xf32>)
// CHECK:         %[[MM:.+]] = linalg.matmul indexing_maps = [#[[$A]], #[[$B]], #[[$C]]] ins(%[[XV]], %[[W]] : tensor<1x72xbf16>, tensor<16x72xbf16>) outs(%[[FILL]] : tensor<1x16xf32>)
// CHECK:         %[[EPI:.+]] = linalg.generic {indexing_maps = [#[[$ID]], #[[$COL]], #[[$ID]]], iterator_types = ["parallel", "parallel"]} ins(%[[MM]], %{{.+}} : tensor<1x16xf32>, tensor<16xf32>) outs(%{{.+}} : tensor<1x16xf32>)
// CHECK:           arith.addf
// CHECK:           arith.select
// CHECK:         iree_tensor_ext.dispatch.tensor.store %[[EPI]], %[[OUT]], offsets = [0, 0], sizes = [1, 16], strides = [1, 1]
// CHECK-LABEL: util.func public @main
// CHECK:         %[[X1:.+]] = flow.tensor.reshape %arg0 : tensor<72xbf16> -> tensor<1x72xbf16>
// CHECK:         %[[R:.+]] = flow.dispatch @dispatch_0::@vecmat(%[[X1]], %arg1) {{.*}} : (tensor<1x72xbf16>, tensor<16x72xbf16>) -> tensor<1x16xf32>
// CHECK:         %[[R1:.+]] = flow.tensor.reshape %[[R]] : tensor<1x16xf32> -> tensor<16xf32>
// CHECK:         util.return %[[R1]] : tensor<16xf32>
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "all"}>]> : !hal.device
  util.global private @cpu = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>]> : !hal.device
  flow.executable private @dispatch_0 {
    flow.executable.export public @vecmat workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @vecmat(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<72xbf16>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x72xbf16>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %bias = arith.constant dense<1.000000e+00> : tensor<16xf32>
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0], sizes = [72], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<72xbf16>> -> tensor<72xbf16>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [16, 72], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x72xbf16>> -> tensor<16x72xbf16>
        %2 = tensor.empty() : tensor<16xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<16xf32>) -> tensor<16xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%0, %1 : tensor<72xbf16>, tensor<16x72xbf16>) outs(%3 : tensor<16xf32>) {
        ^bb0(%in: bf16, %in_1: bf16, %out: f32):
          %6 = arith.extf %in : bf16 to f32
          %7 = arith.extf %in_1 : bf16 to f32
          %8 = arith.mulf %6, %7 : f32
          %9 = arith.addf %out, %8 : f32
          linalg.yield %9 : f32
        } -> tensor<16xf32>
        %5 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%4, %bias : tensor<16xf32>, tensor<16xf32>) outs(%2 : tensor<16xf32>) {
        ^bb0(%in: f32, %in_1: f32, %out: f32):
          %6 = arith.addf %in, %in_1 : f32
          %7 = arith.cmpf ugt, %6, %cst : f32
          %8 = arith.select %7, %6, %cst : f32
          linalg.yield %8 : f32
        } -> tensor<16xf32>
        iree_tensor_ext.dispatch.tensor.store %5, %arg2, offsets = [0], sizes = [16], strides = [1] : tensor<16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16xf32>>
        return
      }
    }
  }
  util.func public @main(%arg0: tensor<72xbf16>, %arg1: tensor<16x72xbf16>) -> tensor<16xf32> {
    %0 = flow.dispatch @dispatch_0::@vecmat(%arg0, %arg1) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<72xbf16>, tensor<16x72xbf16>) -> tensor<16xf32>
    util.return %0 : tensor<16xf32>
  }
}

// -----

// The same product with the matrix first and no epilogue: the vector still
// becomes the LHS (the product's factors swapped with it).

// CHECK-DAG:   #[[$A2:map[0-9]*]] = affine_map<(d0, d1, d2) -> (d0, d2)>
// CHECK-DAG:   #[[$B2:map[0-9]*]] = affine_map<(d0, d1, d2) -> (d1, d2)>
// CHECK-DAG:   #[[$C2:map[0-9]*]] = affine_map<(d0, d1, d2) -> (d0, d1)>
// CHECK-LABEL: func.func @matvec_reversed
// CHECK-SAME:    %[[W2:[a-z0-9]+]]: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x72xbf16>>, %[[X2:[a-z0-9]+]]: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x72xbf16>>
// CHECK-DAG:     %[[WV2:.+]] = iree_tensor_ext.dispatch.tensor.load %[[W2]]
// CHECK-DAG:     %[[XV2:.+]] = iree_tensor_ext.dispatch.tensor.load %[[X2]]
// CHECK:         linalg.matmul indexing_maps = [#[[$A2]], #[[$B2]], #[[$C2]]] ins(%[[XV2]], %[[WV2]] : tensor<1x72xbf16>, tensor<16x72xbf16>) outs(%{{.+}} : tensor<1x16xf32>)
// CHECK:         sizes = [1, 16]
// CHECK-LABEL: util.func public @main
// CHECK:         flow.tensor.reshape %arg1 : tensor<72xbf16> -> tensor<1x72xbf16>
// CHECK:         flow.tensor.reshape %{{.+}} : tensor<1x16xf32> -> tensor<16xf32>
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "all"}>]> : !hal.device
  util.global private @cpu = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>]> : !hal.device
  flow.executable private @dispatch_0 {
    flow.executable.export public @matvec_reversed workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @matvec_reversed(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x72xbf16>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<72xbf16>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [16, 72], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x72xbf16>> -> tensor<16x72xbf16>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0], sizes = [72], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<72xbf16>> -> tensor<72xbf16>
        %2 = tensor.empty() : tensor<16xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<16xf32>) -> tensor<16xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%0, %1 : tensor<16x72xbf16>, tensor<72xbf16>) outs(%3 : tensor<16xf32>) {
        ^bb0(%in: bf16, %in_1: bf16, %out: f32):
          %6 = arith.extf %in : bf16 to f32
          %7 = arith.extf %in_1 : bf16 to f32
          %8 = arith.mulf %6, %7 : f32
          %9 = arith.addf %out, %8 : f32
          linalg.yield %9 : f32
        } -> tensor<16xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0], sizes = [16], strides = [1] : tensor<16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16xf32>>
        return
      }
    }
  }
  util.func public @main(%arg0: tensor<16x72xbf16>, %arg1: tensor<72xbf16>) -> tensor<16xf32> {
    %0 = flow.dispatch @dispatch_0::@matvec_reversed(%arg0, %arg1) {stream.affinity = #hal.device.affinity<@npu>} : (tensor<16x72xbf16>, tensor<72xbf16>) -> tensor<16xf32>
    util.return %0 : tensor<16xf32>
  }
}

// -----

// A product on the host is left alone.

// CHECK-LABEL: func.func @host_vecmat
// CHECK-SAME:    tensor<readonly:tensor<72xbf16>>
// CHECK:         linalg.generic
// CHECK-NOT:     linalg.matmul
// CHECK-LABEL: util.func public @main
// CHECK-NOT:     flow.tensor.reshape
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "all"}>]> : !hal.device
  util.global private @cpu = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>]> : !hal.device
  flow.executable private @dispatch_0 {
    flow.executable.export public @host_vecmat workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @host_vecmat(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<72xbf16>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x72xbf16>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0], sizes = [72], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<72xbf16>> -> tensor<72xbf16>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [16, 72], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x72xbf16>> -> tensor<16x72xbf16>
        %2 = tensor.empty() : tensor<16xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<16xf32>) -> tensor<16xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%0, %1 : tensor<72xbf16>, tensor<16x72xbf16>) outs(%3 : tensor<16xf32>) {
        ^bb0(%in: bf16, %in_1: bf16, %out: f32):
          %6 = arith.extf %in : bf16 to f32
          %7 = arith.extf %in_1 : bf16 to f32
          %8 = arith.mulf %6, %7 : f32
          %9 = arith.addf %out, %8 : f32
          linalg.yield %9 : f32
        } -> tensor<16xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0], sizes = [16], strides = [1] : tensor<16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16xf32>>
        return
      }
    }
  }
  util.func public @main(%arg0: tensor<72xbf16>, %arg1: tensor<16x72xbf16>) -> tensor<16xf32> {
    %0 = flow.dispatch @dispatch_0::@host_vecmat(%arg0, %arg1) {stream.affinity = #hal.device.affinity<@cpu>} : (tensor<72xbf16>, tensor<16x72xbf16>) -> tensor<16xf32>
    util.return %0 : tensor<16xf32>
  }
}
