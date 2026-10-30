// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-amdaie-annotate-root-devices{kinds=contraction,softmax})' %s | FileCheck %s
// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-amdaie-annotate-root-devices{kinds=contraction,softmax npu-fusion=elementwise})' %s | FileCheck %s --check-prefix=EW

// Root-like ops get their kind; the kinds listed in `kinds` also get the
// affinity of the first amd-aie device. Elementwise ops, fills and pads are
// not roots and stay unannotated.

module {
  util.global private @cpu = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>]> : !hal.device
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "none"}>]> : !hal.device
  // CHECK-LABEL: util.func public @roots
  util.func public @roots(%a: tensor<1x32x768xi8>, %b: tensor<1x768x768xi8>, %s: tensor<12x32x32xf32>, %x: tensor<32x768xf32>) -> (tensor<1x32x768xi32>, tensor<12x32x32xf32>, tensor<32xf32>, tensor<32x768xf32>) {
    %c0 = arith.constant 0 : i32
    %f0 = arith.constant 0.0 : f32
    %e = tensor.empty() : tensor<1x32x768xi32>
    // CHECK: linalg.fill ins({{.*}}) outs({{.*}}) -> tensor<1x32x768xi32>{{$}}
    %fill = linalg.fill ins(%c0 : i32) outs(%e : tensor<1x32x768xi32>) -> tensor<1x32x768xi32>
    // CHECK: linalg.batch_matmul
    // CHECK-SAME: amdaie.root = "contraction"
    // CHECK-SAME: dispatch_creation.root_device = #hal.device.affinity<@npu>
    %mm = linalg.batch_matmul ins(%a, %b : tensor<1x32x768xi8>, tensor<1x768x768xi8>) outs(%fill : tensor<1x32x768xi32>) -> tensor<1x32x768xi32>
    %se = tensor.empty() : tensor<12x32x32xf32>
    // CHECK: linalg.softmax
    // CHECK-SAME: amdaie.root = "softmax"
    // CHECK-SAME: dispatch_creation.root_device = #hal.device.affinity<@npu>
    %sm = linalg.softmax dimension(2) ins(%s : tensor<12x32x32xf32>) outs(%se : tensor<12x32x32xf32>) -> tensor<12x32x32xf32>
    %re = tensor.empty() : tensor<32xf32>
    %rf = linalg.fill ins(%f0 : f32) outs(%re : tensor<32xf32>) -> tensor<32xf32>
    // A reduction root whose kind is not listed: kind only, no affinity.
    // CHECK: linalg.generic
    // CHECK-SAME: outs({{.*}} : tensor<32xf32>) attrs = {amdaie.root = "reduction"} {
    %red = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%x : tensor<32x768xf32>) outs(%rf : tensor<32xf32>) {
    ^bb0(%in: f32, %out: f32):
      %0 = arith.addf %in, %out : f32
      linalg.yield %0 : f32
    } -> tensor<32xf32>
    %xe = tensor.empty() : tensor<32x768xf32>
    // Elementwise: not a root.
    // CHECK: linalg.generic
    // CHECK-SAME: outs({{.*}} : tensor<32x768xf32>) {{{$}}
    // With npu-fusion=elementwise it may join an NPU root's dispatch; the
    // reduction (a root) does not get the mark.
    // EW: outs({{.*}} : tensor<32xf32>) attrs = {amdaie.root = "reduction"} {
    // EW: linalg.generic
    // EW-SAME: outs({{.*}} : tensor<32x768xf32>) attrs = {dispatch_creation.fusable_devices = [#hal.device.affinity<@npu>]}
    %ew = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%x : tensor<32x768xf32>) outs(%xe : tensor<32x768xf32>) {
    ^bb0(%in: f32, %out: f32):
      %0 = arith.mulf %in, %in : f32
      linalg.yield %0 : f32
    } -> tensor<32x768xf32>
    util.return %mm, %sm, %red, %ew : tensor<1x32x768xi32>, tensor<12x32x32xf32>, tensor<32xf32>, tensor<32x768xf32>
  }
}

// -----

// A contraction without an AIE matmul instruction for its element types
// (f32 x f32 -> f32) is a root but stays on the host; i8 x i8 -> i32 and
// bf16 x bf16 -> f32 go to the NPU.
module {
  util.global private @cpu = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {}>]> : !hal.device
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {num_cols = 8 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "none"}>]> : !hal.device
  // CHECK-LABEL: util.func public @by_element_type
  util.func public @by_element_type(%a: tensor<32x64xf32>, %b: tensor<64x32xf32>, %c: tensor<32x64xbf16>, %d: tensor<64x32xbf16>, %e: tensor<32x64xi8>, %f: tensor<64x32xi8>) -> (tensor<32x32xf32>, tensor<32x32xf32>, tensor<32x32xi32>) {
    %f0 = arith.constant 0.0 : f32
    %i0 = arith.constant 0 : i32
    %ef = tensor.empty() : tensor<32x32xf32>
    %ff = linalg.fill ins(%f0 : f32) outs(%ef : tensor<32x32xf32>) -> tensor<32x32xf32>
    %ei = tensor.empty() : tensor<32x32xi32>
    %fi = linalg.fill ins(%i0 : i32) outs(%ei : tensor<32x32xi32>) -> tensor<32x32xi32>
    // CHECK: linalg.matmul {amdaie.root = "contraction"} ins({{.*}} : tensor<32x64xf32>, tensor<64x32xf32>)
    %m0 = linalg.matmul ins(%a, %b : tensor<32x64xf32>, tensor<64x32xf32>) outs(%ff : tensor<32x32xf32>) -> tensor<32x32xf32>
    // CHECK: linalg.matmul {amdaie.root = "contraction", dispatch_creation.root_device = #hal.device.affinity<@npu>} ins({{.*}} : tensor<32x64xbf16>, tensor<64x32xbf16>)
    %m1 = linalg.matmul ins(%c, %d : tensor<32x64xbf16>, tensor<64x32xbf16>) outs(%ff : tensor<32x32xf32>) -> tensor<32x32xf32>
    // CHECK: linalg.matmul {amdaie.root = "contraction", dispatch_creation.root_device = #hal.device.affinity<@npu>} ins({{.*}} : tensor<32x64xi8>, tensor<64x32xi8>)
    %m2 = linalg.matmul ins(%e, %f : tensor<32x64xi8>, tensor<64x32xi8>) outs(%fi : tensor<32x32xi32>) -> tensor<32x32xi32>
    util.return %m0, %m1, %m2 : tensor<32x32xf32>, tensor<32x32xf32>, tensor<32x32xi32>
  }
}
