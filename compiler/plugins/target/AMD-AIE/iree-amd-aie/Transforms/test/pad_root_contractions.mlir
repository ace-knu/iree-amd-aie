// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-amdaie-pad-root-contractions)' %s | FileCheck %s
// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-amdaie-pad-root-contractions{axes=m})' %s | FileCheck %s --check-prefix=MONLY
// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-amdaie-pad-root-contractions{reuse-padded=true})' %s | FileCheck %s --check-prefix=REUSE
// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-amdaie-pad-root-contractions{reuse-zero-padded=true})' %s | FileCheck %s --check-prefix=ZERO
// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-amdaie-pad-root-contractions{reuse-zero-padded=true reuse-limit=0})' %s | FileCheck %s --check-prefix=LIMIT0

// npu4, 4 rows x 1 column, no ukernel, i8 x i8 -> i32: the pad multiples are
// M 32 (4 rows x 8), N 8 (1 column x 8) and K 32.

// M = 100: the activation is inserted into a zero fill of 128 rows, the
// matmul and its fused epilogue run on 128 rows, and the epilogue result is
// cropped back to 100 rows for the consumer that is not fused (no NPU mark).

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#npu = #hal.device.affinity<@npu>
// CHECK-LABEL: util.func public @pad_m
//       CHECK:   %[[A:.+]] = linalg.generic {{.*}}ins(%arg0 : tensor<100x64xi8>)
//       CHECK:   %[[AF:.+]] = linalg.fill ins(%{{.+}} : i8) outs(%{{.+}} : tensor<128x64xi8>)
//       CHECK:   %[[AP:.+]] = tensor.insert_slice %[[A]] into %[[AF]][0, 0] [100, 64] [1, 1] : tensor<100x64xi8> into tensor<128x64xi8>
//       CHECK:   %[[MM:.+]] = linalg.matmul {{.*}}ins(%[[AP]], %{{.+}} : tensor<128x64xi8>, tensor<64x64xi8>) outs(%{{.+}} : tensor<128x64xi32>)
//       CHECK:   %[[Q:.+]] = linalg.generic {{.*}}ins(%[[MM]] : tensor<128x64xi32>) outs(%{{.+}} : tensor<128x64xi8>)
//       CHECK:   %[[C:.+]] = tensor.extract_slice %[[Q]][0, 0] [100, 64] [1, 1] : tensor<128x64xi8> to tensor<100x64xi8>
//       CHECK:   linalg.generic {{.*}}ins(%[[C]] : tensor<100x64xi8>)
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {num_cols = 1 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "none"}>]> : !hal.device
  util.func public @pad_m(%x: tensor<100x64xi8>, %w: tensor<64x64xi8>) -> tensor<100x64xi32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i8
    %ea = tensor.empty() : tensor<100x64xi8>
    %a = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]} ins(%x : tensor<100x64xi8>) outs(%ea : tensor<100x64xi8>) {
    ^bb0(%in: i8, %out: i8):
      %0 = arith.addi %in, %c1 : i8
      linalg.yield %0 : i8
    } -> tensor<100x64xi8>
    %e = tensor.empty() : tensor<100x64xi32>
    %f = linalg.fill ins(%c0 : i32) outs(%e : tensor<100x64xi32>) -> tensor<100x64xi32>
    %mm = linalg.matmul {dispatch_creation.root_device = #npu} ins(%a, %w : tensor<100x64xi8>, tensor<64x64xi8>) outs(%f : tensor<100x64xi32>) -> tensor<100x64xi32>
    %q = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]} ins(%mm : tensor<100x64xi32>) outs(%ea : tensor<100x64xi8>) attrs = {dispatch_creation.fusable_devices = [#npu]} {
    ^bb0(%in: i32, %out: i8):
      %0 = arith.trunci %in : i32 to i8
      linalg.yield %0 : i8
    } -> tensor<100x64xi8>
    %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]} ins(%q : tensor<100x64xi8>) outs(%e : tensor<100x64xi32>) {
    ^bb0(%in: i8, %out: i32):
      %0 = arith.extsi %in : i8 to i32
      linalg.yield %0 : i32
    } -> tensor<100x64xi32>
    util.return %y : tensor<100x64xi32>
  }
}

// -----

// N = 20 with a constant weight and a per-column bias in the epilogue: the
// weight is zero-padded to 32x24 at compile time into a new global, the splat
// bias is recreated at 24 columns, and the result is cropped back to 20
// columns. With axes=m the root is left to the Flow pad pass untouched.

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#col = affine_map<(d0, d1) -> (d1)>
#npu = #hal.device.affinity<@npu>
// CHECK-LABEL: util.global private @__root_padded_constant_0 {{.*}}: tensor<32x24xi8>
// CHECK-LABEL: util.func public @pad_n_constant
//       CHECK:   %[[W:.+]] = util.global.load immutable @__root_padded_constant_0 : tensor<32x24xi8>
//       CHECK:   %[[B:.+]] = arith.constant dense<5> : tensor<24xi32>
//       CHECK:   %[[MM:.+]] = linalg.matmul {{.*}}ins(%arg0, %[[W]] : tensor<64x32xi8>, tensor<32x24xi8>) outs(%{{.+}} : tensor<64x24xi32>)
//       CHECK:   %[[Q:.+]] = linalg.generic {{.*}}ins(%[[MM]], %[[B]] : tensor<64x24xi32>, tensor<24xi32>) outs(%{{.+}} : tensor<64x24xi32>)
//       CHECK:   %[[C:.+]] = tensor.extract_slice %[[Q]][0, 0] [64, 20] [1, 1] : tensor<64x24xi32> to tensor<64x20xi32>
//       CHECK:   util.return %[[C]]
// MONLY-LABEL: util.func public @pad_n_constant
//       MONLY:   linalg.matmul {{.*}}outs(%{{.+}} : tensor<64x20xi32>)
//   MONLY-NOT:   tensor.extract_slice
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {num_cols = 1 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "none"}>]> : !hal.device
  util.func public @pad_n_constant(%x: tensor<64x32xi8>) -> tensor<64x20xi32> {
    %c0 = arith.constant 0 : i32
    %w = arith.constant dense<"0xFDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF00010203FDFEFF"> : tensor<32x20xi8>
    %bias = arith.constant dense<5> : tensor<20xi32>
    %e = tensor.empty() : tensor<64x20xi32>
    %f = linalg.fill ins(%c0 : i32) outs(%e : tensor<64x20xi32>) -> tensor<64x20xi32>
    %mm = linalg.matmul {dispatch_creation.root_device = #npu} ins(%x, %w : tensor<64x32xi8>, tensor<32x20xi8>) outs(%f : tensor<64x20xi32>) -> tensor<64x20xi32>
    %q = linalg.generic {indexing_maps = [#id2, #col, #id2], iterator_types = ["parallel", "parallel"]} ins(%mm, %bias : tensor<64x20xi32>, tensor<20xi32>) outs(%e : tensor<64x20xi32>) attrs = {dispatch_creation.fusable_devices = [#npu]} {
    ^bb0(%in: i32, %b: i32, %out: i32):
      %0 = arith.addi %in, %b : i32
      linalg.yield %0 : i32
    } -> tensor<64x20xi32>
    util.return %q : tensor<64x20xi32>
  }
}

// -----

// K = 40: both operands are inserted into zero fills of K = 64 (the extra
// products are zero), and the result keeps its shape: no crop.

#npu = #hal.device.affinity<@npu>
// CHECK-LABEL: util.func public @pad_k
//   CHECK-DAG:   %[[AP:.+]] = tensor.insert_slice %arg0 into %{{.+}}[0, 0] [64, 40] [1, 1] : tensor<64x40xi8> into tensor<64x64xi8>
//   CHECK-DAG:   %[[BP:.+]] = tensor.insert_slice %arg1 into %{{.+}}[0, 0] [40, 64] [1, 1] : tensor<40x64xi8> into tensor<64x64xi8>
//       CHECK:   %[[MM:.+]] = linalg.matmul {{.*}}ins(%[[AP]], %[[BP]] : tensor<64x64xi8>, tensor<64x64xi8>) outs(%{{.+}} : tensor<64x64xi32>)
//   CHECK-NOT:   tensor.extract_slice
//       CHECK:   util.return %[[MM]]
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {num_cols = 1 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "none"}>]> : !hal.device
  util.func public @pad_k(%x: tensor<64x40xi8>, %w: tensor<40x64xi8>) -> tensor<64x64xi32> {
    %c0 = arith.constant 0 : i32
    %e = tensor.empty() : tensor<64x64xi32>
    %f = linalg.fill ins(%c0 : i32) outs(%e : tensor<64x64xi32>) -> tensor<64x64xi32>
    %mm = linalg.matmul {dispatch_creation.root_device = #npu} ins(%x, %w : tensor<64x40xi8>, tensor<40x64xi8>) outs(%f : tensor<64x64xi32>) -> tensor<64x64xi32>
    util.return %mm : tensor<64x64xi32>
  }
}

// -----

// K = 40 with a zero point subtracted in the body: zeros would not leave the
// result unchanged, so the root is left to the Flow pad pass.

#a = affine_map<(m, n, k) -> (m, k)>
#b = affine_map<(m, n, k) -> (k, n)>
#c = affine_map<(m, n, k) -> (m, n)>
#npu = #hal.device.affinity<@npu>
// CHECK-LABEL: util.func public @k_zero_point
//   CHECK-NOT:   tensor.insert_slice
//       CHECK:   linalg.generic {{.*}}ins(%arg0, %arg1 : tensor<64x40xi8>, tensor<40x64xi8>)
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {num_cols = 1 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "none"}>]> : !hal.device
  util.func public @k_zero_point(%x: tensor<64x40xi8>, %w: tensor<40x64xi8>) -> tensor<64x64xi32> {
    %c0 = arith.constant 0 : i32
    %zp = arith.constant 3 : i32
    %e = tensor.empty() : tensor<64x64xi32>
    %f = linalg.fill ins(%c0 : i32) outs(%e : tensor<64x64xi32>) -> tensor<64x64xi32>
    %mm = linalg.generic {indexing_maps = [#a, #b, #c], iterator_types = ["parallel", "parallel", "reduction"]} ins(%x, %w : tensor<64x40xi8>, tensor<40x64xi8>) outs(%f : tensor<64x64xi32>) attrs = {dispatch_creation.root_device = #npu} {
    ^bb0(%in: i8, %in_0: i8, %out: i32):
      %0 = arith.extsi %in : i8 to i32
      %1 = arith.subi %0, %zp : i32
      %2 = arith.extsi %in_0 : i8 to i32
      %3 = arith.muli %1, %2 : i32
      %4 = arith.addi %out, %3 : i32
      linalg.yield %4 : i32
    } -> tensor<64x64xi32>
    util.return %mm : tensor<64x64xi32>
  }
}

// -----

// Attention: QK^T (M = N = 100, a generic with a transposed B) is padded on M
// and N and its scores are cropped back to 100x100 before the reduction over
// the keys, which so sees the logical shape (no padded key). PV (M = 100,
// K = 100) reads the reduction result inserted into a zero fill of 128x128
// (the padded keys multiply as zeros) and V inserted into a zero fill of
// K = 128.

#qa = affine_map<(h, s, t, d) -> (h, s, d)>
#qb = affine_map<(h, s, t, d) -> (h, t, d)>
#qc = affine_map<(h, s, t, d) -> (h, s, t)>
#id3 = affine_map<(h, s, t) -> (h, s, t)>
#row = affine_map<(h, s, t) -> (h, s)>
#npu = #hal.device.affinity<@npu>
// CHECK-LABEL: util.func public @attention
//   CHECK-DAG:   tensor.insert_slice %arg0 into %{{.+}}[0, 0, 0] [2, 100, 64] [1, 1, 1] : tensor<2x100x64xi8> into tensor<2x128x64xi8>
//   CHECK-DAG:   tensor.insert_slice %arg1 into %{{.+}}[0, 0, 0] [2, 100, 64] [1, 1, 1] : tensor<2x100x64xi8> into tensor<2x104x64xi8>
//   CHECK-DAG:   %[[V:.+]] = tensor.insert_slice %arg2 into %{{.+}}[0, 0, 0] [2, 100, 64] [1, 1, 1] : tensor<2x100x64xi8> into tensor<2x128x64xi8>
//       CHECK:   %[[S:.+]] = linalg.generic {{.*}}outs(%{{.+}} : tensor<2x128x104xi32>)
//       CHECK:   %[[Y:.+]] = linalg.generic {{.*}}ins(%[[S]] : tensor<2x128x104xi32>) outs(%{{.+}} : tensor<2x128x104xi8>)
//       CHECK:   %[[SC:.+]] = tensor.extract_slice %[[Y]][0, 0, 0] [2, 100, 100] [1, 1, 1] : tensor<2x128x104xi8> to tensor<2x100x100xi8>
//       CHECK:   %[[MX:.+]] = linalg.generic {{.*}}ins(%[[SC]] : tensor<2x100x100xi8>) outs(%{{.+}} : tensor<2x100xi8>)
//       CHECK:   %[[Z:.+]] = linalg.generic {{.*}}ins(%[[SC]], %[[MX]] : tensor<2x100x100xi8>, tensor<2x100xi8>)
//       CHECK:   %[[ZF:.+]] = linalg.fill ins(%{{.+}} : i8) outs(%{{.+}} : tensor<2x128x128xi8>)
//       CHECK:   %[[ZP:.+]] = tensor.insert_slice %[[Z]] into %[[ZF]][0, 0, 0] [2, 100, 100] [1, 1, 1]
//       CHECK:   %[[O:.+]] = linalg.batch_matmul {{.*}}ins(%[[ZP]], %[[V]] : tensor<2x128x128xi8>, tensor<2x128x64xi8>) outs(%{{.+}} : tensor<2x128x64xi32>)
//       CHECK:   %[[OC:.+]] = tensor.extract_slice %[[O]][0, 0, 0] [2, 100, 64] [1, 1, 1]
//       CHECK:   util.return %[[OC]]
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {num_cols = 1 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "none"}>]> : !hal.device
  util.func public @attention(%q: tensor<2x100x64xi8>, %k: tensor<2x100x64xi8>, %v: tensor<2x100x64xi8>) -> tensor<2x100x64xi32> {
    %c0 = arith.constant 0 : i32
    %cmin = arith.constant -128 : i8
    %e = tensor.empty() : tensor<2x100x100xi32>
    %f = linalg.fill ins(%c0 : i32) outs(%e : tensor<2x100x100xi32>) -> tensor<2x100x100xi32>
    %s = linalg.generic {indexing_maps = [#qa, #qb, #qc], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%q, %k : tensor<2x100x64xi8>, tensor<2x100x64xi8>) outs(%f : tensor<2x100x100xi32>) attrs = {dispatch_creation.root_device = #npu} {
    ^bb0(%a: i8, %b: i8, %o: i32):
      %0 = arith.extsi %a : i8 to i32
      %1 = arith.extsi %b : i8 to i32
      %2 = arith.muli %0, %1 : i32
      %3 = arith.addi %o, %2 : i32
      linalg.yield %3 : i32
    } -> tensor<2x100x100xi32>
    %eb = tensor.empty() : tensor<2x100x100xi8>
    %y = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%s : tensor<2x100x100xi32>) outs(%eb : tensor<2x100x100xi8>) attrs = {dispatch_creation.fusable_devices = [#npu]} {
    ^bb0(%in: i32, %o: i8):
      %0 = arith.trunci %in : i32 to i8
      linalg.yield %0 : i8
    } -> tensor<2x100x100xi8>
    %er = tensor.empty() : tensor<2x100xi8>
    %fr = linalg.fill ins(%cmin : i8) outs(%er : tensor<2x100xi8>) -> tensor<2x100xi8>
    %mx = linalg.generic {indexing_maps = [#id3, #row], iterator_types = ["parallel", "parallel", "reduction"]} ins(%y : tensor<2x100x100xi8>) outs(%fr : tensor<2x100xi8>) {
    ^bb0(%in: i8, %o: i8):
      %0 = arith.maxsi %in, %o : i8
      linalg.yield %0 : i8
    } -> tensor<2x100xi8>
    %z = linalg.generic {indexing_maps = [#id3, #row, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%y, %mx : tensor<2x100x100xi8>, tensor<2x100xi8>) outs(%eb : tensor<2x100x100xi8>) {
    ^bb0(%in: i8, %m: i8, %o: i8):
      %0 = arith.subi %in, %m : i8
      linalg.yield %0 : i8
    } -> tensor<2x100x100xi8>
    %eo = tensor.empty() : tensor<2x100x64xi32>
    %fo = linalg.fill ins(%c0 : i32) outs(%eo : tensor<2x100x64xi32>) -> tensor<2x100x64xi32>
    %o = linalg.batch_matmul {dispatch_creation.root_device = #npu} ins(%z, %v : tensor<2x100x100xi8>, tensor<2x100x64xi8>) outs(%fo : tensor<2x100x64xi32>) -> tensor<2x100x64xi32>
    util.return %o : tensor<2x100x64xi32>
  }
}

// -----

// Two padded roots in a row (M = 100). By default the second reads the crop
// of the first copied into a new zero fill; with reuse-padded it reads the
// first's 128-row result directly (its padded rows only reach cropped rows).
// With axes=m, the second root needs N padded and is left to the Flow pass,
// and so is the first, whose crop would be cloned into the second's dispatch.

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#npu = #hal.device.affinity<@npu>
// CHECK-LABEL: util.func public @chain
//       CHECK:   %[[M1:.+]] = linalg.matmul {{.*}}outs(%{{.+}} : tensor<128x64xi32>)
//       CHECK:   %[[T1:.+]] = linalg.generic {{.*}}ins(%[[M1]] : tensor<128x64xi32>) outs(%{{.+}} : tensor<128x64xi8>)
//       CHECK:   %[[C1:.+]] = tensor.extract_slice %[[T1]][0, 0] [100, 64] [1, 1]
//       CHECK:   %[[I2:.+]] = tensor.insert_slice %[[C1]] into %{{.+}}[0, 0] [100, 64] [1, 1] : tensor<100x64xi8> into tensor<128x64xi8>
//       CHECK:   linalg.matmul {{.*}}ins(%[[I2]], %{{.+}} : tensor<128x64xi8>, tensor<64x24xi8>)
// REUSE-LABEL: util.func public @chain
//       REUSE:   %[[M1:.+]] = linalg.matmul {{.*}}outs(%{{.+}} : tensor<128x64xi32>)
//       REUSE:   %[[T1:.+]] = linalg.generic {{.*}}ins(%[[M1]] : tensor<128x64xi32>) outs(%{{.+}} : tensor<128x64xi8>)
//       REUSE:   linalg.matmul {{.*}}ins(%[[T1]], %{{.+}} : tensor<128x64xi8>, tensor<64x24xi8>)
// MONLY-LABEL: util.func public @chain
//   MONLY-NOT:   tensor.insert_slice
//       MONLY:   util.return
// With reuse-zero-padded the first result's padded rows are provably zero (its
// input rows were inserted into a zero fill, the init is a zero fill and the
// epilogue maps 0 to 0), so the second root reads it directly as well; with
// reuse-limit=0 nothing is reused.
// ZERO-LABEL: util.func public @chain
//       ZERO:   %[[M1:.+]] = linalg.matmul {{.*}}outs(%{{.+}} : tensor<128x64xi32>)
//       ZERO:   %[[T1:.+]] = linalg.generic {{.*}}ins(%[[M1]] : tensor<128x64xi32>) outs(%{{.+}} : tensor<128x64xi8>)
//       ZERO:   linalg.matmul {{.*}}ins(%[[T1]], %{{.+}} : tensor<128x64xi8>, tensor<64x24xi8>)
// LIMIT0-LABEL: util.func public @chain
//       LIMIT0:   tensor.insert_slice %{{.+}} into %{{.+}}[0, 0] [100, 64] [1, 1] : tensor<100x64xi8> into tensor<128x64xi8>
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {num_cols = 1 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "none"}>]> : !hal.device
  util.func public @chain(%x: tensor<100x64xi8>, %w: tensor<64x64xi8>, %w2: tensor<64x20xi8>) -> tensor<100x20xi32> {
    %c0 = arith.constant 0 : i32
    %e = tensor.empty() : tensor<100x64xi32>
    %f = linalg.fill ins(%c0 : i32) outs(%e : tensor<100x64xi32>) -> tensor<100x64xi32>
    %m1 = linalg.matmul {dispatch_creation.root_device = #npu} ins(%x, %w : tensor<100x64xi8>, tensor<64x64xi8>) outs(%f : tensor<100x64xi32>) -> tensor<100x64xi32>
    %eb = tensor.empty() : tensor<100x64xi8>
    %t1 = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]} ins(%m1 : tensor<100x64xi32>) outs(%eb : tensor<100x64xi8>) attrs = {dispatch_creation.fusable_devices = [#npu]} {
    ^bb0(%in: i32, %out: i8):
      %0 = arith.trunci %in : i32 to i8
      linalg.yield %0 : i8
    } -> tensor<100x64xi8>
    %e2 = tensor.empty() : tensor<100x20xi32>
    %f2 = linalg.fill ins(%c0 : i32) outs(%e2 : tensor<100x20xi32>) -> tensor<100x20xi32>
    %m2 = linalg.matmul {dispatch_creation.root_device = #npu} ins(%t1, %w2 : tensor<100x64xi8>, tensor<64x20xi8>) outs(%f2 : tensor<100x20xi32>) -> tensor<100x20xi32>
    util.return %m2 : tensor<100x20xi32>
  }
}

// -----

// As @chain, but the epilogue adds 1: the padded rows of the first result are
// 1, not 0. reuse-padded still reads them (M only, any value), reuse-zero-padded
// copies the crop into a zero fill.

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#npu = #hal.device.affinity<@npu>
// REUSE-LABEL: util.func public @chain_bias
//       REUSE:   %[[T1:.+]] = linalg.generic {{.*}} outs(%{{.+}} : tensor<128x64xi8>)
//       REUSE:   linalg.matmul {{.*}}ins(%[[T1]], %{{.+}} : tensor<128x64xi8>, tensor<64x24xi8>)
// ZERO-LABEL: util.func public @chain_bias
//       ZERO:   %[[T1:.+]] = linalg.generic {{.*}} outs(%{{.+}} : tensor<128x64xi8>)
//       ZERO:   %[[C1:.+]] = tensor.extract_slice %[[T1]][0, 0] [100, 64] [1, 1]
//       ZERO:   %[[I2:.+]] = tensor.insert_slice %[[C1]] into %{{.+}}[0, 0] [100, 64] [1, 1] : tensor<100x64xi8> into tensor<128x64xi8>
//       ZERO:   linalg.matmul {{.*}}ins(%[[I2]], %{{.+}} : tensor<128x64xi8>, tensor<64x24xi8>)
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {num_cols = 1 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "none"}>]> : !hal.device
  util.func public @chain_bias(%x: tensor<100x64xi8>, %w: tensor<64x64xi8>, %w2: tensor<64x20xi8>) -> tensor<100x20xi32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i8
    %e = tensor.empty() : tensor<100x64xi32>
    %f = linalg.fill ins(%c0 : i32) outs(%e : tensor<100x64xi32>) -> tensor<100x64xi32>
    %m1 = linalg.matmul {dispatch_creation.root_device = #npu} ins(%x, %w : tensor<100x64xi8>, tensor<64x64xi8>) outs(%f : tensor<100x64xi32>) -> tensor<100x64xi32>
    %eb = tensor.empty() : tensor<100x64xi8>
    %t1 = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]} ins(%m1 : tensor<100x64xi32>) outs(%eb : tensor<100x64xi8>) attrs = {dispatch_creation.fusable_devices = [#npu]} {
    ^bb0(%in: i32, %out: i8):
      %0 = arith.trunci %in : i32 to i8
      %1 = arith.addi %0, %c1 : i8
      linalg.yield %1 : i8
    } -> tensor<100x64xi8>
    %e2 = tensor.empty() : tensor<100x20xi32>
    %f2 = linalg.fill ins(%c0 : i32) outs(%e2 : tensor<100x20xi32>) -> tensor<100x20xi32>
    %m2 = linalg.matmul {dispatch_creation.root_device = #npu} ins(%t1, %w2 : tensor<100x64xi8>, tensor<64x20xi8>) outs(%f2 : tensor<100x20xi32>) -> tensor<100x20xi32>
    util.return %m2 : tensor<100x20xi32>
  }
}

// -----

// The crop is moved below a collapse_shape that only folds unit dims (as the
// ViT QKᵀ result, 12x1x224x1x200, collapsed to 12x224x200 for the softmax):
// the padded result is collapsed and the slice reads the collapsed value, so
// the slice can be cloned into the consumer's dispatch instead of becoming a
// copy dispatch of its own.

#ma = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#mb = affine_map<(d0, d1, d2, d3) -> (d3, d2)>
#mc = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
#id2 = affine_map<(d0, d1) -> (d0, d1)>
#npu = #hal.device.affinity<@npu>
// CHECK-LABEL: util.func public @crop_below_unit_collapse
//       CHECK:   %[[MM:.+]] = linalg.generic {{.*}}outs(%{{.+}} : tensor<1x128x64xi32>)
//       CHECK:   %[[COL:.+]] = tensor.collapse_shape %[[MM]] {{\[}}[0, 1], [2]] : tensor<1x128x64xi32> into tensor<128x64xi32>
//       CHECK:   %[[C:.+]] = tensor.extract_slice %[[COL]][0, 0] [100, 64] [1, 1] : tensor<128x64xi32> to tensor<100x64xi32>
//   CHECK-NOT:   tensor.collapse_shape
//       CHECK:   linalg.generic {{.*}}ins(%[[C]] : tensor<100x64xi32>)
module {
  util.global private @npu = #hal.device.target<"amdxdna", [#hal.executable.target<"amd-aie", "amdaie-pdi-fb", {num_cols = 1 : i32, num_rows = 4 : i32, target_device = "npu4", ukernels = "none"}>]> : !hal.device
  util.func public @crop_below_unit_collapse(%a: tensor<1x100x64xi8>, %w: tensor<64x64xi8>) -> tensor<100x64xi32> {
    %c0 = arith.constant 0 : i32
    %e = tensor.empty() : tensor<1x100x64xi32>
    %f = linalg.fill ins(%c0 : i32) outs(%e : tensor<1x100x64xi32>) -> tensor<1x100x64xi32>
    %mm = linalg.generic {indexing_maps = [#ma, #mb, #mc], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%a, %w : tensor<1x100x64xi8>, tensor<64x64xi8>) outs(%f : tensor<1x100x64xi32>) attrs = {dispatch_creation.root_device = #npu} {
    ^bb0(%in: i8, %in_0: i8, %out: i32):
      %0 = arith.extsi %in : i8 to i32
      %1 = arith.extsi %in_0 : i8 to i32
      %2 = arith.muli %0, %1 : i32
      %3 = arith.addi %out, %2 : i32
      linalg.yield %3 : i32
    } -> tensor<1x100x64xi32>
    %col = tensor.collapse_shape %mm [[0, 1], [2]] : tensor<1x100x64xi32> into tensor<100x64xi32>
    %e2 = tensor.empty() : tensor<100x64xi32>
    %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]} ins(%col : tensor<100x64xi32>) outs(%e2 : tensor<100x64xi32>) {
    ^bb0(%in: i32, %out: i32):
      %0 = arith.addi %in, %in : i32
      linalg.yield %0 : i32
    } -> tensor<100x64xi32>
    util.return %y : tensor<100x64xi32>
  }
}
