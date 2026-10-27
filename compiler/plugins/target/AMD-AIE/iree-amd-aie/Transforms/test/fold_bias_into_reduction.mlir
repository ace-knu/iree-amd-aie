// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-amdaie-fold-bias-into-reduction)' %s | FileCheck %s

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#col = affine_map<(d0, d1) -> (d1)>
#npu = #hal.device.affinity<@npu>

// int8 linear + bias on the NPU, with the requantize/dequantize round trip
// (same scale and zero point) before the bias add. Bias in acc units
// (s_acc = 0.01): [50, -100, 300, 0, 2, -254], max 300 -> 3 rows of 1 in K,
// rounded up so K = 8 + 24 = 32 (the reduction tile); the weight gets rows
// [50 -100 127 0 2 -127], [0 0 127 0 0 -127], [0 0 46 0 0 0], then zeros
// (checked by decoding the resource blob).
// The round trip is dropped and the epilogue reads the accumulator only.
// CHECK-LABEL: util.func public @int8_linear_bias
//       CHECK:   %[[X:.+]] = linalg.generic
//       CHECK:   %[[ONE:.+]] = arith.constant 1 : i8
//       CHECK:   %[[PAD:.+]] = tensor.pad %[[X]] low[0, 0] high[0, 24]
//       CHECK:     tensor.yield %[[ONE]] : i8
//       CHECK:   } {dispatch_creation.fusable_devices = [#hal.device.affinity<@npu>]} : tensor<4x8xi8> to tensor<4x32xi8>
//       CHECK:   %[[W:.+]] = arith.constant dense_resource<__amdaie_bias_folded_weight{{.*}}> : tensor<32x6xi8>
//       CHECK:   %[[MM:.+]] = linalg.matmul {{.*}}ins(%[[PAD]], %[[W]] : tensor<4x32xi8>, tensor<32x6xi8>)
//       CHECK:   %[[EPI:.+]] = linalg.generic
//  CHECK-SAME:       ins(%[[MM]] : tensor<4x6xi32>)
//  CHECK-SAME:       dispatch_creation.fusable_devices
//       CHECK:   ^bb0(%[[ACC:.+]]: i32, %{{.+}}: i8):
//       CHECK:     %[[F:.+]] = arith.sitofp %[[ACC]] : i32 to f32
//       CHECK:     %[[S:.+]] = arith.mulf %[[F]], %{{.+}} : f32
//       CHECK:     arith.divf %[[S]], %{{.+}} : f32
//   CHECK-NOT:   linalg.generic
//       CHECK:   util.return %[[EPI]]
util.func public @int8_linear_bias(%xin: tensor<4x8xi8>) -> tensor<4x6xi8> {
  %xe = tensor.empty() : tensor<4x8xi8>
  %x = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%xin : tensor<4x8xi8>) outs(%xe : tensor<4x8xi8>) {
  ^bb0(%in: i8, %out: i8):
    linalg.yield %in : i8
  } -> tensor<4x8xi8>
  %w = arith.constant dense<1> : tensor<8x6xi8>
  %bias = arith.constant dense<[0.5, -1.0, 3.0, 0.0, 0.02, -2.54]> : tensor<6xf32>
  %c0 = arith.constant 0 : i32
  %s_acc = arith.constant 0.01 : f32
  %s1 = arith.constant 0.05 : f32
  %s2 = arith.constant 0.07 : f32
  %zp = arith.constant 0.0 : f32
  %lo = arith.constant -128.0 : f32
  %hi = arith.constant 127.0 : f32
  %e = tensor.empty() : tensor<4x6xi32>
  %f = linalg.fill ins(%c0 : i32) outs(%e : tensor<4x6xi32>) -> tensor<4x6xi32>
  %mm = linalg.matmul {dispatch_creation.root_device = #npu} ins(%x, %w : tensor<4x8xi8>, tensor<8x6xi8>) outs(%f : tensor<4x6xi32>) -> tensor<4x6xi32>
  %ei = tensor.empty() : tensor<4x6xi8>
  %q1 = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]} ins(%mm : tensor<4x6xi32>) outs(%ei : tensor<4x6xi8>) attrs = {dispatch_creation.fusable_devices = [#npu]} {
  ^bb0(%in: i32, %out: i8):
    %0 = arith.sitofp %in : i32 to f32
    %1 = arith.mulf %0, %s_acc : f32
    %2 = arith.divf %1, %s1 : f32
    %3 = math.roundeven %2 : f32
    %4 = arith.addf %3, %zp : f32
    %5 = arith.maximumf %4, %lo : f32
    %6 = arith.minimumf %5, %hi : f32
    %7 = arith.fptosi %6 : f32 to i8
    linalg.yield %7 : i8
  } -> tensor<4x6xi8>
  %y = linalg.generic {indexing_maps = [#col, #id2, #id2], iterator_types = ["parallel", "parallel"]} ins(%bias, %q1 : tensor<6xf32>, tensor<4x6xi8>) outs(%ei : tensor<4x6xi8>) attrs = {dispatch_creation.fusable_devices = [#npu]} {
  ^bb0(%b: f32, %in: i8, %out: i8):
    %0 = arith.sitofp %in : i8 to f32
    %1 = arith.mulf %0, %s1 : f32
    %2 = arith.addf %b, %1 : f32
    %3 = arith.divf %2, %s2 : f32
    %4 = math.roundeven %3 : f32
    %5 = arith.addf %4, %zp : f32
    %6 = arith.maximumf %5, %lo : f32
    %7 = arith.minimumf %6, %hi : f32
    %8 = arith.fptosi %7 : f32 to i8
    linalg.yield %8 : i8
  } -> tensor<4x6xi8>
  util.return %y : tensor<4x6xi8>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#col = affine_map<(d0, d1) -> (d1)>
#npu = #hal.device.affinity<@npu>

// f32 linear + bias: one row of 1 in K (K rounded up to 32), the bias add
// disappears.
// CHECK-LABEL: util.func public @f32_linear_bias
//       CHECK:   %[[PAD:.+]] = tensor.pad
//       CHECK:   } {{.*}} : tensor<4x8xf32> to tensor<4x32xf32>
//       CHECK:   %[[MM:.+]] = linalg.matmul {{.*}}ins(%[[PAD]], %{{.+}} : tensor<4x32xf32>, tensor<32x6xf32>)
//       CHECK:   linalg.generic
//  CHECK-SAME:       ins(%[[MM]] : tensor<4x6xf32>)
//       CHECK:   ^bb0(%[[ACC:.+]]: f32, %{{.+}}: f32):
//       CHECK:     arith.maximumf %[[ACC]]
util.func public @f32_linear_bias(%xin: tensor<4x8xf32>) -> tensor<4x6xf32> {
  %xe = tensor.empty() : tensor<4x8xf32>
  %x = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%xin : tensor<4x8xf32>) outs(%xe : tensor<4x8xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  } -> tensor<4x8xf32>
  %w = arith.constant dense<0.5> : tensor<8x6xf32>
  %bias = arith.constant dense<[0.5, -1.0, 3.0, 0.0, 0.02, -2.54]> : tensor<6xf32>
  %c0 = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<4x6xf32>
  %f = linalg.fill ins(%c0 : f32) outs(%e : tensor<4x6xf32>) -> tensor<4x6xf32>
  %mm = linalg.matmul {dispatch_creation.root_device = #npu} ins(%x, %w : tensor<4x8xf32>, tensor<8x6xf32>) outs(%f : tensor<4x6xf32>) -> tensor<4x6xf32>
  %y = linalg.generic {indexing_maps = [#id2, #col, #id2], iterator_types = ["parallel", "parallel"]} ins(%mm, %bias : tensor<4x6xf32>, tensor<6xf32>) outs(%e : tensor<4x6xf32>) attrs = {dispatch_creation.fusable_devices = [#npu]} {
  ^bb0(%in: f32, %b: f32, %out: f32):
    %0 = arith.addf %in, %b : f32
    %1 = arith.maximumf %0, %c0 : f32
    linalg.yield %1 : f32
  } -> tensor<4x6xf32>
  util.return %y : tensor<4x6xf32>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#col = affine_map<(d0, d1) -> (d1)>
#npu = #hal.device.affinity<@npu>

// Not folded: the epilogue is not allowed on the NPU (no fusable_devices), so
// the bias would not be an input of the NPU dispatch.
// CHECK-LABEL: util.func public @epilogue_not_on_npu
//   CHECK-NOT:   tensor.pad
//       CHECK:   linalg.matmul {{.*}}tensor<4x8xf32>, tensor<8x6xf32>
util.func public @epilogue_not_on_npu(%x: tensor<4x8xf32>) -> tensor<4x6xf32> {
  %w = arith.constant dense<0.5> : tensor<8x6xf32>
  %bias = arith.constant dense<1.0> : tensor<6xf32>
  %c0 = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<4x6xf32>
  %f = linalg.fill ins(%c0 : f32) outs(%e : tensor<4x6xf32>) -> tensor<4x6xf32>
  %mm = linalg.matmul {dispatch_creation.root_device = #npu} ins(%x, %w : tensor<4x8xf32>, tensor<8x6xf32>) outs(%f : tensor<4x6xf32>) -> tensor<4x6xf32>
  %y = linalg.generic {indexing_maps = [#id2, #col, #id2], iterator_types = ["parallel", "parallel"]} ins(%mm, %bias : tensor<4x6xf32>, tensor<6xf32>) outs(%e : tensor<4x6xf32>) {
  ^bb0(%in: f32, %b: f32, %out: f32):
    %0 = arith.addf %in, %b : f32
    linalg.yield %0 : f32
  } -> tensor<4x6xf32>
  util.return %y : tensor<4x6xf32>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#col = affine_map<(d0, d1) -> (d1)>
#npu = #hal.device.affinity<@npu>

// The epilogue also reads a residual (added after the bias): the bias is
// folded and the residual stays an input of the epilogue, after the
// accumulator. Whether the NPU dispatch can take it is decided later
// (iree-amdaie-limit-fused-inputs).
// CHECK-LABEL: util.func public @epilogue_with_residual
//  CHECK-SAME:     %{{.+}}: tensor<4x8xf32>, %[[R:.+]]: tensor<4x6xf32>
//       CHECK:   %[[PAD:.+]] = tensor.pad
//       CHECK:   %[[MM:.+]] = linalg.matmul {{.*}}ins(%[[PAD]], %{{.+}} : tensor<4x32xf32>, tensor<32x6xf32>)
//       CHECK:   %[[EPI:.+]] = linalg.generic
//  CHECK-SAME:       ins(%[[MM]], %[[R]] : tensor<4x6xf32>, tensor<4x6xf32>)
//       CHECK:   ^bb0(%[[ACC:.+]]: f32, %[[RES:.+]]: f32, %{{.+}}: f32):
//       CHECK:     %[[SUM:.+]] = arith.addf %[[ACC]], %[[RES]] : f32
//       CHECK:     linalg.yield %[[SUM]]
//       CHECK:   util.return %[[EPI]]
util.func public @epilogue_with_residual(%xin: tensor<4x8xf32>, %r: tensor<4x6xf32>) -> tensor<4x6xf32> {
  %xe = tensor.empty() : tensor<4x8xf32>
  %x = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]} ins(%xin : tensor<4x8xf32>) outs(%xe : tensor<4x8xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  } -> tensor<4x8xf32>
  %w = arith.constant dense<0.5> : tensor<8x6xf32>
  %bias = arith.constant dense<1.0> : tensor<6xf32>
  %c0 = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<4x6xf32>
  %f = linalg.fill ins(%c0 : f32) outs(%e : tensor<4x6xf32>) -> tensor<4x6xf32>
  %mm = linalg.matmul {dispatch_creation.root_device = #npu} ins(%x, %w : tensor<4x8xf32>, tensor<8x6xf32>) outs(%f : tensor<4x6xf32>) -> tensor<4x6xf32>
  %y = linalg.generic {indexing_maps = [#id2, #col, #id2, #id2], iterator_types = ["parallel", "parallel"]} ins(%mm, %bias, %r : tensor<4x6xf32>, tensor<6xf32>, tensor<4x6xf32>) outs(%e : tensor<4x6xf32>) attrs = {dispatch_creation.fusable_devices = [#npu]} {
  ^bb0(%in: f32, %b: f32, %res: f32, %out: f32):
    %0 = arith.addf %in, %b : f32
    %1 = arith.addf %0, %res : f32
    linalg.yield %1 : f32
  } -> tensor<4x6xf32>
  util.return %y : tensor<4x6xf32>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#col = affine_map<(d0, d1) -> (d1)>
#npu = #hal.device.affinity<@npu>

// Not folded: the i8 generic and the dequantization use different scales, so
// they are not a round trip that can be dropped.
// CHECK-LABEL: util.func public @int8_not_a_round_trip
//   CHECK-NOT:   tensor.pad
//       CHECK:   linalg.matmul {{.*}}tensor<4x8xi8>, tensor<8x6xi8>
util.func public @int8_not_a_round_trip(%x: tensor<4x8xi8>) -> tensor<4x6xi8> {
  %w = arith.constant dense<1> : tensor<8x6xi8>
  %bias = arith.constant dense<0.5> : tensor<6xf32>
  %c0 = arith.constant 0 : i32
  %s_acc = arith.constant 0.01 : f32
  %s1 = arith.constant 0.05 : f32
  %s1b = arith.constant 0.06 : f32
  %lo = arith.constant -128.0 : f32
  %hi = arith.constant 127.0 : f32
  %e = tensor.empty() : tensor<4x6xi32>
  %f = linalg.fill ins(%c0 : i32) outs(%e : tensor<4x6xi32>) -> tensor<4x6xi32>
  %mm = linalg.matmul {dispatch_creation.root_device = #npu} ins(%x, %w : tensor<4x8xi8>, tensor<8x6xi8>) outs(%f : tensor<4x6xi32>) -> tensor<4x6xi32>
  %ei = tensor.empty() : tensor<4x6xi8>
  %ef = tensor.empty() : tensor<4x6xf32>
  %q1 = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]} ins(%mm : tensor<4x6xi32>) outs(%ei : tensor<4x6xi8>) attrs = {dispatch_creation.fusable_devices = [#npu]} {
  ^bb0(%in: i32, %out: i8):
    %0 = arith.sitofp %in : i32 to f32
    %1 = arith.mulf %0, %s_acc : f32
    %2 = arith.divf %1, %s1 : f32
    %3 = math.roundeven %2 : f32
    %5 = arith.maximumf %3, %lo : f32
    %6 = arith.minimumf %5, %hi : f32
    %7 = arith.fptosi %6 : f32 to i8
    linalg.yield %7 : i8
  } -> tensor<4x6xi8>
  %y = linalg.generic {indexing_maps = [#col, #id2, #id2], iterator_types = ["parallel", "parallel"]} ins(%bias, %q1 : tensor<6xf32>, tensor<4x6xi8>) outs(%ef : tensor<4x6xf32>) attrs = {dispatch_creation.fusable_devices = [#npu]} {
  ^bb0(%b: f32, %in: i8, %out: f32):
    %0 = arith.sitofp %in : i8 to f32
    %1 = arith.mulf %0, %s1b : f32
    %2 = arith.addf %b, %1 : f32
    linalg.yield %2 : f32
  } -> tensor<4x6xf32>
  %z = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]} ins(%y : tensor<4x6xf32>) outs(%ei : tensor<4x6xi8>) {
  ^bb0(%in: f32, %out: i8):
    %0 = arith.fptosi %in : f32 to i8
    linalg.yield %0 : i8
  } -> tensor<4x6xi8>
  util.return %z : tensor<4x6xi8>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#col = affine_map<(d0, d1) -> (d1)>
#npu = #hal.device.affinity<@npu>

// bf16 weights (f32 model demoted to bf16): folded like f32, the bias row
// rounded to bf16 (as the demoted weights are).
// CHECK-LABEL: util.func public @bf16_weights
//       CHECK:   %[[PAD:.+]] = tensor.pad
//       CHECK:     tensor.yield %{{.+}} : bf16
//       CHECK:   } {{.*}} : tensor<4x8xbf16> to tensor<4x32xbf16>
//       CHECK:   %[[MM:.+]] = linalg.matmul {{.*}}ins(%[[PAD]], %{{.+}} : tensor<4x32xbf16>, tensor<32x6xbf16>) outs(%{{.+}} : tensor<4x6xf32>)
//       CHECK:   linalg.generic
//  CHECK-SAME:       ins(%[[MM]] : tensor<4x6xf32>)
//   CHECK-NOT:     arith.addf
//       CHECK:     arith.truncf
util.func public @bf16_weights(%xin: tensor<4x8xf32>) -> tensor<4x6xbf16> {
  %xe = tensor.empty() : tensor<4x8xbf16>
  %x = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%xin : tensor<4x8xf32>) outs(%xe : tensor<4x8xbf16>) {
  ^bb0(%in: f32, %out: bf16):
    %t = arith.truncf %in : f32 to bf16
    linalg.yield %t : bf16
  } -> tensor<4x8xbf16>
  %w = arith.constant dense<0.5> : tensor<8x6xbf16>
  %bias = arith.constant dense<[0.5, -1.0, 3.0, 0.0, 1.00390625, -2.54]> : tensor<6xf32>
  %c0 = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<4x6xf32>
  %ye = tensor.empty() : tensor<4x6xbf16>
  %f = linalg.fill ins(%c0 : f32) outs(%e : tensor<4x6xf32>) -> tensor<4x6xf32>
  %mm = linalg.matmul {dispatch_creation.root_device = #npu} ins(%x, %w : tensor<4x8xbf16>, tensor<8x6xbf16>) outs(%f : tensor<4x6xf32>) -> tensor<4x6xf32>
  %y = linalg.generic {indexing_maps = [#id2, #col, #id2], iterator_types = ["parallel", "parallel"]} ins(%mm, %bias : tensor<4x6xf32>, tensor<6xf32>) outs(%ye : tensor<4x6xbf16>) attrs = {dispatch_creation.fusable_devices = [#npu]} {
  ^bb0(%in: f32, %b: f32, %out: bf16):
    %0 = arith.addf %in, %b : f32
    %1 = arith.truncf %0 : f32 to bf16
    linalg.yield %1 : bf16
  } -> tensor<4x6xbf16>
  util.return %y : tensor<4x6xbf16>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#col = affine_map<(d0, d1) -> (d1)>
#npu = #hal.device.affinity<@npu>

// The weight is a reshaped constant (e.g. a flattened conv kernel): read
// through the reshape, whose element order is the constant's.
// CHECK-LABEL: util.func public @weight_behind_reshape
//       CHECK:   linalg.matmul {{.*}}tensor<4x32xf32>, tensor<32x6xf32>
util.func public @weight_behind_reshape(%xin: tensor<4x8xf32>) -> tensor<4x6xf32> {
  %xe = tensor.empty() : tensor<4x8xf32>
  %x = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%xin : tensor<4x8xf32>) outs(%xe : tensor<4x8xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  } -> tensor<4x8xf32>
  %w4 = arith.constant dense<0.5> : tensor<2x4x6xf32>
  %w = tensor.collapse_shape %w4 [[0, 1], [2]] : tensor<2x4x6xf32> into tensor<8x6xf32>
  %bias = arith.constant dense<1.0> : tensor<6xf32>
  %c0 = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<4x6xf32>
  %f = linalg.fill ins(%c0 : f32) outs(%e : tensor<4x6xf32>) -> tensor<4x6xf32>
  %mm = linalg.matmul {dispatch_creation.root_device = #npu} ins(%x, %w : tensor<4x8xf32>, tensor<8x6xf32>) outs(%f : tensor<4x6xf32>) -> tensor<4x6xf32>
  %y = linalg.generic {indexing_maps = [#id2, #col, #id2], iterator_types = ["parallel", "parallel"]} ins(%mm, %bias : tensor<4x6xf32>, tensor<6xf32>) outs(%e : tensor<4x6xf32>) attrs = {dispatch_creation.fusable_devices = [#npu]} {
  ^bb0(%in: f32, %b: f32, %out: f32):
    %0 = arith.addf %in, %b : f32
    linalg.yield %0 : f32
  } -> tensor<4x6xf32>
  util.return %y : tensor<4x6xf32>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#col = affine_map<(d0, d1) -> (d1)>
#npu = #hal.device.affinity<@npu>

// The weight is an immutable global with an initial value (e.g. hoisted by
// const-eval), behind a reshape.
util.global private @hoisted_w = dense<0.5> : tensor<2x4x6xf32>
// CHECK-LABEL: util.func public @weight_in_global
//       CHECK:   linalg.matmul {{.*}}tensor<4x32xf32>, tensor<32x6xf32>
util.func public @weight_in_global(%xin: tensor<4x8xf32>) -> tensor<4x6xf32> {
  %xe = tensor.empty() : tensor<4x8xf32>
  %x = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%xin : tensor<4x8xf32>) outs(%xe : tensor<4x8xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  } -> tensor<4x8xf32>
  %w4 = util.global.load immutable @hoisted_w : tensor<2x4x6xf32>
  %w = tensor.collapse_shape %w4 [[0, 1], [2]] : tensor<2x4x6xf32> into tensor<8x6xf32>
  %bias = arith.constant dense<1.0> : tensor<6xf32>
  %c0 = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<4x6xf32>
  %f = linalg.fill ins(%c0 : f32) outs(%e : tensor<4x6xf32>) -> tensor<4x6xf32>
  %mm = linalg.matmul {dispatch_creation.root_device = #npu} ins(%x, %w : tensor<4x8xf32>, tensor<8x6xf32>) outs(%f : tensor<4x6xf32>) -> tensor<4x6xf32>
  %y = linalg.generic {indexing_maps = [#id2, #col, #id2], iterator_types = ["parallel", "parallel"]} ins(%mm, %bias : tensor<4x6xf32>, tensor<6xf32>) outs(%e : tensor<4x6xf32>) attrs = {dispatch_creation.fusable_devices = [#npu]} {
  ^bb0(%in: f32, %b: f32, %out: f32):
    %0 = arith.addf %in, %b : f32
    linalg.yield %0 : f32
  } -> tensor<4x6xf32>
  util.return %y : tensor<4x6xf32>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#col = affine_map<(d0, d1) -> (d1)>
#npu = #hal.device.affinity<@npu>

// Not folded: the activation has no producing op to pad it in (a function
// argument here; also an im2col flattened into K), so the pad would be a
// dispatch of its own.
// CHECK-LABEL: util.func public @activation_without_producer
//   CHECK-NOT:   tensor.pad
//       CHECK:   linalg.matmul {{.*}}tensor<4x8xf32>, tensor<8x6xf32>
util.func public @activation_without_producer(%x: tensor<4x8xf32>) -> tensor<4x6xf32> {
  %w = arith.constant dense<0.5> : tensor<8x6xf32>
  %bias = arith.constant dense<1.0> : tensor<6xf32>
  %c0 = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<4x6xf32>
  %f = linalg.fill ins(%c0 : f32) outs(%e : tensor<4x6xf32>) -> tensor<4x6xf32>
  %mm = linalg.matmul {dispatch_creation.root_device = #npu} ins(%x, %w : tensor<4x8xf32>, tensor<8x6xf32>) outs(%f : tensor<4x6xf32>) -> tensor<4x6xf32>
  %y = linalg.generic {indexing_maps = [#id2, #col, #id2], iterator_types = ["parallel", "parallel"]} ins(%mm, %bias : tensor<4x6xf32>, tensor<6xf32>) outs(%e : tensor<4x6xf32>) attrs = {dispatch_creation.fusable_devices = [#npu]} {
  ^bb0(%in: f32, %b: f32, %out: f32):
    %0 = arith.addf %in, %b : f32
    linalg.yield %0 : f32
  } -> tensor<4x6xf32>
  util.return %y : tensor<4x6xf32>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#col = affine_map<(d0, d1) -> (d1)>
#npu = #hal.device.affinity<@npu>

// Two contractions in a chain: the first one's epilogue is the second one's
// activation (e.g. FC1 -> FC2). The first is folded; the second is not, as
// its pad would join the first one's NPU dispatch, which the NPU codegen
// does not handle.
// CHECK-LABEL: util.func public @chained_candidates
//       CHECK:   %[[MM1:.+]] = linalg.matmul {{.*}}tensor<4x32xf32>, tensor<32x6xf32>
//       CHECK:   %[[EPI1:.+]] = linalg.generic {{.*}}ins(%[[MM1]] : tensor<4x6xf32>)
//   CHECK-NOT:   tensor.pad
//       CHECK:   linalg.matmul {{.*}}ins(%[[EPI1]], %{{.+}} : tensor<4x6xf32>, tensor<6x5xf32>)
util.func public @chained_candidates(%xin: tensor<4x8xf32>) -> tensor<4x5xf32> {
  %xe = tensor.empty() : tensor<4x8xf32>
  %x = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]} ins(%xin : tensor<4x8xf32>) outs(%xe : tensor<4x8xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  } -> tensor<4x8xf32>
  %w1 = arith.constant dense<0.5> : tensor<8x6xf32>
  %b1 = arith.constant dense<1.0> : tensor<6xf32>
  %w2 = arith.constant dense<0.25> : tensor<6x5xf32>
  %b2 = arith.constant dense<2.0> : tensor<5xf32>
  %c0 = arith.constant 0.0 : f32
  %e1 = tensor.empty() : tensor<4x6xf32>
  %f1 = linalg.fill ins(%c0 : f32) outs(%e1 : tensor<4x6xf32>) -> tensor<4x6xf32>
  %mm1 = linalg.matmul {dispatch_creation.root_device = #npu} ins(%x, %w1 : tensor<4x8xf32>, tensor<8x6xf32>) outs(%f1 : tensor<4x6xf32>) -> tensor<4x6xf32>
  %y1 = linalg.generic {indexing_maps = [#id2, #col, #id2], iterator_types = ["parallel", "parallel"]} ins(%mm1, %b1 : tensor<4x6xf32>, tensor<6xf32>) outs(%e1 : tensor<4x6xf32>) attrs = {dispatch_creation.fusable_devices = [#npu]} {
  ^bb0(%in: f32, %b: f32, %out: f32):
    %0 = arith.addf %in, %b : f32
    linalg.yield %0 : f32
  } -> tensor<4x6xf32>
  %e2 = tensor.empty() : tensor<4x5xf32>
  %f2 = linalg.fill ins(%c0 : f32) outs(%e2 : tensor<4x5xf32>) -> tensor<4x5xf32>
  %mm2 = linalg.matmul {dispatch_creation.root_device = #npu} ins(%y1, %w2 : tensor<4x6xf32>, tensor<6x5xf32>) outs(%f2 : tensor<4x5xf32>) -> tensor<4x5xf32>
  %y2 = linalg.generic {indexing_maps = [#id2, #col, #id2], iterator_types = ["parallel", "parallel"]} ins(%mm2, %b2 : tensor<4x5xf32>, tensor<5xf32>) outs(%e2 : tensor<4x5xf32>) attrs = {dispatch_creation.fusable_devices = [#npu]} {
  ^bb0(%in: f32, %b: f32, %out: f32):
    %0 = arith.addf %in, %b : f32
    linalg.yield %0 : f32
  } -> tensor<4x5xf32>
  util.return %y2 : tensor<4x5xf32>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#col = affine_map<(d0, d1) -> (d1)>
#row = affine_map<(d0, d1) -> (d0)>
#npu = #hal.device.affinity<@npu>

// The activation is produced by an elementwise op (a LayerNorm's last step)
// that reads an NPU contraction's epilogue and also a host reduction's
// result: it joins the reduction's dispatch, not the NPU one, so the pad can
// go after it and the second contraction is folded (K 6 -> 32).
// CHECK-LABEL: util.func public @activation_after_host_root
//       CHECK:   %[[NORM:.+]] = linalg.generic {{.*}}ins(%{{.+}}, %{{.+}} : tensor<4x6xf32>, tensor<4xf32>)
//       CHECK:   tensor.pad %[[NORM]] low[0, 0] high[0, 26]
//       CHECK:   linalg.matmul {{.*}}tensor<4x32xf32>, tensor<32x5xf32>
util.func public @activation_after_host_root(%x: tensor<4x8xf32>) -> tensor<4x5xf32> {
  %w1 = arith.constant dense<0.5> : tensor<8x6xf32>
  %w2 = arith.constant dense<0.25> : tensor<6x5xf32>
  %b2 = arith.constant dense<2.0> : tensor<5xf32>
  %c0 = arith.constant 0.0 : f32
  %e1 = tensor.empty() : tensor<4x6xf32>
  %f1 = linalg.fill ins(%c0 : f32) outs(%e1 : tensor<4x6xf32>) -> tensor<4x6xf32>
  %mm1 = linalg.matmul {dispatch_creation.root_device = #npu} ins(%x, %w1 : tensor<4x8xf32>, tensor<8x6xf32>) outs(%f1 : tensor<4x6xf32>) -> tensor<4x6xf32>
  %y1 = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]} ins(%mm1 : tensor<4x6xf32>) outs(%e1 : tensor<4x6xf32>) attrs = {dispatch_creation.fusable_devices = [#npu]} {
  ^bb0(%in: f32, %out: f32):
    %0 = arith.addf %in, %in : f32
    linalg.yield %0 : f32
  } -> tensor<4x6xf32>
  %er = tensor.empty() : tensor<4xf32>
  %fr = linalg.fill ins(%c0 : f32) outs(%er : tensor<4xf32>) -> tensor<4xf32>
  %sum = linalg.generic {indexing_maps = [#id2, #row], iterator_types = ["parallel", "reduction"]} ins(%y1 : tensor<4x6xf32>) outs(%fr : tensor<4xf32>) attrs = {amdaie.root = "reduction"} {
  ^bb0(%in: f32, %out: f32):
    %0 = arith.addf %in, %out : f32
    linalg.yield %0 : f32
  } -> tensor<4xf32>
  %norm = linalg.generic {indexing_maps = [#id2, #row, #id2], iterator_types = ["parallel", "parallel"]} ins(%y1, %sum : tensor<4x6xf32>, tensor<4xf32>) outs(%e1 : tensor<4x6xf32>) attrs = {dispatch_creation.fusable_devices = [#npu]} {
  ^bb0(%in: f32, %s: f32, %out: f32):
    %0 = arith.subf %in, %s : f32
    linalg.yield %0 : f32
  } -> tensor<4x6xf32>
  %e2 = tensor.empty() : tensor<4x5xf32>
  %f2 = linalg.fill ins(%c0 : f32) outs(%e2 : tensor<4x5xf32>) -> tensor<4x5xf32>
  %mm2 = linalg.matmul {dispatch_creation.root_device = #npu} ins(%norm, %w2 : tensor<4x6xf32>, tensor<6x5xf32>) outs(%f2 : tensor<4x5xf32>) -> tensor<4x5xf32>
  %y2 = linalg.generic {indexing_maps = [#id2, #col, #id2], iterator_types = ["parallel", "parallel"]} ins(%mm2, %b2 : tensor<4x5xf32>, tensor<5xf32>) outs(%e2 : tensor<4x5xf32>) attrs = {dispatch_creation.fusable_devices = [#npu]} {
  ^bb0(%in: f32, %b: f32, %out: f32):
    %0 = arith.addf %in, %b : f32
    linalg.yield %0 : f32
  } -> tensor<4x5xf32>
  util.return %y2 : tensor<4x5xf32>
}
