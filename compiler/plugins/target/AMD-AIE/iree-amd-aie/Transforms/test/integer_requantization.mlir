// RUN: iree-opt --pass-pipeline='builtin.module(iree-amdaie-integer-requantization)' --split-input-file %s | FileCheck %s

// int8 tail after an i32 accumulator: scale 0.5 / 4 = 2^30 / 2^33, zero point
// 3, clamp [-128, 127].
// CHECK-LABEL: func.func @int8
//  CHECK-SAME:     %[[ACC:.+]]: i32
//   CHECK-DAG:   %[[M:.+]] = arith.constant 1073741824 : i64
//   CHECK-DAG:   %[[N:.+]] = arith.constant 33 : i64
//   CHECK-DAG:   %[[ZP:.+]] = arith.constant 3 : i64
//   CHECK-DAG:   %[[LO:.+]] = arith.constant -128 : i64
//   CHECK-DAG:   %[[HI:.+]] = arith.constant 127 : i64
//       CHECK:   %[[W:.+]] = arith.extsi %[[ACC]] : i32 to i64
//       CHECK:   %[[P:.+]] = arith.muli %[[W]], %[[M]] : i64
//       CHECK:   %[[Q:.+]] = arith.shrsi %[[P]], %[[N]] : i64
//       CHECK:   %[[R:.+]] = arith.select
//       CHECK:   %[[Z:.+]] = arith.addi %[[R]], %[[ZP]] : i64
//       CHECK:   %[[A:.+]] = arith.maxsi %[[Z]], %[[LO]] : i64
//       CHECK:   %[[B:.+]] = arith.minsi %[[A]], %[[HI]] : i64
//       CHECK:   %[[T:.+]] = arith.trunci %[[B]] : i64 to i8
//       CHECK:   return %[[T]]
//   CHECK-NOT:   arith.sitofp
func.func @int8(%acc: i32) -> i8 {
  %c1 = arith.constant 0.5 : f32
  %c2 = arith.constant 4.0 : f32
  %zp = arith.constant 3.0 : f32
  %lo = arith.constant -128.0 : f32
  %hi = arith.constant 127.0 : f32
  %0 = arith.sitofp %acc : i32 to f32
  %1 = arith.mulf %0, %c1 : f32
  %2 = arith.divf %1, %c2 : f32
  %3 = math.roundeven %2 : f32
  %4 = arith.addf %3, %zp : f32
  %5 = arith.maximumf %4, %lo : f32
  %6 = arith.minimumf %5, %hi : f32
  %7 = arith.fptosi %6 : f32 to i8
  return %7 : i8
}

// -----

// uint8 form: constants on either side, a chain of scales (0.25 * 2 / 4),
// the clamp in the other order with minnum/maxnum, fptoui.
// CHECK-LABEL: func.func @uint8
//   CHECK-DAG:   arith.constant 1073741824 : i64
//   CHECK-DAG:   arith.constant 33 : i64
//   CHECK-DAG:   arith.constant 128 : i64
//   CHECK-DAG:   arith.constant 0 : i64
//   CHECK-DAG:   arith.constant 255 : i64
//       CHECK:   arith.extsi
//       CHECK:   arith.muli
//       CHECK:   arith.shrsi
//       CHECK:   arith.maxsi
//       CHECK:   arith.minsi
//       CHECK:   arith.trunci %{{.+}} : i64 to i8
//   CHECK-NOT:   arith.fptoui
func.func @uint8(%acc: i32) -> i8 {
  %c1 = arith.constant 0.25 : f32
  %c2 = arith.constant 2.0 : f32
  %c3 = arith.constant 4.0 : f32
  %zp = arith.constant 128.0 : f32
  %lo = arith.constant 0.0 : f32
  %hi = arith.constant 255.0 : f32
  %0 = arith.sitofp %acc : i32 to f32
  %1 = arith.mulf %c1, %0 : f32
  %2 = arith.mulf %1, %c2 : f32
  %3 = arith.divf %2, %c3 : f32
  %4 = math.roundeven %3 : f32
  %5 = arith.addf %zp, %4 : f32
  %6 = arith.minnumf %hi, %5 : f32
  %7 = arith.maxnumf %6, %lo : f32
  %8 = arith.fptoui %7 : f32 to i8
  return %8 : i8
}

// -----

// Not a requantization of an integer: the tail starts at a float (e.g. after
// GELU), so it is left in float.
// CHECK-LABEL: func.func @float_input
//       CHECK:   math.roundeven
//       CHECK:   arith.fptosi
func.func @float_input(%x: f32) -> i8 {
  %c = arith.constant 0.5 : f32
  %lo = arith.constant -128.0 : f32
  %hi = arith.constant 127.0 : f32
  %1 = arith.mulf %x, %c : f32
  %2 = math.roundeven %1 : f32
  %3 = arith.maximumf %2, %lo : f32
  %4 = arith.minimumf %3, %hi : f32
  %5 = arith.fptosi %4 : f32 to i8
  return %5 : i8
}

// -----

// A scale that is not a compile-time constant stays in float.
// CHECK-LABEL: func.func @runtime_scale
//       CHECK:   arith.sitofp
//       CHECK:   math.roundeven
//       CHECK:   arith.fptosi
func.func @runtime_scale(%acc: i32, %s: f32) -> i8 {
  %lo = arith.constant -128.0 : f32
  %hi = arith.constant 127.0 : f32
  %0 = arith.sitofp %acc : i32 to f32
  %1 = arith.mulf %0, %s : f32
  %2 = math.roundeven %1 : f32
  %3 = arith.maximumf %2, %lo : f32
  %4 = arith.minimumf %3, %hi : f32
  %5 = arith.fptosi %4 : f32 to i8
  return %5 : i8
}
