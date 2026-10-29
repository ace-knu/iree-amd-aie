// RUN: iree-opt --pass-pipeline='builtin.module(iree-amdaie-expand-round-even)' %s | FileCheck %s

// f32: 23 mantissa bits, bias 127. Rounds the significand (with the implicit
// bit) on integers; |x| < 0.5 (exponent < 126) gives a signed zero, an
// exponent >= 150 (integral, inf, NaN) keeps x.
// CHECK-LABEL: func.func @scalar_f32
//  CHECK-SAME:     %[[X:.+]]: f32
//   CHECK-DAG:   %[[C23:.+]] = arith.constant 23 : i32
//   CHECK-DAG:   %[[C126:.+]] = arith.constant 126 : i32
//   CHECK-DAG:   %[[C150:.+]] = arith.constant 150 : i32
//       CHECK:   %[[BITS:.+]] = arith.bitcast %[[X]] : f32 to i32
//       CHECK:   %[[E0:.+]] = arith.shrui %[[BITS]], %[[C23]] : i32
//       CHECK:   %[[E:.+]] = arith.andi %[[E0]]
//       CHECK:   %[[SHIFT:.+]] = arith.subi %[[C150]], %[[E]] : i32
//       CHECK:   arith.cmpi ugt
//       CHECK:   arith.cmpi eq
//       CHECK:   %[[Q:.+]] = arith.addi
//       CHECK:   %[[QF:.+]] = arith.sitofp %[[Q]] : i32 to f32
//       CHECK:   %[[SMALL:.+]] = arith.cmpi ult, %[[E]], %[[C126]] : i32
//       CHECK:   %[[BIG:.+]] = arith.cmpi uge, %[[E]], %[[C150]] : i32
//       CHECK:   %[[R0:.+]] = arith.select %[[SMALL]]
//       CHECK:   %[[R:.+]] = arith.select %[[BIG]], %[[BITS]], %[[R0]] : i32
//       CHECK:   %[[OUT:.+]] = arith.bitcast %[[R]] : i32 to f32
//       CHECK:   return %[[OUT]]
//   CHECK-NOT:   math.roundeven
func.func @scalar_f32(%x: f32) -> f32 {
  %0 = math.roundeven %x : f32
  return %0 : f32
}

// bf16 uses its own layout (7 mantissa bits, bias 127); vectors elementwise.
// CHECK-LABEL: func.func @vector_bf16
//   CHECK-DAG:   arith.constant dense<7> : vector<32xi16>
//   CHECK-DAG:   arith.constant dense<134> : vector<32xi16>
//       CHECK:   arith.bitcast %{{.+}} : vector<32xbf16> to vector<32xi16>
//       CHECK:   arith.sitofp %{{.+}} : vector<32xi16> to vector<32xbf16>
//       CHECK:   arith.bitcast %{{.+}} : vector<32xi16> to vector<32xbf16>
//   CHECK-NOT:   math.roundeven
func.func @vector_bf16(%x: vector<32xbf16>) -> vector<32xbf16> {
  %0 = math.roundeven %x : vector<32xbf16>
  return %0 : vector<32xbf16>
}

// Other rounding ops are not touched.
// CHECK-LABEL: func.func @round_untouched
//       CHECK:   math.round
func.func @round_untouched(%x: f32) -> f32 {
  %0 = math.round %x : f32
  return %0 : f32
}
