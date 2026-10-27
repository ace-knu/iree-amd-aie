// RUN: iree-opt --pass-pipeline='builtin.module(iree-amdaie-expand-float-min-max)' %s | FileCheck %s

// minimumf/maximumf propagate a NaN from either operand: unordered compare
// (a NaN lhs is selected) plus an explicit NaN check of rhs.
// CHECK-LABEL: func.func @minimum_maximum
//  CHECK-SAME:     %[[A:.+]]: f32, %[[B:.+]]: f32
//       CHECK:   %[[LT:.+]] = arith.cmpf ult, %[[A]], %[[B]] : f32
//       CHECK:   %[[SEL:.+]] = arith.select %[[LT]], %[[A]], %[[B]] : f32
//       CHECK:   %[[BNAN:.+]] = arith.cmpf uno, %[[B]], %[[B]] : f32
//       CHECK:   %[[MIN:.+]] = arith.select %[[BNAN]], %[[B]], %[[SEL]] : f32
//       CHECK:   arith.cmpf ugt, %[[MIN]], %[[B]] : f32
//   CHECK-NOT:   arith.minimumf
//   CHECK-NOT:   arith.maximumf
func.func @minimum_maximum(%a: f32, %b: f32) -> f32 {
  %0 = arith.minimumf %a, %b : f32
  %1 = arith.maximumf %0, %b : f32
  return %1 : f32
}

// minnumf/maxnumf return the other operand when one is NaN; vectors too.
// CHECK-LABEL: func.func @minnum_maxnum_vector
//  CHECK-SAME:     %[[A:.+]]: vector<16xf32>, %[[B:.+]]: vector<16xf32>
//       CHECK:   %[[LT:.+]] = arith.cmpf ult, %[[A]], %[[B]] : vector<16xf32>
//       CHECK:   %[[SEL:.+]] = arith.select %[[LT]], %[[A]], %[[B]]
//       CHECK:   %[[ANAN:.+]] = arith.cmpf uno, %[[A]], %[[A]] : vector<16xf32>
//       CHECK:   arith.select %[[ANAN]], %[[B]], %[[SEL]]
//   CHECK-NOT:   arith.minnumf
//   CHECK-NOT:   arith.maxnumf
func.func @minnum_maxnum_vector(%a: vector<16xf32>, %b: vector<16xf32>) -> vector<16xf32> {
  %0 = arith.minnumf %a, %b : vector<16xf32>
  %1 = arith.maxnumf %0, %b : vector<16xf32>
  return %1 : vector<16xf32>
}

// Integer min/max are left alone.
// CHECK-LABEL: func.func @integer_untouched
//       CHECK:   arith.maxsi
func.func @integer_untouched(%a: i32, %b: i32) -> i32 {
  %0 = arith.maxsi %a, %b : i32
  return %0 : i32
}
