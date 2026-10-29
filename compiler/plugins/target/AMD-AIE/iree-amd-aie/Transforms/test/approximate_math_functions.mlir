// RUN: iree-opt --pass-pipeline='builtin.module(func.func(iree-amdaie-approximate-math-functions))' %s | FileCheck %s

// erf becomes a polynomial of plain multiplies and adds: no math op is left,
// and no fma either (peano cannot legalize a scalar G_FMA).
// CHECK-LABEL: func.func @erf_f32
//   CHECK-NOT:   math.erf
//   CHECK-NOT:   math.fma
//       CHECK:   arith.mulf
//       CHECK:   arith.addf
//   CHECK-NOT:   math.erf
//   CHECK-NOT:   math.fma
//       CHECK:   return
func.func @erf_f32(%x: f32) -> f32 {
  %0 = math.erf %x : f32
  return %0 : f32
}

// Narrower floats are approximated through f32.
// CHECK-LABEL: func.func @erf_bf16_vector
//   CHECK-NOT:   math.erf
//       CHECK:   arith.extf {{.*}} : vector<16xbf16> to vector<16xf32>
//       CHECK:   arith.truncf {{.*}} : vector<16xf32> to vector<16xbf16>
func.func @erf_bf16_vector(%x: vector<16xbf16>) -> vector<16xbf16> {
  %0 = math.erf %x : vector<16xbf16>
  return %0 : vector<16xbf16>
}

// Rounding ops are not part of this pass (their upstream expansion needs
// copysign); math.roundeven is left for iree-amdaie-expand-round-even.
// CHECK-LABEL: func.func @roundeven_untouched
//       CHECK:   math.roundeven
func.func @roundeven_untouched(%x: f32) -> f32 {
  %0 = math.roundeven %x : f32
  return %0 : f32
}
