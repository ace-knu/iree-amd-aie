// RUN: iree-opt --pass-pipeline='builtin.module(func.func(iree-amdaie-bufferize-to-allocation{memory-space=1 bufferize-operand=dispatch-result}))' %s | FileCheck %s

// A contraction on operands that are already packed (no unpack) with a fused
// elementwise op, whose result is copied into the slice of the output. The
// copy only moves the dispatch result, so the elementwise output is promoted
// (a tile), not the copy's destination (a slice of the whole output).
func.func @packed_matmul_elementwise_copy(%in0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x64x128xi8>>, %in1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4x128x64xi8>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x8x64x64xi8>>) {
  %c0_i32 = arith.constant 0 : i32
  %arg0 = iree_tensor_ext.dispatch.tensor.load %in0, offsets = [0, 0, 0, 0], sizes = [8, 4, 64, 128], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4x64x128xi8>> -> tensor<8x4x64x128xi8>
  %arg1 = iree_tensor_ext.dispatch.tensor.load %in1, offsets = [0, 0, 0, 0], sizes = [64, 4, 128, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4x128x64xi8>> -> tensor<64x4x128x64xi8>
  %0 = tensor.empty() : tensor<64x8x64x64xi8>
  %1 = scf.forall (%arg3) = (0) to (64) step (8) shared_outs(%arg4 = %0) -> (tensor<64x8x64x64xi8>) {
    %extracted_slice = tensor.extract_slice %arg1[%arg3, 0, 0, 0] [8, 4, 128, 64] [1, 1, 1, 1] : tensor<64x4x128x64xi8> to tensor<8x4x128x64xi8>
    %2 = tensor.empty() : tensor<8x8x64x64xi32>
    %3 = linalg.fill ins(%c0_i32 : i32) outs(%2 : tensor<8x8x64x64xi32>) -> tensor<8x8x64x64xi32>
    %a = bufferization.alloc_tensor() : tensor<8x4x64x128xi8>
    %lhs = linalg.copy ins(%arg0 : tensor<8x4x64x128xi8>) outs(%a : tensor<8x4x64x128xi8>) -> tensor<8x4x64x128xi8>
    %b = bufferization.alloc_tensor() : tensor<8x4x128x64xi8>
    %rhs = linalg.copy ins(%extracted_slice : tensor<8x4x128x64xi8>) outs(%b : tensor<8x4x128x64xi8>) -> tensor<8x4x128x64xi8>
    %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d4, d2, d5)>, affine_map<(d0, d1, d2, d3, d4, d5) -> (d1, d4, d5, d3)>, affine_map<(d0, d1, d2, d3, d4, d5) -> (d1, d0, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction"]} ins(%lhs, %rhs : tensor<8x4x64x128xi8>, tensor<8x4x128x64xi8>) outs(%3 : tensor<8x8x64x64xi32>) {
    ^bb0(%in: i8, %in_0: i8, %out: i32):
      %8 = arith.extsi %in : i8 to i32
      %9 = arith.extsi %in_0 : i8 to i32
      %10 = arith.muli %8, %9 : i32
      %11 = arith.addi %out, %10 : i32
      linalg.yield %11 : i32
    } -> tensor<8x8x64x64xi32>
    %extracted_slice_1 = tensor.extract_slice %arg4[%arg3, 0, 0, 0] [8, 8, 64, 64] [1, 1, 1, 1] : tensor<64x8x64x64xi8> to tensor<8x8x64x64xi8>
    %5 = tensor.empty() : tensor<8x8x64x64xi8>
    %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%4 : tensor<8x8x64x64xi32>) outs(%5 : tensor<8x8x64x64xi8>) {
    ^bb0(%in: i32, %out: i8):
      %8 = arith.trunci %in : i32 to i8
      linalg.yield %8 : i8
    } -> tensor<8x8x64x64xi8>
    %7 = linalg.copy ins(%6 : tensor<8x8x64x64xi8>) outs(%extracted_slice_1 : tensor<8x8x64x64xi8>) -> tensor<8x8x64x64xi8>
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %7 into %arg4[%arg3, 0, 0, 0] [8, 8, 64, 64] [1, 1, 1, 1] : tensor<8x8x64x64xi8> into tensor<64x8x64x64xi8>
    }
  }
  iree_tensor_ext.dispatch.tensor.store %1, %arg2, offsets = [0, 0, 0, 0], sizes = [64, 8, 64, 64], strides = [1, 1, 1, 1] : tensor<64x8x64x64xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x8x64x64xi8>>
  return
}
// CHECK-LABEL: @packed_matmul_elementwise_copy
// CHECK-NOT:     memref.alloc
// CHECK:         linalg.fill
// CHECK-NOT:     memref.alloc
// CHECK:         linalg.generic
// CHECK:         memref.alloc() : memref<8x8x64x64xi8, 1 : i32>
// CHECK:         linalg.generic
// CHECK-NOT:     memref.alloc
// CHECK:         linalg.copy
