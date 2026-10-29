// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-amdaie-lowering-strategy{target-device=npu4})' %s | FileCheck %s

// A contraction whose N spans two loops (heads x head_dim), as a projection
// whose result is stored split per head leaves it: loops (m, h, d, k), with h
// absent from the lhs. Only the innermost N loop (d) is packed with m and k;
// h is tiled to 1 per workgroup, and every operand's packing permutation
// follows from its indexing map.
// CHECK{LITERAL}: #config = #iree_codegen.lowering_config<tile_sizes = [[32, 1, 64, 0], [0, 0, 0, 1], [1, 0, 1, 0]]>
// CHECK{LITERAL}: #packingConfig = #amdaie.packing_config<packing_config = [{packedSizes = [8, 0, 16, 32], transposePackIndices = [0, 1, 2], unpackEmpty = [false, false, true], innerPerm = [[0, 1], [1, 0], [0, 1]], outerPerm = [[0, 1], [1, 2, 0], [1, 2, 0]]}, {packedSizes = [0, 0, 0, 0, 8, 8, 8], transposePackIndices = [0, 1, 2], unpackEmpty = [false, false, true], innerPerm = [[0, 1], [1, 0], [0, 1]], outerPerm = [[0, 1, 3, 2], [0, 1, 2, 4, 3], [0, 1, 2, 4, 3]]}]>
// CHECK-LABEL: @projection_split_into_heads
//       CHECK:   linalg.generic
//  CHECK-SAME:     attrs = {lowering_config = #config, packing_config = #packingConfig}
#map_a = affine_map<(m, h, d, k) -> (m, k)>
#map_b = affine_map<(m, h, d, k) -> (k, h, d)>
#map_c = affine_map<(m, h, d, k) -> (m, h, d)>
#pipeline_layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>
module {
  func.func @projection_split_into_heads() {
    %c0_i32 = arith.constant 0 : i32
    %c0 = arith.constant 0 : index
    %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x256xi8>>
    %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x12x64xi8>>
    %2 = hal.interface.binding.subspan layout(#pipeline_layout) binding(2) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x12x64xi32>>
    %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [32, 256], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x256xi8>> -> tensor<32x256xi8>
    %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0, 0], sizes = [256, 12, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x12x64xi8>> -> tensor<256x12x64xi8>
    %5 = tensor.empty() : tensor<32x12x64xi32>
    %6 = linalg.fill ins(%c0_i32 : i32) outs(%5 : tensor<32x12x64xi32>) -> tensor<32x12x64xi32>
    %7 = linalg.generic {indexing_maps = [#map_a, #map_b, #map_c], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<32x256xi8>, tensor<256x12x64xi8>) outs(%6 : tensor<32x12x64xi32>) {
    ^bb0(%in: i8, %in_0: i8, %out: i32):
      %8 = arith.extsi %in : i8 to i32
      %9 = arith.extsi %in_0 : i8 to i32
      %10 = arith.muli %8, %9 : i32
      %11 = arith.addi %out, %10 : i32
      linalg.yield %11 : i32
    } -> tensor<32x12x64xi32>
    iree_tensor_ext.dispatch.tensor.store %7, %2, offsets = [0, 0, 0], sizes = [32, 12, 64], strides = [1, 1, 1] : tensor<32x12x64xi32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x12x64xi32>>
    return
  }
}
