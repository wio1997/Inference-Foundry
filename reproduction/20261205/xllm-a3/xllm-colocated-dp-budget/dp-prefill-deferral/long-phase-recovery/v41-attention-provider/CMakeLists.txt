cmake_minimum_required(VERSION 3.19)
project(xllm_v41_attention_provider LANGUAGES CXX)

find_package(ASC REQUIRED HINTS "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake")
if(NOT "ascend910_93" IN_LIST ASCEND_COMPUTE_UNIT)
    message(FATAL_ERROR "The V4.1 provider is scoped to Ascend 910C A3")
endif()
set(vendor xllm_kernel)
set(CMAKE_SKIP_RPATH ON)
set(ENABLE_SOURCE_PACKAGE OFF)
npu_op_package(${vendor} TYPE RUN CONFIG INSTALL_PATH "${CMAKE_BINARY_DIR}")

set(qli_v2 "${CMAKE_CURRENT_SOURCE_DIR}/quant_lightning_indexer_v2_va")
set(qli_v2_metadata "${CMAKE_CURRENT_SOURCE_DIR}/quant_lightning_indexer_v2_metadata_va")
set(qli_metadata "${CMAKE_CURRENT_SOURCE_DIR}/quant_lightning_indexer_metadata")
set(op_definitions "${qli_v2}/op_host/quant_lightning_indexer_v2_va_def.cpp")
set(qli_metadata_api
    "${qli_v2_metadata}/op_host/op_api/aclnn_quant_lightning_indexer_v2_metadata_va.cpp"
    "${qli_v2_metadata}/op_host/op_api/quant_lightning_indexer_v2_metadata_va.cpp")
set_property(SOURCE "${qli_v2_metadata}/op_host/op_api/aclnn_quant_lightning_indexer_v2_metadata_va.cpp"
    APPEND PROPERTY INCLUDE_DIRECTORIES "${ASCEND_CANN_PACKAGE_PATH}/pkg_inc/op_common")
set_property(SOURCE "${qli_v2_metadata}/op_host/op_api/aclnn_quant_lightning_indexer_v2_metadata_va.cpp"
    APPEND PROPERTY COMPILE_DEFINITIONS OP_LOG_LIBOPAPI_ONLY)
set(v41_metadata_graph_sources
    "${qli_v2_metadata}/op_graph/quant_lightning_indexer_v2_metadata_va_proto.cpp")
set(v41_aicpu_components quant_lightning_indexer_v2_metadata_va)
set(v41_aicpu_headers "${qli_v2}/op_kernel/quant_lightning_indexer_v2_metadata_va.h")
include("${CMAKE_CURRENT_SOURCE_DIR}/v41_sparse_mla.cmake")

npu_op_code_gen(SRC ${op_definitions} PACKAGE ${vendor} OUT_DIR "${ASCEND_AUTOGEN_PATH}")
npu_op_library(cust_opapi ACLNN
    "${ASCEND_AUTOGEN_PATH}/aclnn_xllm_kernel_quant_lightning_indexer_v2_va.cpp"
    ${qli_metadata_api} ${sparse_attention_api})
target_include_directories(cust_opapi PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}" "${ASCEND_CANN_PACKAGE_PATH}/include/aclnn"
    "${ASCEND_CANN_PACKAGE_PATH}/include/op_common"
    "${ASCEND_CANN_PACKAGE_PATH}/pkg_inc/aicpu" "${ASCEND_AUTOGEN_PATH}")
target_link_libraries(cust_opapi PRIVATE
    "${ASCEND_CANN_PACKAGE_PATH}/lib64/libopapi.so"
    "${ASCEND_CANN_PACKAGE_PATH}/lib64/libnnopbase.so")

file(GLOB generated_fallback CONFIGURE_DEPENDS "${ASCEND_AUTOGEN_PATH}/fallback_*.cpp")
npu_op_library(cust_op_proto GRAPH "${ASCEND_AUTOGEN_PATH}/op_proto.cc" ${v41_metadata_graph_sources})
npu_op_library(cust_optiling TILING
    ${op_definitions}
    "${qli_v2}/op_host/quant_lightning_indexer_v2_va_infershape.cpp"
    "${qli_v2}/op_host/quant_lightning_indexer_v2_va_tiling.cpp"
    "${qli_v2_metadata}/op_host/quant_lightning_indexer_v2_metadata_va_infershape.cpp"
    ${sparse_attention_tiling} ${generated_fallback})
foreach(target cust_optiling cust_op_proto)
    target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${ASCEND_CANN_PACKAGE_PATH}/include/op_common")
    target_link_libraries(${target} PRIVATE "${ASCEND_CANN_PACKAGE_PATH}/lib64/libops_base.so")
endforeach()
target_include_directories(cust_optiling PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/quant_lightning_indexer/op_host"
    "${ASCEND_CANN_PACKAGE_PATH}/pkg_inc"
    "${ASCEND_CANN_PACKAGE_PATH}/include/op_common/op_host")
target_link_libraries(cust_optiling PRIVATE
    "${ASCEND_CANN_PACKAGE_PATH}/lib64/libascendalog.so"
    "${ASCEND_CANN_PACKAGE_PATH}/lib64/libgraph_base.so")

v41_sparse_mla_kernel()
npu_op_kernel_sources(ascendc_kernels OP_TYPE XllmKernelQuantLightningIndexerV2Va
    KERNEL_DIR quant_lightning_indexer_v2_va/op_kernel
    KERNEL_FILE xllm_kernel_quant_lightning_indexer_v2_va.cpp)
npu_op_kernel_options(ascendc_kernels XllmKernelQuantLightningIndexerV2Va
    OPTIONS --cce-auto-sync=off -Wno-deprecated-declarations -Werror
    -mllvm -cce-vf-remove-membar=false -mllvm -cce-aicore-hoist-movemask=false
    "-I${qli_v2}/op_kernel")
npu_op_kernel_library(ascendc_kernels SRC_BASE "${CMAKE_CURRENT_SOURCE_DIR}" TILING_LIBRARY cust_optiling)
include("${CMAKE_CURRENT_SOURCE_DIR}/aicpu.cmake")
npu_op_package_add(${vendor} LIBRARY cust_opapi cust_op_proto cust_optiling ascendc_kernels)
