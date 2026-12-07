// Validate attention registration in a process that already owns static gflags.
#include <Python.h>
#include <gflags/gflags.h>

#include <iostream>

DEFINE_bool(task18_bridge_probe, true, "Verify static gflags initialization");

int main() {
  gflags::SetUsageMessage("xLLM attention registration probe");
  std::cout << "Static gflags initialized; loading the bridge through Python" << std::endl;
  Py_Initialize();
  const int result = PyRun_SimpleString(
      "import os, torch, torch_npu\n"
      "torch.ops.load_library(os.environ['TASK18_TEST_BINDING'])\n"
      "torch.ops.xllm_kernel.prepare_ascendc_v41_indexer()\n"
      "torch.ops.xllm_kernel.prepare_ascendc_v41_mla()\n"
      "print('Embedded Torch schemas and native provider resolved', flush=True)\n");
  return result == 0 ? 0 : 1;
}
