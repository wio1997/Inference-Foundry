"""Add an opt-in grouped INT8 path to the measured xLLM rank launcher."""

import argparse
import hashlib
from pathlib import Path


BASE_SHA256 = "3886e7f95df19b4abb90dac10fe690bced67475053bb4c35c157c8e5cf7e44be"


def compose(raw):
    if hashlib.sha256(raw).hexdigest() != BASE_SHA256:
        raise ValueError("Expected the effective rank launcher from the qualified ACL engine")
    baseline = raw.decode()
    anchor = 'admission_limit=${XLLM_API_ADMISSION_LIMIT:-16}\n'
    if baseline.count(anchor) != 1:
        raise ValueError("Expected a single rank-launch argument anchor")
    opt_in = '''if [[ -n ${XLLM_V41_NATIVE_ATTENTION_BINDING:-} ]]; then
  [[ "$profile" == current && "${XLLM_V41_DSPARK_ACL_TRIAL:-0}" == 1 && "$indexer_cache_dtype" == auto ]]
  bridge=$(realpath -- "$XLLM_V41_NATIVE_ATTENTION_BINDING")
  native="${bridge%/*}/ascendc_opp"
  api="$native/xllm_kernel/op_api/lib/libcust_opapi.so"
  cpu_registry="$native/xllm_kernel_math/op_impl/cpu/config/cust_aicpu_kernel.json"
  [[ -s "$bridge" && -s "$api" && -s "$cpu_registry" ]]
  export ASCEND_CUSTOM_OPP_PATH="$ASCEND_CUSTOM_OPP_PATH:$native/xllm_kernel:$native/xllm_kernel_math"
  sha256sum "$bridge" "$api" "$cpu_registry" >grouped-int8-provider.sha256
  indexer_cache_dtype=int8
fi
'''
    return baseline.replace(anchor, opt_in + anchor, 1)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("measured_launcher", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    with args.output.open("x") as result:
        result.write(compose(args.measured_launcher.read_bytes()))
