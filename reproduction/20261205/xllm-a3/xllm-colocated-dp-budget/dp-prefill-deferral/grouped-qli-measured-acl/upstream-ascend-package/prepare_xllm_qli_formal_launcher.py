"""Keep the qualified AISBench launcher and switch its native QLI provider."""

import argparse
from hashlib import sha256
from pathlib import Path


REFERENCE = "c525c56183773586b831e366450ad1424557077165c72b35d3d1813db9d2cc0a"


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError("The checked launcher no longer has the expected hook")
    return text.replace(old, new, 1)


def prepare(raw):
    if sha256(raw).hexdigest() != REFERENCE:
        raise ValueError("Expected the measured AISBench qualification launcher")
    text = raw.decode()
    text = replace(text, '    int8)\n      python_overlays+=(',
                   '''    int8)
      qli_bridge="$grouped_runtime/native-build/task18_xllm_v41_attention.so"
      case "${TASK18_XLLM_QLI_PROVIDER:?Choose v2 or v3}" in
        v2) ;;
        v3)
          qli_bridge="$grouped_runtime/native-build-v3/qli_v3_probe.so"
          python_overlays+=(-e XLLM_V41_NATIVE_QLI_V3=1)
          ;;
        *) exit 64 ;;
      esac
      python_overlays+=(''')
    text = replace(text, 'XLLM_V41_NATIVE_ATTENTION_BINDING=$grouped_runtime/native-build/task18_xllm_v41_attention.so',
                   'XLLM_V41_NATIVE_ATTENTION_BINDING=$qli_bridge')
    text = replace(text, '  python3 -B "$grouped_runtime/verify_grouped_qli_run.py" "$run" ',
                   '''  qli_audit="$grouped_runtime/verify_grouped_qli_run.py"
  if [[ "$TASK18_XLLM_QLI_PROVIDER" == v3 ]]; then
    qli_audit="$(dirname -- "${BASH_SOURCE[0]}")/verify_xllm_qli_v3_formal.py"
  fi
  python3 -B "$qli_audit" "$run" ''')
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    with args.destination.open("x") as stream:
        stream.write(prepare(args.reference.read_bytes()))
