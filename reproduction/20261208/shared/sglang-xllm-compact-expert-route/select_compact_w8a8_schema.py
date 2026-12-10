"""Compile the donor's BF16/W8A8/NZ signature for the 1017 device comparison."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


ORIGINAL = "79599a723adb58963a895d5034e13e1434df50ff42d2d52b2057b8c20d40c499"
DTYPES = {
    "x": "BF16",
    "expert_ids": "INT32",
    "gmm1_permuted_weight": "INT8",
    "gmm1_permuted_weight_scale": "FLOAT",
    "gmm2_weight": "INT8",
    "gmm2_weight_scale": "FLOAT",
    "expert_scales": "FLOAT",
    "expert_smooth_scales": "FLOAT",
    "x_active_mask": "BOOL",
    "output": "BF16",
    "expert_token_nums": "INT64",
}
WEIGHTS = {"gmm1_permuted_weight", "gmm2_weight"}
FIELD = re.compile(r'this->(?:Input|Output)\("([^"]+)"\)([^;]+);')
LIST = re.compile(r"\.(DataType|Format|UnknownShapeFormat)\(\s*\{([^{}]+)\}\s*\)")


def select(raw):
    assert sha256(raw).hexdigest() == ORIGINAL
    source = raw.decode()
    entries = {}
    for field in FIELD.finditer(source):
        name, body = field.groups()
        fields = {key: tuple(value.strip() for value in values.split(","))
                  for key, values in LIST.findall(body)}
        assert set(fields) == {"DataType", "Format", "UnknownShapeFormat"}
        assert all(len(items) == 20 for items in fields.values())
        entries[name] = fields
    assert set(entries) == set(DTYPES)
    compatible = set(range(20))
    for name, dtype in DTYPES.items():
        fmt = "FRACTAL_NZ" if name in WEIGHTS else "ND"
        expected = {"DataType": f"ge::DT_{dtype}", "Format": f"ge::FORMAT_{fmt}",
                    "UnknownShapeFormat": f"ge::FORMAT_{fmt}"}
        compatible &= {i for i in range(20) if all(entries[name][k][i] == v for k, v in expected.items())}
    selected, = compatible

    def one_field(match):
        name = match[1]
        return LIST.sub(lambda node: f".{node[1]}({{{entries[name][node[1]][selected]}}})", match[0])

    result = FIELD.sub(one_field, source)
    assert result.count(".ParamType(") == len(DTYPES)
    return result, selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source, index = select(args.input.read_bytes())
    args.output.write_text(source)
    print(json.dumps({"reference_sha256": ORIGINAL, "selected_zero_based_signature": index,
                      "output_sha256": sha256(source.encode()).hexdigest(), "dtype_by_field": DTYPES}, indent=2))
