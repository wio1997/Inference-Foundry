"""Bind the readiness, AISBench and QLI warmup checks to one effective chunk width."""

from pathlib import Path

from stage_compact_prefill import once


READY = Path("readiness-recipe/check_ready.py")
BENCH = Path("candidate/runtime/run_benchmark.py")
WARM = Path("candidate/runtime/combined_qli/qli_warm_validation.py")
CALLER = Path("candidate/runtime/combined_qli/a3_source_components.py")
PINS = {
    READY: "9f4a6bb95b3467013a7fb2cad382d37476d5d5860f242d43b85202c7d9085c70",
    BENCH: "958a1dd379bf2add29f0667ecfe5d788db680bb22b7f0665d7dfc0afd40d6933",
    WARM: "b35b2d19c421dbd5e78f7d29d0310d7e1d03074c0649f4e413353c90689a11d9",
    CALLER: "1ffacc57139fa2ac36380a427d07d04bafd0ca37f853f1896c0072b80ec5c486",
}


def render_checks(root, expected, digest):
    original = {}
    for path, checksum in PINS.items():
        file = root / path
        if file.is_symlink() or not file.resolve(strict=True).is_relative_to(root) or digest(file) != checksum:
            raise ValueError(f"Unexpected inherited validation path: {path}")
        original[path] = file.read_text()
    original[READY] = once(original[READY], '"chunked_prefill_size": 8192,',
                           f'"chunked_prefill_size": {expected},')
    text = once(original[BENCH], "cfg['chunked_prefill_size']==8192", f"cfg['chunked_prefill_size']=={expected}")
    text = once(text,"item['rows']==8192",f"item['rows']=={expected}")
    original[BENCH] = once(text,"actual full-span 8192-row QLI warmup parity",
                           f"actual full-span {expected}-row QLI warmup parity")
    mark = "def needs_check(ratio):\n    return bool(DIRECTORY and ratio not in _VERIFIED)\n"
    text = once(original[WARM],mark,f"""def needs_check(ratio, rows=None):
    if os.environ.get('SGLANG_TASK18_WIDE_PREFILL_48K') == '1' and rows != {expected}:
        return False
    return bool(DIRECTORY and ratio not in _VERIFIED)
""")
    check = "    assert rank in range(16)\n"
    original[WARM] = once(text,check,check+f"""    if os.environ.get('SGLANG_TASK18_WIDE_PREFILL_48K') == '1':
        assert new_indices.shape[0] == {expected}
""")
    original[CALLER] = once(original[CALLER],"qli_warm_validation.needs_check(compress_ratio)",
                             "qli_warm_validation.needs_check(compress_ratio, query.shape[0])")
    for path,text in original.items():
        compile(text,path.as_posix(),"exec")
    return original
