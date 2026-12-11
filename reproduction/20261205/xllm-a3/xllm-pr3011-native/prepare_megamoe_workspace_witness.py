"""Instrument the pinned CANN scratch allocation without changing its size."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess


HEADER_PIN = '01cf2e37c529045e1bd563139c7467c1947520ad1406607caad4e280c954a969'
CPP_PIN = '9c58179d4b40dec0e97d87111bfc2522216fa8d6d9ad7682e62019ddf9189388'
ALLOC = 'workspace_tensor = at::empty({static_cast<int64_t>(workspace_size)}, options.dtype(at::kByte));'
DEFAULT = '''#ifndef TASK18_ACLNN_ALLOC_WORKSPACE
#define TASK18_ACLNN_ALLOC_WORKSPACE(tensor, count, opts) \\
    (tensor) = at::empty({static_cast<int64_t>(count)}, (opts).dtype(at::kByte))
#endif

'''
HOOK = r'''#include <cstdio>

#define TASK18_ACLNN_ALLOC_WORKSPACE(tensor, count, opts) \
    do { \
        const auto workspace_bytes_for_trace = static_cast<unsigned long long>(count); \
        auto report_workspace = [&](const char *event) { \
            std::fprintf(stderr, "TASK18_CANN_MEGAMOE_WORKSPACE event=%s bytes=%llu rows=%lld hidden=%lld " \
                         "topk=%lld ep=%lld experts=%lld cap=%lld max_recv=%lld ccl_bytes=%lld quant=%lld\n", \
                         event, workspace_bytes_for_trace, static_cast<long long>(bs), \
                         static_cast<long long>(h), static_cast<long long>(topkIds.size(1)), \
                         static_cast<long long>(epWorldSize), static_cast<long long>(moeExpertNum), \
                         static_cast<long long>(numMaxTokensPerRank), static_cast<long long>(maxRecvTokenNum), \
                         static_cast<long long>(cclBufferSize), static_cast<long long>(dispatchQuantMode)); \
            std::fflush(stderr); \
        }; \
        static thread_local unsigned long long recorded_bytes = 0; \
        if (workspace_bytes_for_trace > recorded_bytes && workspace_bytes_for_trace >= (1ULL << 30)) { \
            recorded_bytes = workspace_bytes_for_trace; \
            report_workspace("watermark"); \
        } \
        try { \
            (tensor) = at::empty({static_cast<int64_t>(count)}, (opts).dtype(at::kByte)); \
        } catch (...) { \
            report_workspace("allocation_error"); \
            throw; \
        } \
    } while (false)

'''


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def once(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old,new,1)


def render(header, cpp):
    assert sha256(header).hexdigest()==HEADER_PIN and sha256(cpp).hexdigest()==CPP_PIN
    original=header.decode()
    declaration='#define ACLNN_CMD(aclnn_api, ...)'
    updated=once(original,declaration,DEFAULT+declaration)
    updated=once(updated,ALLOC,'TASK18_ACLNN_ALLOC_WORKSPACE(workspace_tensor, workspace_size, options);')
    code=cpp.decode()
    assert code.count('ACLNN_CMD(aclnnMegaMoe,') == 1 and code.count('ACLNN_CMD(') == 1
    code=once(code,'#include "aclnn_common.h"',HOOK+'#include "aclnn_common.h"')
    return {'aclnn_common.h':updated, 'mega_moe.cpp':code}


def render_runner(source, output):
    code=source.read_text()
    anchor='  -e "XLLM_V41_DSPARK_EAGER_TRIAL=$eager_trial" '
    continuation=chr(92)+'\n'
    # Add the two read-only source overrides to the existing overlay array.
    set_mounts='python_overlays=()\n'
    injected='''python_overlays=()
if [[ -n ${TASK18_XLLM_MEGAMOE_WORKSPACE_DIR:-} ]]; then
  workspace_dir=$(realpath -e "$TASK18_XLLM_MEGAMOE_WORKSPACE_DIR")
  [[ "$workspace_dir" == "$root/"* && "$runtime_profile" == pr3011 ]]
  (cd "$workspace_dir" && sha256sum --check --strict --quiet SHA256SUMS)
  cann_package=/usr/local/Ascend/cann-9.3.0.P256/python/site-packages/cann_ops_transformer
  python_overlays+=(-v "$workspace_dir/aclnn_common.h:$cann_package/common/aclnn_common.h:ro")
  python_overlays+=(-v "$workspace_dir/mega_moe.cpp:$cann_package/csrc/mc2/mega_moe.cpp:ro")
fi
'''
    code=once(code,set_mounts,injected)
    line=anchor+continuation
    code=once(code,line,line+'  -e "TORCH_EXTENSIONS_DIR=$run/cache/torch_extensions" '+continuation)
    with output.open('x') as file:
        file.write(code)
    subprocess.run(['bash','-n',str(output)],check=True)


def stage(header,cpp,output,runner,new_runner):
    output.mkdir()
    for name, code in render(header.read_bytes(),cpp.read_bytes()).items():
        (output/name).write_text(code)
    pins={p.name:digest(p) for p in sorted(output.iterdir())}
    (output/'SHA256SUMS').write_text(''.join(f'{sha}  {name}\n' for name,sha in pins.items()))
    render_runner(runner,new_runner)
    return {'header_source_sha256':HEADER_PIN, 'cpp_source_sha256':CPP_PIN, 'rendered_source_sha256':pins,
            'diagnostic_runner_sha256':digest(new_runner),'baseline_runner_sha256':digest(runner)}


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('header','cpp','output','runner','new_runner'):
        parser.add_argument(name,type=Path)
    print(json.dumps(stage(**vars(parser.parse_args())),indent=2))
