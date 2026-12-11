"""Restore explicit access to the same sixteen NPU devices after ACL init fails."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


PARENTS = {'51d470228c66f538aecd0b352b66d97cbf5b9d95de2c22943e6ccdf6fb69e07e': 12,
           'efa10b9fbb35c767783b6d2cc6748cda4f879dbaa5dce98de2c606ecca3dee79': 8}
IDS = ','.join(str(i) for i in range(16))


def replace_once(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new, 1)


def render(raw):
    assert sha256(raw).hexdigest() in PARENTS
    code = raw.decode()
    devices = [f'/dev/davinci{i}' for i in range(16)]
    devices.extend(['/dev/davinci_manager','/dev/devmm_svm','/dev/hisi_hdc'])
    mapping = ' '.join(f'--device {path}' for path in devices)
    code = replace_once(code, '--runtime ascend --network host',
                        f'--runtime runc --privileged {mapping} --network host')
    code = replace_once(code, f'-e ASCEND_VISIBLE_DEVICES={IDS}',
                        f'-e ASCEND_RT_VISIBLE_DEVICES={IDS} -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro')
    code = replace_once(code, 'export LD_LIBRARY_PATH="$vendor/op_api/lib:$torch_npu_lib',
                        'export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:'
                        '/usr/local/Ascend/driver/lib64/common:$vendor/op_api/lib:$torch_npu_lib')
    return code.encode()


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('launch',type=Path)
    path=parser.parse_args().launch
    raw=path.read_bytes()
    source=sha256(raw).hexdigest()
    content=render(raw)
    path.write_bytes(content)
    print(json.dumps({'parent_launch_sha256':source,'rebound_launch_sha256':sha256(content).hexdigest(),
                      'scheduler_any_interval':PARENTS[source],
                      'logical_devices':list(range(16)), 'container_runtime':'runc with explicit devices and host driver mount',
                      'scope':'Device injection. Scheduler, model, images and benchmark flags are unchanged.'},indent=2))
