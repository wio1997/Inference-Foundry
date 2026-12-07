"""Download and verify the pinned Quay registry layers into directory transport."""

import argparse
import errno
import hashlib
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen


IMAGE = 'https://quay.io/v2/xllm-ai/xllm'
SWR_REGISTRY = 'https://swr.cn-north-12.myhuaweicloud.com'
SWR_REPOSITORY = 'atlas_inference/cann'
MANIFEST_SHA256 = 'dbc4813050f105eff91922f956f3618ccad2fef3b15a5e0d0bdec7dc12c2a6b3'


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def swr_credentials():
    query = urlencode({'service': 'dockyard', 'scope': f'repository:{SWR_REPOSITORY}:pull'})
    try:
        with urlopen(f'{SWR_REGISTRY}/swr/auth/v2/registry/auth/?{query}', timeout=10) as response:
            data = json.load(response)
    except (URLError, TimeoutError, ValueError):
        return None
    return data.get('token') or data.get('access_token')


def fetch_blob(directory, descriptor, prefer_swr, reuse_directory=None):
    algorithm, digest = descriptor['digest'].split(':', 1)
    size = descriptor['size']
    if algorithm != 'sha256' or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError(f'Unsupported descriptor {descriptor}')
    target = directory / digest
    partial = target.with_suffix('.part')
    if target.exists():
        if target.stat().st_size == size and file_sha256(target) == digest:
            return digest, size
        raise RuntimeError(f'Existing layer fails verification: {target.name}')

    if reuse_directory is not None:
        cached = reuse_directory / digest
        if cached.is_file() and cached.stat().st_size == size and file_sha256(cached) == digest:
            try:
                os.link(cached, target)
            except OSError as error:
                if error.errno != errno.EXDEV:
                    raise
                pending_copy = target.with_suffix('.copying')
                shutil.copyfile(cached, pending_copy)
                pending_copy.replace(target)
            return digest, size

    stalled_attempts = 0
    while True:
        before = partial.stat().st_size if partial.exists() else 0
        if before == size:
            if file_sha256(partial) != digest:
                raise RuntimeError(f'Layer digest mismatch for {digest}')
            partial.replace(target)
            return digest, size
        if before > size:
            raise RuntimeError(f'Partial layer exceeds expected size for {digest}')

        url = f'{IMAGE}/blobs/sha256:{digest}'
        settings = ''
        if prefer_swr and not stalled_attempts:
            token = swr_credentials()
            if token:
                url = f'{SWR_REGISTRY}/v2/{SWR_REPOSITORY}/blobs/sha256:{digest}'
                settings = 'header = ' + json.dumps(f'Authorization: Bearer {token}') + '\n'

        transfer = subprocess.run([
            'curl', '--http1.1', '--silent', '--show-error', '--fail', '--location',
            '--connect-timeout', '12', '--max-time', '150', '--speed-limit', '8192', '--speed-time', '25',
            '--config', '-', '--continue-at', '-', '--output', str(partial), url,
        ], input=settings, capture_output=True, text=True)
        after = partial.stat().st_size if partial.exists() else 0
        if after > before:
            stalled_attempts = 0
            continue
        stalled_attempts += 1
        if stalled_attempts == 4:
            raise RuntimeError(f'Quay layer {digest} stopped at {after}/{size} ({transfer.returncode})')
        time.sleep(2 * stalled_attempts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--swr-base-manifest', type=Path)
    parser.add_argument('--manifest-sha256', default=MANIFEST_SHA256)
    parser.add_argument('--reuse-verified-from', type=Path)
    args = parser.parse_args()
    raw = args.manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.manifest_sha256.removeprefix('sha256:'):
        parser.error('The registry manifest digest differs from the selected A3 image')
    manifest = json.loads(raw)
    layers = {item['digest']: item for item in [manifest['config'], *manifest['layers']]}
    swr_layers = {}
    if args.swr_base_manifest is not None:
        base = json.loads(args.swr_base_manifest.read_bytes())
        swr_layers = {item['digest']: item['size'] for item in base['layers']}
    args.destination.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(fetch_blob, args.destination, descriptor,
                               swr_layers.get(descriptor['digest']) == descriptor['size'],
                               args.reuse_verified_from)
                   for descriptor in sorted(layers.values(), key=lambda value: value['size'], reverse=True)]
        for future in as_completed(futures):
            digest, size = future.result()
            print(f'verified sha256:{digest} {size} bytes', flush=True)
    (args.destination / 'version').write_bytes(b'Directory Transport Version: 1.1\n')
    pending = args.destination / 'manifest.json.next'
    pending.write_bytes(raw)
    pending.replace(args.destination / 'manifest.json')


if __name__ == '__main__':
    main()
