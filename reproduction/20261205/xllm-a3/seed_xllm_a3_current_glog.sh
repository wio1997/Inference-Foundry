#!/usr/bin/env bash
set -euo pipefail
umask 077

checkout=$(realpath -- "${1:?Latest xLLM source directory is required}")
archive=$(realpath -- "${2:?Pinned glog archive is required}")
digest=8a83bf982f37bb70825df71a9709fa90ea9f4447fb3c099e1d720a439d88bad6
grep -Fq "URL_HASH SHA256=$digest" "$checkout/xllm-kernel/cmake/glog/CMakeLists.txt"
printf '%s  %s\n' "$digest" "$archive" | sha256sum -c - >&2
mapfile -t rules < <(find "$checkout/xllm-kernel/build" -type f -name download-glog-populate.cmake -print)
[[ ${#rules[@]} == 1 ]]
rule=${rules[0]}
[[ "$rule" == */glog/_deps/glog-subbuild/glog-populate-prefix/src/glog-populate-stamp/download-glog-populate.cmake ]]
cache="${rule%/glog-populate-stamp/download-glog-populate.cmake}/v0.6.0.tar.gz"
grep -Fq "$cache" "$rule"
grep -Fq "$digest" "$rule"
install -m 0644 -- "$archive" "$cache.next"
mv -f -- "$cache.next" "$cache"
printf '%s  %s\n' "$digest" "$cache" | sha256sum -c - >&2
printf '%s\n' "${rule%/_deps/*}"
