#!/usr/bin/env python3
"""Compare the current xLLM launcher flags with the built binary's full registry."""

import argparse
import hashlib
import json
from pathlib import Path
import re


FLAG_ENTRY = re.compile(r"^ {2,8}-([A-Za-z0-9_]+) \(", re.MULTILINE)


def registry(path):
    raw = path.read_bytes()
    text = raw.decode()
    entries = list(FLAG_ENTRY.finditer(text))
    flags = {}
    for index, match in enumerate(entries):
        following = entries[index + 1].start() if index + 1 < len(entries) else len(text)
        section = text[match.end():following]
        kind = re.search(r"\btype: (\w+)", section)
        default = re.search(r"\bdefault: ([^\r\n]+)", section)
        current = re.search(r"\bcurrently: ([^\r\n]+)", section)
        if kind and default:
            value = (current or default)[1].partition(" currently: ")[0].strip()
            flags[match[1]] = (kind[1], value)
    return flags, hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arguments", type=Path)
    parser.add_argument("helpfull", type=Path)
    args = parser.parse_args()

    raw = args.arguments.read_bytes()
    requested = {}
    for line in raw.decode().splitlines():
        key, sep, value = line.partition("=")
        name = key.removeprefix("--")
        if not sep or key == name or name in requested:
            raise ValueError(f"Expected a unique --name=value option: {key}")
        requested[name] = value
    flags, digest = registry(args.helpfull)
    for name, value in requested.items():
        if name not in flags:
            raise ValueError(f"Unregistered runtime option --{name}")
        kind, accepted = flags[name]
        if kind == "string":
            accepted = json.loads(accepted)
        if kind in ("double", "float"):
            matches = float(accepted) == float(value)
        else:
            matches = accepted == value
        if not matches:
            raise ValueError(f"Effective value differs for --{name}: {accepted!r}")
    print(json.dumps({
        "provided_options_and_values_verified": len(requested),
        "registry_entries_observed": len(flags),
        "fixture_arguments_sha256": hashlib.sha256(raw).hexdigest(),
        "helpfull_sha256": digest,
    }, indent=2))


if __name__ == "__main__":
    main()
