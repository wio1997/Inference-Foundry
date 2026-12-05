#!/usr/bin/env python3
"""List Git object stores borrowed by the task-local build tree."""

from pathlib import Path
import sys


def alternate_stores(root, trees):
    pending = [item for tree in trees for item in tree.rglob('alternates')
               if item.parent.name == 'info' and item.parent.parent.name == 'objects']
    stores = set()
    while pending:
        definition = pending.pop()
        for line in definition.read_text().splitlines():
            store = (definition.parent.parent / line).resolve(strict=True)
            if not store.is_dir() or not store.is_relative_to(root):
                raise ValueError('A Git object store lies outside the current task')
            if store in stores:
                continue
            stores.add(store)
            chained = store / 'info' / 'alternates'
            if chained.is_file():
                pending.append(chained)
    return sorted(store.relative_to(root) for store in stores)


if __name__ == '__main__':
    task_root, *trees = (Path(name).resolve(strict=True) for name in sys.argv[1:])
    for item in alternate_stores(task_root, trees):
        print(item)
