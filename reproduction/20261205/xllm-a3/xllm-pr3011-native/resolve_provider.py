import json
from importlib import metadata
import cann_ops_transformer as provider

names = ("npu_mega_moe", "get_symm_buffer_for_mega_moe",
         "mla_prolog", "sparse_flash_mla", "sparse_flash_mla_metadata")
resolved = {name: callable(getattr(provider, name, None)) for name in names}
print(json.dumps({"version": metadata.version("cann_ops_transformer"), "callable": resolved}))
if not all(resolved.values()):
    raise SystemExit(4)
