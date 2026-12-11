import ast
from pathlib import Path
from types import SimpleNamespace
import sys

tree = ast.parse(Path(sys.argv[1]).read_text())
method, = (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "_get_new_batch_prefill_raw")
branch, = (n for n in method.body if isinstance(n, ast.If) and "chunked_prefill_size = 4096" in ast.unparse(n))
compiled = compile(ast.Module(body=[branch], type_ignores=[]), "staged_scheduler.py", "exec")
for old, running, prefill_only, mixed_batch, expected in (
    (8192,0,False,False,8192), (8192,1,False,False,4096), (8192,4,False,False,4096),
    (8192,1,True,False,8192), (8192,1,False,True,8192), (6144,1,False,False,6144),
    (None,1,False,False,None),
):
    scope=dict(chunked_prefill_size=old, running_bs=running,
               running_batch=SimpleNamespace(is_prefill_only=prefill_only),
               self=SimpleNamespace(is_mixed_chunk=mixed_batch))
    exec(compiled,scope)
    assert scope["chunked_prefill_size"]==expected
print("Selected scheduler CPU fixture: decode present caps two cases, five existing paths preserve the input budget.")
