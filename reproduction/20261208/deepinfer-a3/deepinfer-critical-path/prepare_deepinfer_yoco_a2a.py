"""Use the normal Ascend AllToAll dispatch during eager YoCo compact Prefill."""

import ast
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace


MLP = Path("deepinfer/model_executor/models/v4_modules/mlp.py")
MOE = Path("deepinfer/ascend_910c/ops/moe_community.py")
MLP_SHA = "d86e652287e6abe47ac5ade4d91ac40856e7b03a7fb1eeecf046b149fb9753a6"
RUNNER_SHA = "01ccf8759ef7761c3d12809f5a2ad9e24c00b96a0a0a4c9197409d2b65844f94"


def pinned(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected measured preimage: {path.name}")
    return data.decode()


def once(code, old, new):
    if code.count(old) != 1:
        raise ValueError(f"Expected one source anchor: {old.strip()[:100]}")
    return code.replace(old, new, 1)


def render_mlp(code):
    logger = "logger = init_logger(__name__)\n"
    code = once(code, logger, logger + '_TASK18_YOCO_COMMUNITY_ALLTOALL = os.environ.get("DEEPINFER_TASK18_YOCO_COMMUNITY_ALLTOALL") == "1"\n')
    old = 'do_cpu_sync = input_metadata.is_prompt and envs.DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE != "compact"'
    if code.count(old) != 2:
        raise ValueError("Unexpected MoE forward and dispatch policy")
    code = code.replace(old, "do_cpu_sync = self._prefill_moe_cpu_sync(input_metadata)")
    marker = "    def dispatch(\n"
    code = once(code, marker, """    def _prefill_moe_cpu_sync(self, input_metadata: InputMetadata) -> bool:
        # Community Ascend AllToAll handles variable-size eager Prefill, including
        # compact rows. Retain the original policy in the CUDA/DeepEP path.
        return input_metadata.is_prompt and (
            envs.DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE != "compact"
            or (_TASK18_YOCO_COMMUNITY_ALLTOALL and self.use_community_moe)
        )

""" + marker)
    marker = "            if self.community_moe.needs_chunking(is_prompt=input_metadata.is_prompt, do_cpu_sync=do_cpu_sync):\n"
    return once(code, marker, """            if (_TASK18_YOCO_COMMUNITY_ALLTOALL and do_cpu_sync and self.layer_idx in (1, 20, 21)
                    and self.community_moe.alltoall_comm is not None
                    and not getattr(self, "_task18_yoco_alltoall_logged", False)):
                logger.info(
                    "TASK18_YOCO_COMMUNITY_ALLTOALL layer=%s rows=%s fixed_mc2_rounds=%s",
                    self.layer_idx, hidden_states_bf16.shape[0], self.community_moe.prefill_rounds,
                )
                self._task18_yoco_alltoall_logged = True
""" + marker)


def exercise_policy(code, community):
    def method(source, class_name, method_name):
        cls, = (node for node in ast.parse(source).body if isinstance(node, ast.ClassDef) and node.name == class_name)
        fn, = (node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method_name)
        return compile(ast.Module(body=[fn], type_ignores=[]), method_name, "exec")

    choose = method(code, "DeepseekMoE", "_prefill_moe_cpu_sync")
    chunks = method(community, "CommunityMoE", "needs_chunking")
    fixture = (
        ("compact", True, True, True, True, False),
        ("compact", True, True, False, False, True),
        ("compact", True, False, True, False, True),
        ("compact", False, True, True, False, False),
        ("off", True, True, False, True, False),
        ("mask", True, True, False, True, False),
    )
    for mode, prompt, community_moe, enabled, expected_sync, expected_chunking in fixture:
        scope = {"InputMetadata": object, "_TASK18_YOCO_COMMUNITY_ALLTOALL": enabled,
                 "envs": SimpleNamespace(DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=mode)}
        exec(choose, scope)
        exec(chunks, scope)
        obj = SimpleNamespace(use_community_moe=community_moe, alltoall_comm=object(),
                              chunk_prefill=True, chunk_decode=False)
        cpu_sync = scope["_prefill_moe_cpu_sync"](obj, SimpleNamespace(is_prompt=prompt))
        assert cpu_sync == expected_sync
        assert scope["needs_chunking"](obj, is_prompt=prompt, do_cpu_sync=cpu_sync) == expected_chunking
    return len(fixture)


def prepare(old, new):
    source = old / "packed-source"
    model_code = render_mlp(pinned(source / MLP, MLP_SHA))
    compile(model_code, str(MLP), "exec")
    cases = exercise_policy(model_code, (source / MOE).read_text())
    runner = pinned(old / "run_yoco140_formal.sh", RUNNER_SHA)
    runner = once(runner, "run_pointer=log/active-deepinfer-task18-packed-yoco140.txt\n",
                  'run_pointer="$launcher_dir/active-run.path"\n')
    anchor = "    -e DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140\n"
    runner = once(runner, anchor, anchor + f'    -e DEEPINFER_TASK18_YOCO_COMMUNITY_ALLTOALL=1\n'
                  f'    -v "$launcher_dir/moe_candidate.py:/deepinfer-source/{MLP}:ro"\n')
    shutil.copytree(old, new, symlinks=True)
    (new / "moe_candidate.py").write_text(model_code)
    (new / "run_yoco140_alltoall_formal.sh").write_text(runner)
    overlay = new / "model-overlay.json"
    metadata = json.loads(overlay.read_bytes())
    metadata.update({"fullmesh_mc2_replaced_in_ascend_yoco_prefill": "community_alltoall_when_available",
                     "moe_preimage_sha256": MLP_SHA,
                     "rendered_moe_sha256": sha256(model_code.encode()).hexdigest(),
                     "candidate_launcher_sha256": sha256(runner.encode()).hexdigest(),
                     "policy_fixtures": cases})
    overlay.write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    prepare(*(Path(argument).resolve() for argument in sys.argv[1:]))
