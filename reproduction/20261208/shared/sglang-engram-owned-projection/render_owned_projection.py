"""Keep the Engram gate arithmetic while reusing its owned projection buffer."""

import argparse
from hashlib import sha256
from pathlib import Path


GATE_SHA = "e1d1a3ede48fd3e476c361aa2a8618a26fa6119161a7bf82697623d63d5968cf"
NATIVE_SHA = "abace56640df888985e2e43b8101b54f6b7a825e6a696579e1c379114f34c243"


def one(source, pattern, replacement):
    assert source.count(pattern) == 1, pattern
    return source.replace(pattern, replacement, 1)


def gate(source):
    source = one(source, '                 input_ids=None, image_token_id=None):',
                 '                 input_ids=None, image_token_id=None, *, owned_projection=False):')
    source = one(source, '        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)', '''        hc, dim = x.shape[-2:]
        can_reuse = (
            owned_projection and not torch.is_grad_enabled() and not kv.requires_grad
            and x.ndim == 3 and x.dtype == kv.dtype == torch.bfloat16 and x.device == kv.device
            and kv.ndim == 2 and tuple(kv.shape) == (x.shape[0], (hc + 1) * dim)
            and kv.is_contiguous() and kv.storage_offset() == 0
            and x.untyped_storage().data_ptr() != kv.untyped_storage().data_ptr()
        )
        if can_reuse:
            # Each chunk reads its input before writing. For every chunk end,
            # end * hc * dim <= end * (hc + 1) * dim keeps later input intact.
            out = kv.view(-1)[:x.numel()].view(x.shape)
        else:
            out = torch.empty(x.shape, dtype=x.dtype, device=x.device)''')
    source = one(source, '    native.engram_gate = rotated_gate',
                 '    rotated_gate.supports_owned_projection = True\n    native.engram_gate = rotated_gate')
    return source


def native(source):
    patched = one(source, '        image_ids = input_ids if self.image_token_id is not None else None\n        return engram_gate(',
               '''        image_ids = input_ids if self.image_token_id is not None else None
        gate_options = {}
        if (os.environ.get("SGLANG_NPU_ENGRAM_REUSE_PROJECTION") == "1"
                and getattr(engram_gate, "supports_owned_projection", False)
                and x.device.type == "npu" and x.shape[0] > 1024):
            extending = forward_batch is not None and forward_batch.forward_mode.is_extend()
            grad = torch.is_grad_enabled()
            capturing = getattr(torch.npu, "is_current_stream_capturing", lambda: True)()
            if extending and not grad and not capturing:
                gate_options["owned_projection"] = True
            if not getattr(engram_gate, "owned_projection_context_logged", False):
                engram_gate.owned_projection_context_logged = True
                logger.info("TASK18_ENGRAM_PROJECTION_CONTEXT rows=%d extend=%s grad=%s inference=%s "
                            "capture=%s projection_dtype=%s projection_contiguous=%s projection_requires_grad=%s",
                            x.shape[0], extending, grad, torch.is_inference_mode_enabled(), capturing,
                            kv.dtype, kv.is_contiguous(), kv.requires_grad)
        output = engram_gate(''')
    return one(patched, '            image_ids,\n            self.image_token_id,\n        )',
               '''            image_ids,
            self.image_token_id,
            **gate_options,
        )
        if (gate_options and not getattr(engram_gate, "owned_projection_logged", False)
                and output.data_ptr() == kv.data_ptr()):
            engram_gate.owned_projection_logged = True
            logger.info("TASK18_ENGRAM_OWNED_PROJECTION rows=%d dtype=%s", x.shape[0], x.dtype)
        return output''')


def render(path, dest, digest, transform):
    original = path.read_bytes()
    assert sha256(original).hexdigest() == digest, path
    result = transform(original.decode())
    compile(result, dest.name, "exec")
    dest.write_text(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gate_source", type=Path)
    parser.add_argument("gate_output", type=Path)
    parser.add_argument("--native-source", type=Path)
    parser.add_argument("--native-output", type=Path)
    args = parser.parse_args()
    render(args.gate_source, args.gate_output, GATE_SHA, gate)
    if args.native_source is not None:
        assert args.native_output is not None
        render(args.native_source, args.native_output, NATIVE_SHA, native)
