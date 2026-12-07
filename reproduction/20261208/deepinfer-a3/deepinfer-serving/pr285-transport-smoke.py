"""Exercise the completion transport with two real Gloo drivers and no NPU."""

import argparse
import json
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from task18_deepinfer_http import CompletionService, make_http_server
from task18_deepinfer_pr285 import drive


class TestEngine:
    def __init__(self):
        self.active = {}
        self.received = []
        self.llm_engine = self

    def _add_request(self, prompt, options, prompt_token_ids):
        assert prompt is None and options.temperature == 0
        assert options.max_tokens == 3 and options.ignore_eos and options.first_n_token_no_eos == 3
        if prompt_token_ids == [0]:
            raise ValueError("test admission failure")
        assert prompt_token_ids == [1], prompt_token_ids
        request_id = str(len(self.received))
        self.received.append(request_id)
        self.active[request_id] = 3
        return SimpleNamespace(request_id=request_id)

    def abort_request(self, ids):
        for key in ids:
            self.active.pop(key, None)

    def iter_output_batches(self, before_step):
        while True:
            before_step()
            active_processes = torch.tensor(int(bool(self.active)))
            dist.all_reduce(active_processes)
            outputs = []
            for key, remaining in list(self.active.items()):
                final = remaining == 1
                outputs.append(SimpleNamespace(request_id=key, token_id=2, finished=final,
                                               finish_reason="length" if final else ""))
                if final:
                    del self.active[key]
                else:
                    self.active[key] = remaining - 1
            yield outputs
            if active_processes.item() == 0:
                return


def exercise(port, stopping, failed):
    def completion(index):
        streaming = index % 2 == 0
        body = {"model": "test", "prompt": "ask", "max_tokens": 3, "min_tokens": 3,
                "ignore_eos": True, "stream": streaming, "temperature": 0}
        if streaming:
            body["stream_options"] = {"include_usage": True}
        request = Request(f"http://127.0.0.1:{port}/v1/completions", json.dumps(body).encode(),
                          {"Content-Type": "application/json"})
        with urlopen(request, timeout=15) as response:
            if not streaming:
                payload = json.load(response)
                assert payload["usage"] == {"prompt_tokens": 1, "completion_tokens": 3, "total_tokens": 4}
                assert payload["choices"][0]["finish_reason"] == "length"
                return
            chunks = [line.removeprefix(b"data: ").strip() for line in response if line.startswith(b"data: ")]
            assert chunks[-1] == b"[DONE]"
            frames = [json.loads(chunk) for chunk in chunks[:-1]]
            assert frames[-1]["usage"] == {"prompt_tokens": 1, "completion_tokens": 3, "total_tokens": 4}
            assert frames[-2]["choices"][0]["finish_reason"] == "length"

    try:
        with ThreadPoolExecutor(max_workers=6) as callers:
            list(callers.map(completion, range(6)))
        invalid = Request(f"http://127.0.0.1:{port}/v1/completions", json.dumps({
            "model": "test", "prompt": [0], "max_tokens": 3, "min_tokens": 3,
            "ignore_eos": True,
        }).encode(), {"Content-Type": "application/json"})
        try:
            urlopen(invalid, timeout=15)
        except HTTPError as error:
            assert error.code == 500
            assert json.load(error)["error"]["message"] == "test admission failure"
        else:
            raise AssertionError("Expected an admission failure")
    except Exception:
        failed.append(traceback.format_exc())
    finally:
        stopping.set()


def test_rank(rank, folder):
    dist.init_process_group("gloo", init_method=(folder / "init").as_uri(), rank=rank, world_size=2,
                            timeout=timedelta(seconds=25))
    stopping = threading.Event()
    engine = TestEngine()
    service = server = thread = clients = None
    failed = []
    try:
        if rank == 0:
            tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "ask": 1, "answer": 2}, unk_token="[UNK]"))
            service = CompletionService(tokenizer, "test", vocab_size=3, max_length=8)
            server = make_http_server(service, "127.0.0.1", 0, request_timeout=20)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            clients = threading.Thread(target=exercise, args=(server.server_port, stopping, failed), daemon=True)
            clients.start()
        drive(engine, dist, dist.group.WORLD, SimpleNamespace, service, stopping)
        assert len(engine.received) == 3, engine.received
        assert not engine.active
        if clients:
            clients.join(timeout=5)
            assert not clients.is_alive() and not failed, failed
    finally:
        if server:
            server.shutdown()
            server.server_close()
            thread.join()
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workdir", type=Path)
    args = parser.parse_args()
    mp.spawn(test_rank, args=(args.workdir.resolve(),), nprocs=2, join=True)
    print("Two-driver Gloo completion transport passed", flush=True)
