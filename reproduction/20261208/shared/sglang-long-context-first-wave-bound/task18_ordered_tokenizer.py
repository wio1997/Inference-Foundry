"""Parallel independent encodes with results delivered in admission order."""

import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import logging


class OrderedTokenizerWorkers:
    def __init__(self, tokenizers):
        if len(tokenizers) < 2 or len({id(tokenizer) for tokenizer in tokenizers}) != len(tokenizers):
            raise ValueError("Independent tokenizers are required")
        self._available = asyncio.Queue()
        for tokenizer in tokenizers:
            self._available.put_nowait(tokenizer)
        self._pending = deque()
        self._executor = ThreadPoolExecutor(max_workers=len(tokenizers))
        logging.getLogger(__name__).info("TASK18_ORDERED_TOKENIZER workers=%d", len(tokenizers))

    async def _run(self, prompt, kwargs, delivery):
        tokenizer = await self._available.get()
        try:
            if delivery.cancelled():
                return None
            encode = partial(tokenizer, [prompt], **kwargs)
            result = await asyncio.get_running_loop().run_in_executor(self._executor, encode)
            return {name: values[0] for name, values in result.items()}
        finally:
            self._available.put_nowait(tokenizer)

    def _release_ready(self, _task):
        while self._pending and self._pending[0][0].done():
            task, delivery = self._pending.popleft()
            if task.cancelled():
                delivery.cancel()
                continue
            error = task.exception()
            if not delivery.done():
                if error is None:
                    delivery.set_result(task.result())
                else:
                    delivery.set_exception(error)

    async def encode(self, prompt, **kwargs):
        loop = asyncio.get_running_loop()
        delivery = loop.create_future()
        task = loop.create_task(self._run(prompt, kwargs, delivery))
        self._pending.append((task, delivery))
        task.add_done_callback(self._release_ready)
        return await delivery

    def close(self):
        self._executor.shutdown(wait=False, cancel_futures=True)

    def __del__(self):
        if hasattr(self, "_executor"):
            self.close()
