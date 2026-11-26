"""Reuse one C1 BF16 index view within the source layer's Decode forward."""

from functools import wraps
from threading import local
from types import SimpleNamespace


class C1ForwardView:
    def __init__(self, expand, source_layer, consumer_layers):
        self.expand = expand
        self.source_layer = source_layer
        self.consumer_layers = frozenset(consumer_layers)
        self.last_consumer = max(consumer_layers)
        self.active = local()

    def wrap_publisher(self, publish):
        @wraps(publish)
        def publish_decode(backend, inputs):
            self.active.forward = None
            published = publish(backend, inputs)
            if (published is not None and inputs.compress_ratio == 1
                    and inputs.layer_id == self.source_layer and inputs.x.device.type == 'npu'):
                self.active.forward = SimpleNamespace(backend=backend, published=published, view=None)
            return published

        return publish_decode

    def get(self, backend, inputs, published, packed):
        forward = getattr(self.active, 'forward', None)
        if (forward is None or forward.backend is not backend or forward.published is not published
                or inputs.layer_id not in self.consumer_layers):
            return None

        pool = backend.token_to_kv_pool
        if (pool.source_layer_of(inputs.layer_id) != self.source_layer
                or pool.get_index_k_with_scale_buffer(self.source_layer) is not packed):
            return None

        if forward.view is None:
            forward.view = self.expand(packed, packed.shape[1] // 68)
        view = forward.view
        if inputs.layer_id == self.last_consumer:
            self.active.forward = None
        return view
