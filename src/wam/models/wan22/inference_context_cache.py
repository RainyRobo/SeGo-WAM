"""Exact, request-scoped reuse of projections of the same immutable context.

No cache survives a sampler call. New tensors, in-place mutations, training and
inference tensors without a version counter always take the ordinary path.
"""

from contextlib import contextmanager
from functools import wraps

import torch


def project_context(module, context, name, compute):
    cache = getattr(module, "_request_inference_cache", None)
    if cache is None or module.training or torch.is_grad_enabled():
        return compute(context)
    try:
        version = context._version
    except RuntimeError:
        return compute(context)
    precision = (
        torch.is_autocast_enabled(context.device.type),
        torch.get_autocast_dtype(context.device.type),
    )
    entry = cache.get(name)
    if entry is not None and entry[0] is context and entry[1] == (version, precision):
        return entry[2]
    result = compute(context)
    cache[name] = (context, (version, precision), result)
    return result


@contextmanager
def request_context_cache(model, enabled):
    if not enabled:
        yield
        return
    modules = []
    seen = set()
    for name in ("depth_stream_projection", "semantic_stream_projection"):
        projection = getattr(model, name, None)
        if projection is not None:
            modules.append(projection.text_embedding)
            seen.add(id(projection.text_embedding))
    for expert in (model.video_expert, model.action_expert):
        candidates = [
            expert.text_embedding,
            *(block.cross_attn for block in expert.blocks),
        ]
        for module in candidates:
            if id(module) not in seen:
                modules.append(module)
                seen.add(id(module))
    previous = [
        (module, getattr(module, "_request_inference_cache", None))
        for module in modules
    ]
    previous_masks = getattr(model, "_request_mask_cache", None)
    try:
        model._request_mask_cache = {}
        for module in modules:
            module._request_inference_cache = {}
        yield
    finally:
        if previous_masks is None:
            del model._request_mask_cache
        else:
            model._request_mask_cache = previous_masks
        for module, value in previous:
            if value is None:
                del module._request_inference_cache
            else:
                module._request_inference_cache = value


def cached_joint_context(fn):
    @wraps(fn)
    def wrapped(self, *args, **kwargs):
        with request_context_cache(self, kwargs.get("cache_context", False)):
            return fn(self, *args, **kwargs)

    return wrapped
