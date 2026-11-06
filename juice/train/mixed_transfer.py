"""Opt-in prepared-window pinning and one-microbatch CUDA copy lookahead."""

import torch


def map_tensors(value, operation):
    if isinstance(value, torch.Tensor):
        return operation(value)
    if isinstance(value, dict):
        return {key: map_tensors(item, operation) for key, item in value.items()}
    if isinstance(value, tuple):
        items = [map_tensors(item, operation) for item in value]
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    if isinstance(value, list):
        return [map_tensors(item, operation) for item in value]
    return value


def pin_prepared_batch(prepared):
    def pin(tensor):
        if tensor.device.type != "cpu":
            raise ValueError("Prepared pinning requires CPU tensors")
        return tensor if tensor.is_pinned() else tensor.pin_memory()

    return map_tensors(prepared, pin)


class PreparedWindowCopy:
    def __init__(self, window, device, stream):
        self.device = torch.device(device)
        if self.device.type != "cuda" or not window:
            raise ValueError("Copy lookahead requires a nonempty CUDA window")
        self.window, self.stream, self.position = window, stream, 0
        stream.wait_stream(torch.cuda.current_stream(self.device))
        self.pending = self.copy(0)

    def copy(self, position):
        def transfer(tensor):
            if tensor.device.type != "cpu" or not tensor.is_pinned():
                raise ValueError("Copy lookahead requires pinned CPU tensors")
            return tensor.to(self.device, non_blocking=True)

        with torch.cuda.stream(self.stream):
            return map_tensors(self.window[position][0], transfer)

    def get(self, position):
        if position != self.position or position >= len(self.window):
            raise ValueError("Copy lookahead must consume microbatches in order")
        compute = torch.cuda.current_stream(self.device)
        compute.wait_stream(self.stream)
        prepared = self.pending
        map_tensors(prepared, lambda tensor: tensor.record_stream(compute))
        self.position += 1
        self.pending = self.copy(self.position) if self.position < len(self.window) else None
        return prepared, self.window[position][1]
