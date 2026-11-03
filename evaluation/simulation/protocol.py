"""HWM-compatible NumPy/MessagePack policy transport, without HWM imports."""

import math

import numpy as np


def pack_message(value):
    import msgpack

    def encode(item):
        if isinstance(item, (np.ndarray, np.generic)):
            if item.dtype.kind not in "buif":
                raise ValueError(f"unsupported wire dtype: {item.dtype}")
            if isinstance(item, np.generic):
                return {b"__npgeneric__": True, b"data": item.item(), b"dtype": item.dtype.str}
            return {b"__ndarray__": True, b"data": item.tobytes(), b"dtype": item.dtype.str, b"shape": item.shape}
        raise TypeError(f"unsupported wire type: {type(item).__name__}")

    return msgpack.packb(value, default=encode, use_bin_type=True)


def unpack_message(value):
    import msgpack

    def decode(item):
        if b"__ndarray__" not in item and b"__npgeneric__" not in item:
            return item
        dtype = np.dtype(item[b"dtype"])
        if dtype.kind not in "buif":
            raise ValueError("unsafe wire dtype")
        if b"__npgeneric__" in item:
            return dtype.type(item[b"data"])
        shape = item[b"shape"]
        if (not isinstance(shape, (tuple, list)) or len(shape) > 4
                or any(type(dimension) is not int or dimension < 0 for dimension in shape)
                or math.prod(shape) * dtype.itemsize != len(item[b"data"])):
            raise ValueError("invalid wire array shape or byte count")
        return np.frombuffer(item[b"data"], dtype=dtype).reshape(shape)

    return msgpack.unpackb(value, object_hook=decode, raw=False)


def dispatch(policy, request):
    request_id = request.get("request_id", "default") if isinstance(request, dict) else "default"
    response = {"type": "inference_result", "request_id": request_id}
    try:
        allowed = {"request_id", "examples", "unnorm_key", "num_ddim_steps", "do_sample", "use_ddim"}
        if not isinstance(request, dict) or set(request) - allowed or not request.get("examples"):
            raise ValueError("invalid inference request")
        data = policy.predict_action(**{key: value for key, value in request.items() if key != "request_id"})
        return {**response, "status": "ok", "ok": True, "data": data}
    except (ValueError, TypeError, KeyError, RuntimeError) as error:
        return {**response, "status": "error", "ok": False, "error": {"message": str(error)}}


class PolicyConnection:
    def __init__(self, host="127.0.0.1", port=5694, *, timeout=120):
        from websockets.sync.client import connect

        self.context = connect(f"ws://{host}:{port}", compression=None, max_size=64 * 1024 * 1024,
                               open_timeout=timeout, ping_interval=None, proxy=None)
        self.connection = self.context.__enter__()
        self.timeout = timeout
        try:
            self.metadata = unpack_message(self.connection.recv(timeout=timeout))
        except BaseException:
            self.close()
            raise

    def predict_action(self, request):
        self.connection.send(pack_message(request))
        return unpack_message(self.connection.recv(timeout=self.timeout))

    def close(self):
        self.context.__exit__(None, None, None)
