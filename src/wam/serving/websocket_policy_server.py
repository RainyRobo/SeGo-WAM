"""One serial policy session over NumPy/msgpack WebSocket messages.

The wire format is compatible with the Apache-2.0 openpi-style wam-client.
LIBERO policies are stateless and may serve concurrent requests as one batch.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging

import websockets
from websockets.asyncio.server import serve

from wam_client import msgpack_numpy, protocol

logger = logging.getLogger(__name__)


class WebsocketPolicyServer:
    def __init__(self, policy, host="127.0.0.1", port=8000, identity=None,
                 max_batch_size=1, batch_wait_ms=5.0):
        if max_batch_size < 1 or batch_wait_ms < 0:
            raise ValueError("Batch size must be positive and wait nonnegative")
        self._stateless = getattr(policy, "metadata", {}).get("env") == "libero"
        if max_batch_size > 1 and (not self._stateless or not callable(getattr(policy, "infer_batch", None))):
            raise ValueError("Batching requires a stateless LIBERO policy with infer_batch")
        self._max_batch_size = max_batch_size
        self._batch_wait_s = batch_wait_ms / 1000.0
        self._pending = None
        self._batch_task = None
        self.policy = policy
        self.host = host
        self.port = port
        self.identity = identity
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy")
        # Hold the session for its lifetime so another client cannot reset an
        # episode between its observation requests.
        self._session = asyncio.Lock()

    @property
    def metadata(self):
        value = dict(getattr(self.policy, "metadata", {}))
        defaults = {"cameras": ["head_camera", "left_camera", "right_camera"],
                    "action_dim": 14, "state_dim": 14, "action_horizon": 32}
        metadata = {key: value.get(key, default) for key, default in defaults.items()}
        # The stateless LIBERO contract publishes its full metadata; RoboTwin
        # keeps only the fixed public fields so no policy extras cross the wire.
        if self._stateless:
            metadata.update(value)
        if self.identity is not None:
            metadata["inference_identity"] = self.identity
        return metadata

    async def _call(self, function, *args):
        return await asyncio.get_running_loop().run_in_executor(self._executor, function, *args)

    async def _handle(self, message):
        if not isinstance(message, dict):
            raise ValueError("Request must be a dictionary")
        kind = message.get("type", protocol.OBS)
        if kind == protocol.PING:
            return {"type": "pong"}
        if kind == protocol.RESET:
            await self._call(self.policy.reset)
            return {"type": "reset_ack"}
        if kind != protocol.OBS:
            return {"error": {"code": protocol.ERR_UNKNOWN_TYPE,
                              "message": f"Unknown request type: {kind!r}"}}
        observation = {key: value for key, value in message.items() if key != "type"}
        if self._max_batch_size > 1:
            result = await self._submit_batch(observation)
        else:
            result = await self._call(self.policy.infer, observation)
        # Only actions cross the wire; inference internals and bundle contents
        # are not part of the response.
        return {"actions": result["actions"]}

    async def _submit_batch(self, observation):
        if self._pending is None:
            self._pending = asyncio.Queue()
        future = asyncio.get_running_loop().create_future()
        self._pending.put_nowait((observation, future))
        if self._batch_task is None or self._batch_task.done():
            self._batch_task = asyncio.create_task(self._drain_batches())
        return await future

    async def _drain_batches(self):
        while not self._pending.empty():
            rows = [self._pending.get_nowait()]
            deadline = asyncio.get_running_loop().time() + self._batch_wait_s
            while len(rows) < self._max_batch_size:
                if not self._pending.empty():
                    rows.append(self._pending.get_nowait())
                    continue
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    break
                try:
                    rows.append(await asyncio.wait_for(self._pending.get(), remaining))
                except asyncio.TimeoutError:
                    break
            try:
                results = await self._call(self.policy.infer_batch, [row[0] for row in rows])
                if len(results) != len(rows):
                    raise RuntimeError("Policy returned an incorrect batch length")
                for result, (_, future) in zip(results, rows):
                    if not future.done():
                        future.set_result(result)
            except Exception as exc:
                for _, future in rows:
                    if not future.done():
                        future.set_exception(exc)

    async def _connection(self, websocket):
        try:
            await websocket.send(msgpack_numpy.packb(self.metadata))
            async for raw in websocket:
                try:
                    response = await self._handle(msgpack_numpy.unpackb(raw))
                except (ValueError, TypeError, KeyError):
                    response = {"error": {"code": protocol.ERR_OBS_VALIDATION,
                                          "message": "Malformed policy request"}}
                except Exception:
                    logger.exception("Policy request failed")
                    response = {"error": {"code": protocol.ERR_INTERNAL,
                                          "message": "Policy request failed; see server logs"}}
                await websocket.send(msgpack_numpy.packb(response))
        except websockets.ConnectionClosed:
            pass

    async def _handler(self, websocket):
        if self._stateless:
            await self._connection(websocket)
        else:
            async with self._session:
                await self._connection(websocket)

    async def serve(self):
        try:
            # No keepalive pings: a simulator can stall longer than the ping
            # timeout between observations, and the client bounds each request.
            async with serve(self._handler, self.host, self.port,
                             compression=None, max_size=64 * 1024 * 1024, ping_interval=None):
                logger.info("Policy server listening on %s:%s", self.host, self.port)
                await asyncio.get_running_loop().create_future()
        finally:
            self._executor.shutdown(wait=True)

    def serve_forever(self):
        asyncio.run(self.serve())
