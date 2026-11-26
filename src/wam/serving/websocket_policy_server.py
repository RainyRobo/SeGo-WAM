"""One serial policy session over NumPy/msgpack WebSocket messages.

The wire format is compatible with the Apache-2.0 openpi-style wam-client.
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
    def __init__(self, policy, host="127.0.0.1", port=8000):
        self.policy = policy
        self.host = host
        self.port = port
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
        result = await self._call(self.policy.infer, observation)
        # Only actions cross the wire; inference internals and bundle contents
        # are not part of the response.
        return {"actions": result["actions"]}

    async def _handler(self, websocket):
        async with self._session:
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
