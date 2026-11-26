"""Websocket policy client (adapted from openpi-client, Apache-2.0)."""

import inspect
import logging
import time
from typing import Dict, Optional, Tuple

import websockets.sync.client

from wam_client import msgpack_numpy, protocol
from wam_client.base_policy import BasePolicy

logger = logging.getLogger(__name__)


class WebsocketClientPolicy(BasePolicy):
    """Implements :class:`BasePolicy` by talking to ``scripts/serve_policy.py``."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: Optional[int] = None,
        *,
        connect_timeout_s: Optional[float] = None,
        proxy: Optional[str] = None,
        request_timeout_s: Optional[float] = None,
    ) -> None:
        self._uri = host if host.startswith("ws") else f"ws://{host}"
        if port is not None:
            self._uri += f":{port}"
        self._packer = msgpack_numpy.Packer()
        self._request_timeout_s = request_timeout_s
        # websockets>=15 honours *_proxy variables by default; policy servers are on the
        # robot/cluster LAN, so connect directly unless a proxy is requested explicitly.
        # Keepalive pings are disabled: a busy simulator can miss a pong while
        # the request timeout already bounds every exchange.
        self._connect_kwargs = {"compression": None, "max_size": None}
        if "ping_interval" in inspect.signature(websockets.sync.client.connect).parameters:
            self._connect_kwargs["ping_interval"] = None
        if "proxy" in inspect.signature(websockets.sync.client.connect).parameters:
            self._connect_kwargs["proxy"] = proxy
        self._ws, self._server_metadata = self._wait_for_server(connect_timeout_s)

    def get_server_metadata(self) -> Dict:
        return self._server_metadata

    def _wait_for_server(self, timeout_s: Optional[float]) -> Tuple[websockets.sync.client.ClientConnection, Dict]:
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        logger.info("Waiting for policy server at %s ...", self._uri)
        while True:
            conn = None
            try:
                kwargs = dict(self._connect_kwargs)
                remaining = None if deadline is None else max(.001, deadline - time.monotonic())
                if remaining is not None:
                    kwargs['open_timeout'] = remaining
                conn = websockets.sync.client.connect(self._uri, **kwargs)
                # The handshake consumes the same overall connection budget.
                # Reusing its original allowance would extend the deadline.
                metadata_timeout = self._request_timeout_s
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError('Policy server connection deadline expired during handshake')
                    metadata_timeout = remaining if metadata_timeout is None else min(remaining, metadata_timeout)
                raw = conn.recv(timeout=metadata_timeout) if metadata_timeout is not None else conn.recv()
                return conn, msgpack_numpy.unpackb(raw)
            except (OSError, TimeoutError):
                if conn is not None:
                    conn.close()
                if deadline is not None and time.monotonic() > deadline:
                    raise
                logger.info("Still waiting for policy server at %s ...", self._uri)
                time.sleep(2 if deadline is None else max(0, min(2, deadline - time.monotonic())))

    def _roundtrip(self, message: Dict) -> Dict:
        self._ws.send(self._packer.pack(message))
        response = self._ws.recv(timeout=self._request_timeout_s) if self._request_timeout_s is not None else self._ws.recv()
        if isinstance(response, str):
            # openpi-style servers send a traceback string before closing.
            raise protocol.ServerError(protocol.ERR_INTERNAL, response)
        result = msgpack_numpy.unpackb(response)
        if protocol.ERROR in result:
            error = result[protocol.ERROR]
            raise protocol.ServerError(str(error.get("code", "")), str(error.get("message", "")))
        return result

    def infer(self, obs: Dict) -> Dict:
        return self._roundtrip(obs)

    def reset(self) -> None:
        self._roundtrip({"type": protocol.RESET})

    def ping(self) -> Dict:
        return self._roundtrip({"type": protocol.PING})

    def close(self) -> None:
        self._ws.close()

    def __enter__(self) -> "WebsocketClientPolicy":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
