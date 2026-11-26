"""Frozen wire contract shared by the server and every client.

These string values must never change; clients built against an older version
of this package have to keep working.
"""

# Message ``type`` values. An observation message may omit ``type``.
OBS = "obs"
RESET = "reset"
PING = "ping"

# Response keys.
ACTIONS = "actions"
ERROR = "error"

# ``error.code`` values.
ERR_UNKNOWN_TYPE = "unknown_message_type"
ERR_OBS_VALIDATION = "obs_validation_error"
ERR_INTERNAL = "internal_error"


class ServerError(RuntimeError):
    """Raised on the client when the server answers with an ``error`` payload."""

    def __init__(self, code: str, message: str):
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message
