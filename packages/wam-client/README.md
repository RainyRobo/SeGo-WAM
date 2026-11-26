# wam-client

Lightweight NumPy/WebSocket client for the SeGo-WAM policy server (no torch dependency).

```bash
uv pip install --python "$(command -v python)" -e packages/wam-client
```

```python
from wam_client import WebsocketClientPolicy

with WebsocketClientPolicy("ws://model-host:8000") as policy:
    policy.reset()
    actions = policy.infer({
        "images": images,                # {head_camera, left_camera, right_camera}: uint8 [H,W,3]
        "depths_mm": depths_mm,          # same cameras, depth in mm
        "camera_intrinsics": intrinsics, # same cameras, 3x3
        "state": state,                  # float32 [14]
        "prompt": instruction,
    })["actions"]                        # float32 [32,14]
```

`msgpack_numpy.py` and `websocket_client_policy.py` are adapted from openpi-client (Apache-2.0, see [NOTICE](NOTICE)); the rest is MIT.
