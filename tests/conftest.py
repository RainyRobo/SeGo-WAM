from pathlib import Path

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "real_prism: exercise the PrismWAM download check")


@pytest.fixture(autouse=True)
def offline_prism_depth_vae(request, monkeypatch):
    """Tests never download the PrismWAM depth VAE."""
    if request.node.get_closest_marker("real_prism") is None:
        from wam.models.geometry import depth_vae
        monkeypatch.setattr(depth_vae, "prism_depth_vae",
                            lambda: Path("prism_depth_vae.pt"))
