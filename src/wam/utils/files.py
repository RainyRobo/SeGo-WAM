"""Content hashes for public packages and evaluation identity."""
import hashlib
from pathlib import Path


def file_sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def tree_sha256(root, directories):
    root = Path(root)
    value = hashlib.sha256()
    for directory in directories:
        for path in sorted((root / directory).rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix in (
                ".py", ".json", ".yaml", ".yml", ".urdf", ".model", ".xml"
            ):
                value.update(str(path.relative_to(root)).encode())
                value.update(bytes.fromhex(file_sha256(path)))
    return value.hexdigest()


def bundle_fingerprints(bundle):
    """Fingerprint the weights, normalization statistics and tokenizer together."""
    bundle = Path(bundle)
    return {
        "model_sha256": file_sha256(bundle / "model.safetensors"),
        "statistics_sha256": file_sha256(bundle / "statistics.json"),
        "tokenizer_sha256": tree_sha256(bundle, ["tokenizer"]),
    }
