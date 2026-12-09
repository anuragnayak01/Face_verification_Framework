"""Cache helpers: stable keys and atomic writes (safe with 8 concurrent workers and crashes)."""
import hashlib
import json
import os
import tempfile


def make_key(*parts) -> str:
    """Key by (image id, target age, editor, version, seed ...). Order matters; values are stringified."""
    s = "|".join(str(p) for p in parts)
    return hashlib.sha1(s.encode()).hexdigest()[:20]


def atomic_write_bytes(path: str, data: bytes):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def atomic_write_json(path: str, obj):
    atomic_write_bytes(path, json.dumps(obj, indent=2, default=str).encode())


def atomic_save_npy(path: str, arr):
    import io
    import numpy as np
    buf = io.BytesIO()
    np.save(buf, arr)
    atomic_write_bytes(path, buf.getvalue())
