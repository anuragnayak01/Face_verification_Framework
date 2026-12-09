#!/usr/bin/env python
"""Write work/manifest.json (versions, GPUs, config hash, pair/split checksums). Run at the start AND end of a study."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import env  # noqa: E402,F401
from common.manifest import build_manifest  # noqa: E402
from common.cache import atomic_write_json  # noqa: E402

cfg = env.load_config()
cp = os.environ.get("GAFNET_CONFIG") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.yaml")
m = build_manifest(cfg, cp, cfg["paths"]["work_dir"])
atomic_write_json(os.path.join(cfg["paths"]["work_dir"], "manifest.json"), m)
print("wrote manifest.json; packages:", {k: v for k, v in m["packages"].items() if v})
