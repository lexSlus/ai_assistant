"""Non-secret identity for the exact application code and model policy loaded at startup."""

import hashlib
from pathlib import Path

from goavisa.model_outcomes import value_hash


def runtime_identity(settings):
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return {"build_id": digest.hexdigest()[:16],
            "config_id": value_hash(settings.model_policy())[:16]}
