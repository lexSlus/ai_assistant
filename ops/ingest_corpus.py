"""Publish the copied corpus using the same pipeline as uploads."""

import json

from goavisa.ingestion import ingest_paths
from goavisa.settings import ROOT, get_settings

root = ROOT / "data/documents"
paths = [
    (path, path.relative_to(root).as_posix())
    for path in sorted(root.rglob("*"))
    if path.suffix.lower() == ".docx"
]
report = ingest_paths(get_settings(), paths)
(ROOT / "storage/ingestion-report.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(report), flush=True)
