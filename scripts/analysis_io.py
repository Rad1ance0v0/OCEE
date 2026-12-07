"""Read released numerical inputs and write experiment outputs."""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(os.environ.get("OCEE_OUTPUT_DIR", ROOT / "outputs" / "experiments"))
sys.path.insert(0, str(ROOT / "src"))
from ocee import features, protocol
import reproduce_tables

_RECORDED_INPUTS = {}

def read_csv_rows(name):
    path = ROOT / name
    _RECORDED_INPUTS[name] = sha256_file(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def code_digest():
    digest = hashlib.sha256()
    files = sorted((ROOT / "scripts").glob("*.py")) + sorted((ROOT / "src/ocee").glob("*.py"))
    for path in files:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_text("utf-8").encode())
    return digest.hexdigest()

def reset_recorded_inputs():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    _RECORDED_INPUTS.clear()

def write_json(name: str, obj: object) -> Path:
    """Write strict JSON (allow_nan=False) directly into OUTPUT."""
    if "/" in name or "\\" in name:
        raise ValueError(f"Output filename must be flat in OUTPUT (no subdirectories): {name}")
    path = OUTPUT / name
    text = json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    tmp = None
    try:
        with NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as fp:
            tmp = Path(fp.name)
            fp.write(text)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return path


def write_csv(name: str, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> Path:
    """Write flat CSV directly into OUTPUT."""
    if "/" in name or "\\" in name:
        raise ValueError(f"Output filename must be flat in OUTPUT (no subdirectories): {name}")
    path = OUTPUT / name
    if fieldnames is None:
        if not rows:
            raise ValueError(f"Cannot infer fieldnames for empty CSV: {name}")
        fieldnames = list(rows[0].keys())
    tmp = None
    try:
        with NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8", newline="") as fp:
            tmp = Path(fp.name)
            writer = csv.DictWriter(fp, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def cache_reader_digest(path):
    # Normalize newline conventions used by Git on Windows.
    return hashlib.sha256(Path(path).read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def cache_identity(path, producer, manifest=None):
    identity = {
        "cache": sha256_file(path), "compatible_reader": cache_reader_digest(producer),
        "compatible_loader": cache_reader_digest(__file__), "code": code_digest(),
    }
    if manifest is not None:
        rows = [(r["bearing"], r["condition"], int(r["rep"]), sha256_file(Path(r["path"]))) for r in manifest]
        identity["raw_grid"] = hashlib.sha256(json.dumps(sorted(rows)).encode()).hexdigest()
    return identity


def verify_cache(path, producer, manifest=None):
    sidecar = path.with_suffix(path.suffix + ".identity.json")
    saved = json.loads(sidecar.read_text(encoding="utf-8"))
    current = cache_identity(path, producer, manifest)
    if not saved.get("raw_grid") or any(saved.get(k) != v for k, v in current.items()):
        raise ValueError(f"Cache identity mismatch: {path.name}")
    _RECORDED_INPUTS[path.name] = current["cache"]
    _RECORDED_INPUTS[path.name + ":raw_grid"] = saved["raw_grid"]


def get_recorded_inputs() -> dict[str, str]:
    return dict(_RECORDED_INPUTS)


