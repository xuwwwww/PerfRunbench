"""Verify and safely extract a retained private campaign evidence archive."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sha256(args.archive) != args.sha256:
        raise ValueError("Archive digest mismatch")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.archive, "r:gz") as archive:
        members = archive.getmembers()
        for member in members:
            target = (root / member.name).resolve()
            if not target.is_relative_to(root) or not (member.isdir() or member.isfile()):
                raise ValueError("Unsafe archive member")
        archive.extractall(root)
    manifest = json.loads((root / "evidence_sha256.json").read_text())
    for name, expected in manifest.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or sha256(path) != expected:
            raise ValueError(f"Evidence digest mismatch: {name}")
    (root / "retrieval_verified.json").write_text(json.dumps({"archive_sha256": args.sha256,
        "verified_files": len(manifest), "all_passed": True}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"verified_files": len(manifest), "all_passed": True}))


if __name__ == "__main__":
    main()
