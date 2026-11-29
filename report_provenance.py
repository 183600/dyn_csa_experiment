#!/usr/bin/env python3
"""Report-input provenance snapshots for dyn_csa_experiment.

This module deliberately records a *conservative candidate-input inventory*:
all JSON/JSONL artifacts under results_*/ and analysis_*/ plus the repository's
Python source and selected study/configuration files.  It does not claim that
every inventoried file was opened by a particular report builder.  The sidecar
also binds the final Markdown report bytes to the inventory.

Usage:
    from report_provenance import finalize_report
    finalize_report("REPORT_v9.md", study="v9", stats_path="analysis_v9/stats.json",
                    repo_root=REPO)

Verify later:
    python report_provenance.py verify analysis_v9/report_inputs.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TOOL_NAME = "dyn-csa-report-provenance"
SCHEMA_VERSION = 1
_MANIFEST_NAME = "report_inputs.json"
_REPORT_SECTION = "## Report provenance snapshot"
_CONFIG_FILES = (
    "pyproject.toml",
    "requirements.txt",
    "requirements-ci.txt",
    "requirements.lock",
    "confirmation_frozen.json",
    "followup_design.template.json",
    "FOLLOWUP_CONFIRMATORY_PROTOCOL.md",
    ".github/workflows/test.yml",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, path)
        # Best-effort directory fsync: the atomic rename is already complete,
        # but persisting the directory entry further improves crash safety.
        try:
            dir_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _relative(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _git_state(root: Path) -> dict[str, Any]:
    def run(args: list[str]) -> str | None:
        try:
            proc = subprocess.run(
                args, cwd=root, check=False, capture_output=True, text=True, timeout=10
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return proc.stdout.strip() if proc.returncode == 0 else None

    head = run(["git", "rev-parse", "HEAD"])
    status = run(["git", "status", "--porcelain", "--untracked-files=no"])
    return {
        "head": head,
        "tracked_worktree_dirty": (bool(status) if status is not None else None),
        "tracked_worktree_status_sha256": (
            hashlib.sha256(status.encode("utf-8")).hexdigest() if status is not None else None
        ),
    }


def _candidate_inputs(root: Path, *, stats_path: Path, report_path: Path) -> list[Path]:
    candidates: set[Path] = set()

    # The reports can read different panels depending on which artifacts exist.
    # Snapshot the complete JSON artifact surface rather than guessing only one
    # expected summary filename.  JSONL sidecars are included as well.
    for folder_pattern in ("results_*", "analysis_*"):
        for folder in root.glob(folder_pattern):
            if not folder.is_dir():
                continue
            for suffix in ("*.json", "*.jsonl"):
                for path in folder.rglob(suffix):
                    if not path.is_file() or path.name == _MANIFEST_NAME:
                        continue
                    candidates.add(path.resolve())

    # Source inventory: all top-level Python modules and the workflow/config
    # files that define the execution environment and pre-registration.
    for path in root.glob("*.py"):
        if path.is_file():
            candidates.add(path.resolve())
    for relative in _CONFIG_FILES:
        path = root / relative
        if path.is_file():
            candidates.add(path.resolve())

    candidates.add(stats_path.resolve())
    candidates.discard(report_path.resolve())

    result: list[Path] = []
    root_resolved = root.resolve()
    for path in sorted(candidates, key=lambda item: item.as_posix()):
        try:
            path.relative_to(root_resolved)
        except ValueError:
            # Ignore symlinks that point outside the repository.
            continue
        if path.name == _MANIFEST_NAME or path.name.endswith(".tmp"):
            continue
        if not path.is_file():
            raise FileNotFoundError(f"candidate input disappeared while building report: {path}")
        result.append(path)
    return result


def _input_records(root: Path, paths: list[Path]) -> list[dict[str, Any]]:
    records = []
    for path in paths:
        try:
            stat = path.stat()
            digest = _sha256_file(path)
        except OSError as exc:
            raise RuntimeError(f"cannot fingerprint report input {path}: {exc}") from exc
        records.append({
            "path": _relative(path, root),
            "size_bytes": int(stat.st_size),
            "sha256": digest,
        })
    return records


def _snapshot_digest(records: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for record in sorted(records, key=lambda item: item["path"]):
        digest.update(
            f'{record["sha256"]}  {record["size_bytes"]}  {record["path"]}\n'.encode("utf-8")
        )
    return digest.hexdigest()


def finalize_report(
    report_path: str | os.PathLike[str],
    *,
    study: str,
    stats_path: str | os.PathLike[str],
    repo_root: str | os.PathLike[str] | None = None,
) -> Path:
    """Append a provenance section and write ``report_inputs.json`` atomically.

    ``report_path`` and ``stats_path`` follow the current process working
    directory, matching the legacy report builders' path semantics.  Both must
    reside under ``repo_root`` so the sidecar remains portable in a release.
    """
    root = Path(repo_root or Path(__file__).resolve().parent).resolve()
    report = Path(report_path).resolve()
    stats = Path(stats_path).resolve()
    for label, path in (("report_path", report), ("stats_path", stats)):
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"{label} must be inside repository root {root}: {path}") from exc
    if not report.is_file():
        raise FileNotFoundError(f"report does not exist: {report}")
    if not stats.is_file():
        raise FileNotFoundError(f"report stats artifact does not exist: {stats}")
    if not isinstance(study, str) or not study.strip():
        raise ValueError("study must be a non-empty string")

    sidecar = stats.parent / _MANIFEST_NAME
    paths = _candidate_inputs(root, stats_path=stats, report_path=report)
    records = _input_records(root, paths)
    snapshot_sha = _snapshot_digest(records)
    git = _git_state(root)
    rel_sidecar = os.path.relpath(sidecar, report.parent).replace(os.sep, "/")

    lines = [
        "",
        _REPORT_SECTION,
        "",
        f"- Study: `{study}`",
        f"- Sidecar: [`{rel_sidecar}`]({rel_sidecar})",
        f"- Candidate input files fingerprinted: **{len(records)}**",
        f"- Input snapshot SHA-256: `{snapshot_sha}`",
        f"- Git HEAD: `{git['head'] or 'unavailable'}`",
        f"- Tracked worktree dirty: `{git['tracked_worktree_dirty']}`",
        "",
        "> Scope: a conservative candidate-input inventory covering JSON/JSONL files under `results_*/` and `analysis_*/`, all top-level Python modules, and selected study/configuration files. It can include candidates that this particular builder did not open; it is not a claim that every listed file was read. The sidecar binds the final report bytes and records per-file SHA-256 values. It does not replace an immutable experiment release or prove that a held-out test split was accessed only once.",
        "",
        "| Input path | Bytes | SHA-256 |",
        "|---|---:|---|",
    ]
    for record in records[:40]:
        lines.append(
            f'| `{record["path"]}` | {record["size_bytes"]} | `{record["sha256"]}` |'
        )
    if len(records) > 40:
        lines.extend([
            "",
            f"> Remaining {len(records) - 40} candidate files are listed in the sidecar.",
        ])

    current = report.read_text(encoding="utf-8")
    if _REPORT_SECTION in current:
        current = current.split(_REPORT_SECTION, 1)[0].rstrip()
    updated = current.rstrip() + "\n" + "\n".join(lines).lstrip("\n")
    _atomic_write(report, updated.encode("utf-8"))

    payload = {
        "schema_version": SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "study": study,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "repo_root_from_manifest": os.path.relpath(root, sidecar.parent).replace(os.sep, "/"),
        "report_path": _relative(report, root),
        "report_sha256": _sha256_file(report),
        "stats_path": _relative(stats, root),
        "input_scope": (
            "candidate inventory: all JSON/JSONL under results_*/ and analysis_*, "
            "all top-level Python modules, and selected study/config files; "
            "not an exact file-open trace"
        ),
        "input_count": len(records),
        "input_snapshot_sha256": snapshot_sha,
        "git": git,
        "python": platform.python_version(),
        "inputs": records,
    }
    _atomic_write(
        sidecar,
        (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    print(
        f"[report provenance] study={study} inputs={len(records)} "
        f"snapshot={snapshot_sha[:16]} sidecar={sidecar}"
    )
    return sidecar


def verify_manifest(manifest_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Verify report bytes, every candidate input, and the aggregate digest."""
    manifest = Path(manifest_path).resolve()
    errors: list[str] = []
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"status": "fail", "errors": [f"cannot read manifest: {type(exc).__name__}: {exc}"]}
    if not isinstance(payload, dict) or payload.get("tool") != TOOL_NAME:
        return {"status": "fail", "errors": ["not a report_provenance manifest"]}
    if payload.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"unsupported schema_version {payload.get('schema_version')!r}")
    try:
        root = (manifest.parent / payload["repo_root_from_manifest"]).resolve()
        root.relative_to(root.anchor)
    except Exception as exc:
        return {"status": "fail", "errors": [f"invalid repository-root reference: {exc}"]}

    report_rel = payload.get("report_path")
    if not isinstance(report_rel, str):
        errors.append("report_path is missing or invalid")
    else:
        report = (root / report_rel).resolve()
        try:
            report.relative_to(root)
            if not report.is_file():
                errors.append(f"report is missing: {report_rel}")
            elif _sha256_file(report) != payload.get("report_sha256"):
                errors.append(f"report SHA-256 mismatch: {report_rel}")
        except ValueError:
            errors.append(f"report path escapes repository root: {report_rel}")
        except OSError as exc:
            errors.append(f"cannot hash report {report_rel}: {exc}")

    records = payload.get("inputs")
    if not isinstance(records, list):
        errors.append("inputs must be a list")
        records = []
    verified_records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            errors.append("malformed input record")
            continue
        rel = record["path"]
        if rel in seen:
            errors.append(f"duplicate input path: {rel}")
            continue
        seen.add(rel)
        path = (root / rel).resolve()
        try:
            path.relative_to(root)
        except ValueError:
            errors.append(f"input path escapes repository root: {rel}")
            continue
        if not path.is_file():
            errors.append(f"input is missing: {rel}")
            continue
        try:
            size = path.stat().st_size
            digest = _sha256_file(path)
        except OSError as exc:
            errors.append(f"cannot hash input {rel}: {exc}")
            continue
        if size != record.get("size_bytes"):
            errors.append(f"input size mismatch: {rel}")
        if digest != record.get("sha256"):
            errors.append(f"input SHA-256 mismatch: {rel}")
        verified_records.append({"path": rel, "size_bytes": size, "sha256": digest})
    computed_snapshot = _snapshot_digest(verified_records)
    if computed_snapshot != payload.get("input_snapshot_sha256"):
        errors.append("aggregate input snapshot SHA-256 mismatch")
    if payload.get("input_count") != len(records):
        errors.append("input_count does not match the inputs list")

    return {
        "status": "ok" if not errors else "fail",
        "study": payload.get("study"),
        "input_count": len(records),
        "input_snapshot_sha256": computed_snapshot,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser("verify", help="verify a report_inputs.json sidecar")
    verify.add_argument("manifest", type=Path)
    args = parser.parse_args(argv)
    if args.command == "verify":
        result = verify_manifest(args.manifest)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["status"] == "ok" else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
