"""Audit the ProtoTail_IJCNN repository for strict paper-only boundary compliance."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

FORBIDDEN_PATH_SUBSTRINGS = (
    "baselines/",
    "model/bacon.py",
    "model/loss.py",
    "model/dist_est.py",
    "model/softconloss.py",
    "model/vision_transformer.py",
    "dino_backbone.py",
    "training/engine.py",
    "kaggle_train.py",
    "reference/legacy_full_no_teacher",
    "experiments/",
    "dinov2_offline",
    "dinov2_repo",
    "checkpoints/",
)

FORBIDDEN_EXTENSIONS = (".pth", ".pt", ".ckpt", ".jpg", ".jpeg", ".png", ".zip", ".tar", ".tgz", ".gz", ".ipynb")


def audit_repo(repo_root: Path) -> dict[str, object]:
    repo_root = repo_root.resolve()
    # Check both tracked files and non-ignored untracked files
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "ls-files", "--cached", "--others", "--exclude-standard"],
        check=True,
        text=True,
        capture_output=True,
    )
    files = sorted(line.strip() for line in proc.stdout.splitlines() if line.strip())
    violations: list[str] = []

    for rel in files:
        if not (repo_root / rel).is_file():
            continue
        low = rel.lower()
        for bad in FORBIDDEN_PATH_SUBSTRINGS:
            if bad in low:
                violations.append(f"forbidden path {rel!r} matches {bad!r}")
        if low.endswith(FORBIDDEN_EXTENSIONS):
            violations.append(f"forbidden extension in {rel!r}")
        if low.endswith(".py") and (low.startswith("src/") or low.startswith("adapters/")):
            content = (repo_root / rel).read_text(encoding="utf-8")
            for banned_token in (
                "torch.hub",
                "from torch import hub",
                "TrainingEngine",
                "BaConNetwork",
                "class CE_Head",
                "class DINOHead",
                "prototail_gcd",
            ):
                if banned_token in content:
                    violations.append(f"source file {rel!r} contains forbidden token {banned_token!r}")

    # Verify clean import of prototail_ijcnn and installed prototail_ijcnn.adapters.*
    # from outside the repo without adding repo root to sys.path.
    import tempfile
    check_code = "\n".join(
        [
            "import sys, torch",
            "def _forbid(*a, **kw):",
            "    raise RuntimeError('forbidden hub/weight call')",
            "torch.hub.load = _forbid",
            "torch.hub.load_state_dict_from_url = _forbid",
            "before = set(sys.modules)",
            "import prototail_ijcnn",
            "import prototail_ijcnn.adapters",
            "import prototail_ijcnn.adapters.bacon",
            "import prototail_ijcnn.adapters.simgcd",
            "import prototail_ijcnn.adapters.selex",
            "added = sorted(set(sys.modules) - before)",
            "bad = [m for m in added if m == 'torch.hub' or m.startswith(('prototail_gcd', 'model.bacon', 'baselines'))]",
            "assert not bad, f'Unexpected imports on package import: {bad}'",
            "print('CLEAN_IMPORT_OK')",
        ]
    )
    with tempfile.TemporaryDirectory() as ext_cwd:
        clean_env = {k: v for k, v in __import__("os").environ.items() if k != "PYTHONPATH"}
        import_check = subprocess.run(
            [sys.executable, "-c", check_code],
            cwd=ext_cwd,
            env=clean_env,
            check=True,
            text=True,
            capture_output=True,
        )

    result = {
        "repo_root": str(repo_root),
        "file_count": len(files),
        "files": files,
        "clean_import": import_check.stdout.strip(),
        "violations": violations,
        "passed": len(violations) == 0,
    }
    if violations:
        raise RuntimeError("Paper-only boundary audit FAILED:\n" + "\n".join(violations))
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    report = audit_repo(root)
    print(json.dumps(report, indent=2))
