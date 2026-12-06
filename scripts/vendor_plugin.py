"""Vendor ONLY method dependencies; archive the full source separately."""
import argparse
import hashlib
import json
from pathlib import Path


FILES = ["contracts.py", "diagnostics.py", "methods/prototail.py",
         "pseudo/__init__.py", "pseudo/paper_selector.py", "pseudo/promotion_store.py"]


def vendor(source, destination):
    records = {}
    for relative in FILES:
        original = (source / relative).read_bytes()
        adapted = original.decode().replace("prototail_gcd", "prototail_ijcnn.legacy").encode()
        adapted = adapted.replace(b"from prototail_ijcnn.legacy.models.dino_backbone import parse_block_index",
                                  b"from prototail_ijcnn.legacy.utils import parse_block_index")
        out = destination / relative
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(adapted)
        records[relative] = {"original_sha256": hashlib.sha256(original).hexdigest(),
                             "vendored_sha256": hashlib.sha256(adapted).hexdigest()}
    for package in [destination, destination / "methods"]:
        package.mkdir(parents=True, exist_ok=True)
        (package / "__init__.py").touch()
    # The method imports only this stateless parser from the backbone utility.
    # No legacy backbone/model/trainer/baseline implementation is imported.
    (destination / "utils.py").write_text(
        'import re\n\ndef parse_block_index(parameter_name):\n'
        '    if "block" not in parameter_name:\n        return None\n'
        '    indices = re.findall(r"\\.(\\d+)(?=\\.|$)", parameter_name)\n'
        '    return int(indices[-1]) if indices else None\n')
    (destination / "VENDOR_SHA256.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--destination", type=Path, required=True)
    a = p.parse_args()
    vendor(a.source, a.destination)
