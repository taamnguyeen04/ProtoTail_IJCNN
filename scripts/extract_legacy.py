"""Extract the pinned legacy ZIP without executing the Kaggle wrapper."""
import argparse
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

EXPECTED_WRAPPER = "b8832e3e8a0f268d6677bca68cb61fc2024481d3a65942164620b83bb68456cd"
EXPECTED_B64 = "07b3b432ff991132db746eed02d80b24c339a544a05987fccf8002715601d394"


def extract(wrapper: Path, destination: Path):
    raw = wrapper.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED_WRAPPER:
        raise ValueError("Wrong legacy wrapper: resolve the pinned source, do not substitute model/ or a newer branch")
    tree = ast.parse(raw.decode("utf-8"))
    assignments = [n for n in tree.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "BUNDLE_B64" for t in n.targets)]
    if len(assignments) != 1:
        raise ValueError("Expected exactly one literal BUNDLE_B64")
    encoded = ast.literal_eval(assignments[0].value)
    if not isinstance(encoded, str) or hashlib.sha256(encoded.encode()).hexdigest() != EXPECTED_B64:
        raise ValueError("Unexpected bundle")
    destination = destination.resolve()
    plugin_root = Path(__file__).resolve().parents[1]
    if destination.is_relative_to(plugin_root):
        raise ValueError("Extract the full oracle OUTSIDE ProtoTail_IJCNN, in the experiment workspace")
    destination.mkdir(parents=True, exist_ok=True)
    hashes = {}
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(encoded, validate=True))) as archive:
        for member in archive.infolist():
            relative = Path(member.filename)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unsafe archive member")
            target = destination / relative
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            contents = archive.read(member)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(contents)
            hashes[member.filename] = hashlib.sha256(contents).hexdigest()
    (destination / "EXTRACTION_SHA256.json").write_text(json.dumps(hashes, indent=2) + "\n")
    return hashes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wrapper", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    extract(args.wrapper, args.destination)
