"""Lock image membership and stable raw-row IDs. Never re-sample long-tail."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

EXPECTED = {
    "imageNet_100_LT_train_cmc.txt": "5d890ef223553119006b11f08f0f4c5345f5ec66ce552b42766cfa92ca0c6a76",
    "ImageNet_100_test_cmc.txt": "7af8432f199b1953e66d6f27f2ee65cd9c8a7c2ea66e5b53b84ffb3f738b9dd9",
}


def read_manifest(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != EXPECTED[path.name]:
        raise ValueError(f"Manifest bytes changed: {path.name}")
    rows = [line.rsplit(maxsplit=1) for line in path.read_text().splitlines() if line.strip()]
    paths = [r[0] for r in rows]
    labels = np.array([int(r[1]) for r in rows], dtype=np.int64)
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate relative paths")
    return paths, labels


def make_lock(split_root, output, image_root=None, split_npz=None, paths_npz=None):
    train_paths, train_labels = read_manifest(split_root / "imageNet_100_LT_train_cmc.txt")
    test_paths, test_labels = read_manifest(split_root / "ImageNet_100_test_cmc.txt")
    if (len(train_paths), len(test_paths)) != (12205, 5000):
        raise ValueError("Wrong image counts")
    known = np.flatnonzero(train_labels < 50)
    known_targets = train_labels[known]
    # Match partition_imagenet100's legacy RandomState stream, not default_rng.
    rng = np.random.RandomState(416)
    labeled, unlabeled_known = [], []
    for c in np.unique(known_targets):
        local = np.flatnonzero(known_targets == c)
        hidden = rng.choice(local, replace=False, size=int(0.5 * len(local)))
        hidden_set = set(hidden.tolist())
        shown = [int(i) for i in local if int(i) not in hidden_set]
        labeled.extend(known[shown].tolist())
        unlabeled_known.extend(known[hidden].tolist())
    novel = np.flatnonzero(train_labels >= 50)
    original_labeled = np.zeros(len(train_labels), dtype=bool)
    original_labeled[labeled] = True
    if (len(labeled), len(unlabeled_known), len(novel)) != (3166, 3146, 5893):
        raise ValueError("Wrong labeled/unlabeled allocation")
    if split_npz is not None:
        with np.load(split_npz, allow_pickle=False) as old:
            for key, current in [("train_truth", train_labels), ("test_truth", test_labels),
                                 ("original_labeled", original_labeled)]:
                np.testing.assert_array_equal(old[key], current, err_msg=key)
    if paths_npz is not None:
        with np.load(paths_npz, allow_pickle=False) as old:
            np.testing.assert_array_equal(old["train_relative_path"], train_paths)
            np.testing.assert_array_equal(old["test_relative_path"], test_paths)
    if image_root is not None:
        missing = [p for p in train_paths + test_paths if not (image_root / p).is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} missing images; first={missing[0]}")
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "membership.npz", labeled=np.array(labeled),
                        unlabeled_known=np.array(unlabeled_known), unlabeled_novel=novel,
                        merged_order=np.concatenate((labeled, unlabeled_known, novel)),
                        original_labeled=original_labeled)
    rows = ["sample_id\trelative_path\tlabel\toriginal_labeled"]
    rows += [f"{i}\t{p}\t{int(train_labels[i])}\t{int(original_labeled[i])}"
             for i, p in enumerate(train_paths)]
    contents = "\n".join(rows) + "\n"
    (output / "train_membership.tsv").write_text(contents, encoding="utf-8", newline="\n")
    counts = np.bincount(train_labels, minlength=100)
    report = {"split_seed": 416, "training_seed": 0, "known_class_ids": [0, 49],
              "novel_class_ids": [50, 99], "labeled_known": len(labeled),
              "unlabeled_known": len(unlabeled_known), "unlabeled_novel": len(novel),
              "train": 12205, "test": 5000, "min_class_support": int(counts.min()),
              "max_class_support": int(counts.max()), "realized_ir": float(counts.max() / counts.min()),
              "manifest_sha256": EXPECTED,
              "membership_tsv_sha256": hashlib.sha256(contents.encode()).hexdigest()}
    (output / "split.lock.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--reference-split", type=Path)
    parser.add_argument("--reference-paths", type=Path)
    args = parser.parse_args()
    print(json.dumps(make_lock(args.split_root, args.output, args.image_root,
                               args.reference_split, args.reference_paths), indent=2))
