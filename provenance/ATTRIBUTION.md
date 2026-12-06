# Attribution and Source Provenance

This repository (`ProtoTail_IJCNN`) contains paper-method components, thin host
mapping contracts, hook-only integration patches, paper protocol manifests, and
verification tooling. No blanket new license is asserted over third-party or
archived source files.

## 1. Official BaCon Host Baseline (External Checkout — NOT Vendored)

- Repository: `https://github.com/JianhongBai/BaCon`
- Pinned commit: `f602de5a97e9eeff6666d091d0810dbaa1066c79`
- Upstream license: **MIT License**, Copyright (c) 2023 JianhongBai
- Usage boundary: Checked out in a separate external workspace (`WORK_ROOT/baselines/BaCon/`).
  Only the minimal hook-only patch (`adapters/bacon/official_f602de5.patch`) and
  packaged thin tensor/batch/context mapper (`src/prototail_ijcnn/adapters/bacon/mapping.py`)
  reside in this repo.

## 2. Archived Legacy Source (External Oracle — Only Method Allowlist Vendored)

- Repository: `https://github.com/taamnguyeen04/AloGCD_FGLT`
- Pinned commit: `403fa9c305ea573096fb6600c279d397035b1f9e`
- Wrapper path: `prototail-kit/runs/20261204-081844/full-no-teacher/kernel/run_script.py`
  - Wrapper SHA256: `b8832e3e8a0f268d6677bca68cb61fc2024481d3a65942164620b83bb68456cd`
  - Decoded ZIP SHA256: `a07db91db185f244b1f848112c551d607b83d10e61fa3e2fc216b4686c0de9a2`
- Repository root LICENSE: MIT License, Copyright (c) 2023 JianhongBai (inherited from BaCon fork).
- Vendored method allowlist (`src/prototail_ijcnn/legacy/`):
  `contracts.py`, `diagnostics.py`, `methods/prototail.py`, `pseudo/__init__.py`,
  `pseudo/paper_selector.py`, `pseudo/promotion_store.py`, plus stateless `utils.py`
  (`parse_block_index`). Original and vendored checksums are logged in
  `src/prototail_ijcnn/legacy/VENDOR_SHA256.json`.
- Minimal boundary refactor applied to `src/prototail_ijcnn/legacy/methods/prototail.py`
  and `pseudo/paper_selector.py` (preserving exact legacy math, verified against
  the frozen external oracle):
  1. Removed unused backbone attribute probe in `ProtoTailPlugin.optimizer_groups`
     so the method returns only method parameters and works with host-neutral facades.
  2. Added `"canonical"` branch resolution and explicit policy config keys
     (`supervision_view_policy`, `bank_assignment_policy`, `gate_reg_without_labeled`)
     so single-branch and two-branch adapters produce identical math under identical policies.
- Full extracted oracle remains strictly outside this repository at
  `WORK_ROOT/reference/legacy_full_no_teacher/`.

## 3. Backbone Weights & External Datasets (NOT Committed)

- DINOv2 source repository: `https://github.com/facebookresearch/dinov2`
  - Observed `main` HEAD commit at preparation: `7764ea0f912e53c92e82eb78a2a1631e92725fc8`
  - Pretrained weights file: `dinov2_vitb14_pretrain.pth` (346,378,731 bytes)
  - Weights SHA256: `0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73`
- DINOv1 source repository (stock official `JianhongBai/BaCon` default backbone; selectable via `CONFIG["model"]["backbone"] = "dino_vitb16"`):
  `https://github.com/facebookresearch/dino`
  - Observed `main` HEAD commit at preparation: `7c446df5b9f45747937fb0d72314eb9f7b66930a`
- Dataset authority: `https://www.kaggle.com/datasets/minhtmnguyntrn/imagenet100-cmc`
  (split manifests committed under `protocols/imagenet100_cmc/`; images are never committed).
