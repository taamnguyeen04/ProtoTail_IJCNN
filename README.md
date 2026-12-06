# ProtoTail_IJCNN

Paper-only method package for **ProtoTail** (latent part slot extraction,
class-conditioned prototype bank, adaptive capacity gates / Tail regularization,
method checkpoint helpers, host-neutral contracts, thin host adapters, and
ImageNet-100 CMC split lock manifests).

> **Architecture Boundary**: Baseline repositories (`JianhongBai/BaCon`, SimGCD,
> SELEx), complete legacy source archives, external host compatibility runtimes,
> full training configs, pretrained weights, datasets, notebooks, and run outputs
> live strictly **outside** this repository. See [docs/plugin_boundary.md](docs/plugin_boundary.md)
> and [docs/compatibility_delta.md](docs/compatibility_delta.md).

## Branch Layout

| Branch | Ownership | Scope |
| --- | --- | --- |
| `main` (shared base tags `ijcnn-shared-base-v1`, `v2`, `v3`) | Agent 1 | Shared contracts, packaged `prototail_ijcnn.adapters.*` (incl. official `dist_est` `[B]->[B,1]` boundary adapter), BaCon hook patch, vendored Full ProtoTail (Prototype + Tail + legacy pseudo component, teacher OFF default). |
| `idea1/reliability` | Agent 2 (seeded from `MAIN_BASE_SHA`) | Removes legacy pseudo component; implements Reliability candidate. |
| `idea2/contrastive-matching` | Agent 3 (seeded from `MAIN_BASE_SHA`) | Removes legacy pseudo component; implements Contrastive Matching candidate. |

## Editable Installation

```bash
pip install --no-deps --no-build-isolation -e .
```

## Quick Local Verification (CPU / Synthetic Only)

```bash
python scripts/audit_boundary.py
python -m unittest discover -s tests -v
```
