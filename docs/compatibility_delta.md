# Compatibility Delta, Official-Native vs Legacy Profiles, and Host Capabilities

## 1. Profile Separation: Official BaCon + Full ProtoTail (Default) vs `legacy_compat` (Historical Comparison)

All host orchestration, baseline compatibility helpers, backbone loaders, and run
configs live strictly in the **external** experiment workspace
(`WORK_ROOT/experiments/integration/bacon/runtime.py`, `legacy_compat.py`,
`config_builder.py`, and `WORK_ROOT/experiments/configs/bacon/*.yaml`), **never**
inside the paper-only `ProtoTail_IJCNN` package.

Two distinct baseline execution profiles are supported explicitly (and enforced
against accidental profile renaming in both `config_builder.py` and `BaconRuntime`):

1. **`official_native` — Official BaCon + Full ProtoTail (DEFAULT notebook profile)**:
   - Host config: `official_bacon_prototail_full_no_teacher.yaml` (`method_config: configs/method/legacy_full.yaml`, `use_momentum_teacher: false`).
   - **Native BaCon baseline algorithm (`JianhongBai/BaCon` `f602de5`) kept intact**:
     - Official shared frozen prefix forward (`forward_shared_prefix_with_cl_patches_native`, exposing CL final patch tokens in the same single pass without adding a second ViT pass).
     - Official `DistillLoss` (self-distillation `teacher_out = student_out.detach()`).
     - Official supervised CE loss.
     - Official `model.reg_loss.compute_reg_loss`.
     - Official `model.loss.info_nce_logits` and `model.loss.SupConLoss`.
     - Official `model.softconloss.compute_softconloss`.
     - Official `model.dist_est.dist_est` (unmodified `model/dist_est.py` invoked via `prototail_ijcnn.adapters.bacon.OfficialDistEstLoaderAdapter`, which converts 1D `[B]` distribution masks to 2D `[B, 1]` strictly at the adapter boundary for official `mask_lab_[:, 0]`).
   - **Full ProtoTail method components (clearly separated from native BaCon losses)**:
     - Latent Parts (`M=3`, orthogonal init, `part_weight=0.5`, `temp=0.1`, original labeled first view).
     - Tail Adaptive Capacity Gate (`capacity_w=0.05`, STE top-k, epoch-0 warm-start from `estimated_frequencies`, `gate_lr=0.1, wd=0.0`, `part_lr=0.05`).
     - Legacy 3-path pseudo components on `main`: `PaperDualSelector` (Known `30..120` step 10; Novel `50..100` step 10), persistent no-remap `PromotionStore`, and extra inline swapped-view pseudo-CE (`w=0.35`, warmup `10`, `conf>=0.7`, skips promoted IDs, logged separately from `native_bacon_total`).
     - EMA model teacher (`GlobalEMATeacher`): **OFF** (`use_momentum_teacher: false`).
2. **`legacy_compat` — Historical Comparison Option (archived `AloGCD_FGLT` runtime)**:
   - Host config: `legacy_full_no_teacher.yaml` (`profile: legacy_compat`, `frequency_estimation_mode: parametric_hungarian`, `use_momentum_teacher: false`).
   - Preserved strictly as an explicit opt-in option for historical comparison against archived run `pt-diag-full-no-teacher-20261204-081844` (independent CE/CL frozen prefixes, `parametric_hungarian` frequency estimation with known support overwrite + EMA `0.5`, Binomial `SemiConLossCompat` & `distribution_regularizer_compat`).

## 2. Explicit Experiment Settings vs Stock Official `JianhongBai/BaCon` (`f602de5`) Defaults

Even under `profile: official_native`, the IJCNN ImageNet-100 CMC experiment
uses explicit experimental settings that differ from stock `model/bacon.py` /
`run_imagenet100.sh` defaults. Every difference is declared in YAML/`CONFIG` and
printed at startup by `BaconRuntime.configure_startup`:

| Area | Stock Official `JianhongBai/BaCon` (`f602de5`) | Default Notebook (`official_native` + Full ProtoTail) | Historical Option (`legacy_compat`) |
| --- | --- | --- | --- |
| Backbone & Finetune | `torch.hub` `dino_vitb16` (patch 16, 196 patches), finetune `blocks >= 11` | **Explicit experiment config**: `dinov2_vitb14` (no register tokens, dim `768`, `224x224`, `256` patches, pinned SHA256 `0b8b82f8...`), finetune `blocks >= 11` via `parse_block_index`; `dino_vitb16` also supported via `CONFIG["model"]["backbone"]` | Same (`dinov2_vitb14`, SHA256 `0b8b82f8...`) |
| Forward Prefix & Patch Exposure | Shared frozen CE prefix fed to CE & CL block 11; discards patches | **Official shared frozen prefix**, exposing CL final normalized patches in the same pass (`forward_shared_prefix_with_cl_patches_native`) | Independent CE & CL frozen prefixes (`forward_global_and_patches_compat`) |
| Dataset Split & Seeding | `get_datasets` resets RNG to 416 then randomly re-seeds train via `torch.randint(0, 100000)` | **Explicit experiment config**: Locked ImageNet-100 CMC manifests (`5d890ef...`, `7af8432...`) & isolated `RandomState(416)` (`train_membership.tsv` SHA256 `440df91...`, `3166/3146/5893`), deterministic `train_seed=0`, raw-row `sample_ids`, `known_targets=-1` for unlabeled, `WeightedRandomSampler(1.0, 3166/9039, N=12205)` | Same locked CMC split |
| Frequency Estimation | `model/dist_est.py` (KMeans + Hungarian alignment), every 10 epochs | **Official `model/dist_est.py`** (`frequency_estimation_mode: official_dist_est`), invoked via thin `[B] -> [B, 1]` mask adapter boundary (`OfficialDistEstLoaderAdapter`), every 10 epochs | `parametric_hungarian` on CE logits + known support overwrite + EMA `0.5` |
| Native BaCon Losses | `DistillLoss`, supervised CE, `model/reg_loss.py`, `info_nce_logits`, `SupConLoss`, `model/softconloss.py` | **Official primitives called directly** (`compute_reg_loss`, `compute_softconloss`, `DistillLoss`, `info_nce_logits`, `SupConLoss`); reported separately as `native_bacon_total` | `distribution_regularizer_compat` + `soft_pseudo_label_contrastive_loss_compat` (Binomial + `clamp_min(1e-12)`) |
| Hyperparameters & Optimization | `batch_size=256`, `num_workers=8`, `test_freq=1`, `wd=5e-5`, FP32, separate CE then CL backward; `run_imagenet100.sh` uses `--alpha 0` (CLI default `0.8`) | **Explicit experiment config**: `batch_size=128`, `num_workers=2`, `eval_interval=5`, `wd=1e-4` (gate `0.0`), `alpha=0.8`, `beta=0.5`, `tro=0.5`, `FP16` unified single backward + `GradScaler` across 4 disjoint optimizers, AMP skip guard, `T_max=200` separated from `stop_after_epoch=145` with persisted `best_state` across resume | Same training schedule & optimizer layout |
| ProtoTail Method & 3-Path Pseudo | None | **Full ProtoTail (ON, teacher OFF)**: Latent Parts (`M=3`), Tail Adaptive Capacity Gate (`capacity_w=0.05`, warm-start ep0), `PaperDualSelector` (Known `30..120`, Novel `50..100`), `PromotionStore` (no-remap), extra inline swapped pseudo-CE (`w=0.35`, warmup `10`, `conf>=0.7`, skips promoted IDs, reported separately) | Same Full ProtoTail math & switches |
| Evaluation Embedding & KMeans | 768-D normalized CL CLS on test only | 1536-D ProtoTail `method.predict(output).features` (`CL CLS + gated mean slots`), separate `sklearn_cpu` KMeans (`K=100, seed=0, n_init=10, max_iter=300`) on `unlabeled_train` (9,039) and `test` (5,000) | Same evaluation protocol |

## 3. Explicit Method & Three-Path Legacy Pseudo Behavior Table

| Config / Branch | Baseline Profile | Method Parts + Tail (`capacity_w`) | Known Selector (`30..120`) | Novel Selector (`50..100`) | Persistent Promotion Store | Extra Inline Swapped Pseudo-CE (`w=0.35`, warmup `10`) | EMA Model Teacher (`m0=0.996`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `official_bacon_prototail_full_no_teacher.yaml` (**DEFAULT notebook**) | `official_native` (`official_dist_est`) | ON (`0.05`, warm-start ON) | **ON** | **ON** | **ON** | **ON** | **OFF** |
| `official_bacon_prototail_pt_only.yaml` (PT-only ablation, NOT default) | `official_native` (`official_dist_est`) | ON (`0.05`, warm-start ON) | **OFF** | **OFF** | **OFF** | **OFF** | **OFF** |
| `legacy_full_no_teacher.yaml` (historical comparison option) | `legacy_compat` (`parametric_hungarian`) | ON (`0.05`, warm-start ON) | **ON** | **ON** | **ON** | **ON** | **OFF** |
| `legacy_full_with_teacher.yaml` (preserved, not launched) | `legacy_compat` (`parametric_hungarian`) | ON (`0.05`, warm-start ON) | **ON** | **ON** | **ON** | **ON** | **ON** |
| `legacy_prototype_tail_no_teacher.yaml` (legacy PT-only ablation) | `legacy_compat` (`parametric_hungarian`) | ON (`0.05`, warm-start ON) | **OFF** | **OFF** | **OFF** | **OFF** | **OFF** |
| `idea1/reliability` (Agent 2 branch, untouched) | Shared base | ON + Reliability (Agent 2) | **OFF** | **OFF** | **OFF** | **OFF** | **OFF** |
| `idea2/contrastive-matching` (Agent 3 branch, untouched) | Shared base | ON + Matching (Agent 3) | **OFF** | **OFF** | **OFF** | **OFF** | **OFF** |

## 4. Host Adapter Capabilities & Support Status

| Host Baseline | Branch Layout | Adapter Module | Support Status | Notes |
| --- | --- | --- | --- | --- |
| **BaCon** (`JianhongBai/BaCon` `f602de5`) | Two branches (`classification`, `contrastive`) | `prototail_ijcnn.adapters.bacon` + `adapters/bacon/official_f602de5.patch` | **Implemented (local CPU/synthetic checks passed; GPU/dataset run NOT RUN)** | Hook-only patch modifies only `model/bacon.py`; `OfficialDistEstLoaderAdapter` converts 1D `[B]` distribution masks to 2D `[B, 1]` at the adapter boundary for unmodified official `model/dist_est.py`; `BaconRuntime` strictly enforces `official_native` vs `legacy_compat` separation and persists `best_state` across resume. |
| **SimGCD** | Single branch (`canonical` / `student`) | `prototail_ijcnn.adapters.simgcd` | **CONTRACT ONLY — NOT YET SUPPORTED** | Declarative capability & tensor mapping only; no real SimGCD host hook patch implemented or tested yet. |
| **SELEx** | Single branch (`canonical` / `student`) | `prototail_ijcnn.adapters.selex` | **CONTRACT ONLY — NOT YET SUPPORTED** | Declarative capability & tensor mapping only; no real SELEx host hook patch implemented or tested yet. |
