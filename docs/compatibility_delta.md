# Compatibility Delta, Legacy Pseudo Behavior, and Host Capabilities

## 1. Compatibility Delta Table (Official `JianhongBai/BaCon` `f602de5` vs `legacy_full_no_teacher`)

All baseline compatibility overrides live strictly in the **external** experiment
workspace (`WORK_ROOT/experiments/integration/bacon/legacy_compat.py` and
`runtime.py`), **never** in the paper-only `ProtoTail_IJCNN` package.
Two explicit run profiles are provided:
- `official_native`: stock `JianhongBai/BaCon` (`f602de5`) algorithm + DINO ViT-B/16 + thin plugin hooks (no silent replacement; NOT launched as an extra run).
- `legacy_compat`: explicit, logged reproduction profile matching archived `legacy_full_no_teacher` on top of the official `model/bacon.py` host trainer.

| Area | Official `JianhongBai/BaCon` (`f602de5`) | `legacy_full_no_teacher` (`legacy_compat`) | External Helper Location |
| --- | --- | --- | --- |
| Backbone & Finetune | `torch.hub` `dino_vitb16` (patch 16, 196 patches), finetune `blocks >= 11` | `dinov2_vitb14` without register tokens (dim 768, 224px, 256 patches, SHA256 logged), finetune `blocks >= 11` via `parse_block_index`; no silent fallback to DINOv1/random init | `legacy_compat.load_dinov2_backbone_compat`, `configure_finetune_blocks_compat` |
| Forward Prefix & Patch Exposure | Shared frozen CE prefix fed to both CE and CL block 11; discards patch tokens | Independent CE and CL frozen prefixes under `no_grad`, returning `(CLS, final_norm_patches)` in a single pass per branch without an extra ViT pass; `official_native` exposes CL patches in the same shared-prefix pass | `legacy_compat.forward_global_and_patches_compat`, `forward_shared_prefix_with_cl_patches_native` |
| Transforms, Split, Seeds & Order | `get_datasets` resets torch/numpy RNG to 416 then randomly re-seeds train via `torch.randint(0, 100000)` | Locked CMC manifests (`5d890ef...`, `7af8432...`) & isolated `RandomState(416)` (`train_membership.tsv` SHA256 `440df91...`), independent deterministic train `seed=0`, raw-row `sample_ids`, `known_targets=-1` for unlabeled, `WeightedRandomSampler(1.0, 3166/9039, N=12205)`, `batch=128`, `drop_last=True`, `workers=2` | `legacy_compat.build_imagenet100_cmc_dataloaders_compat` |
| Frequency Estimation | `model/dist_est.py` (KMeans + `bacon_rank`), every 10 epochs | `parametric_hungarian` soft-count on CE logits every 10 epochs + overwrite known classes `0..49` with exact ORIGINAL labeled support + EMA smoothing `0.5` + `distribution_logit_adjustment` (preserves reference novel descending mass mapping) | `legacy_compat.estimate_frequencies_parametric_hungarian_compat` |
| Promotion Masks | None | `PaperDualSelector` (Known epochs 30..120 step 10; Novel epochs 50..100 step 10) + persistent no-remap `PromotionStore`; effective `labeled_mask` gets promotions for native CE/SupCon while `original_labeled_mask` stays immutable for part CE & Known bank writes | `runtime.refresh_support_and_select`, `prepare_batch_preserving_original_mask` |
| Soft Contrastive Loss | `model/softconloss.py` (hardcoded `.cuda()`, `torch.bernoulli`) | Device-agnostic `torch.distributions.Binomial` + `SemiConLossCompat` (`clamp_min(1e-12)`), exact reference formula | `legacy_compat.soft_pseudo_label_contrastive_loss_compat` |
| Extra Inline Pseudo-CE | None | Swapped-view inline pseudo-CE on unlabeled samples: warmup 10, `conf >= 0.7`, weight `0.35`, skips promoted sample IDs (enabled ONLY when `extra_inline_pseudo_ce_enabled: true`) | `legacy_compat.extra_inline_pseudo_ce_compat` |
| Fused Part CE & Gate/Prototype Init | None | Orthogonal latent queries & non-trainable orthogonal bank `(C, 3, 768)`; STE top-k scorer; one-time epoch-0 gate warm-start with jitter; fused part CE on ORIGINAL labeled first view only (`part_weight=0.5, temp=0.1`); capacity MSE weight `0.05`; gate hinge scaling preserved; Known bank EMA `m=0.99` epochs `>=30`, unlabeled bank EMA epochs `30..60` inclusive with strict `conf > 0.7` across all rows `0..99` | Vendored `prototail_ijcnn.legacy.methods.prototail` |
| Momentum Teacher | Native self-distillation `teacher_out = student_out.detach()` | Native self-distillation KEPT ON; optional `GlobalEMATeacherCompat` (`m0=0.996`) OFF by default (`use_momentum_teacher: false`) in `legacy_full_no_teacher`, preserved in `legacy_full_with_teacher.yaml` | `legacy_compat.GlobalEMATeacherCompat` |
| Optimization & Backward Routing | Separate `loss_ce.backward()/optimizer_ce.step()` before `loss_cl.backward()/optimizer_cl.step()`; CLI default `wd=5e-5`; FP32 | Single unified backward of `baseline_losses['total'] + method_losses['total']` with `zero_grad` across all disjoint optimizers (`classification`, `contrastive`, `prototail_part`, `prototail_gate`), `wd=1e-4` (gate `wd=0.0`), one `GradScaler` (FP16), AMP skip guard skips EMA bank/teacher update; `T_max=200` with separate `--stop-after-epoch 145` | `runtime.backward_and_step`, `attach_to_official_models` |
| Evaluation Embedding & KMeans | Normalized CL CLS (768-D), `KMeans(K=100, random_state=0)` on test only | `method.predict(output).features` = `normalize(concat(normalize(CL CLS), normalize(gated mean slots)))` (1536-D, soft gates by `part_scores.argmax`), separate `sklearn_cpu` KMeans (`K=100, seed=0, n_init=10, max_iter=300`) on `unlabeled_train` (9,039) and `test` (5,000), v2 Hungarian + shot groups in `%` | `legacy_compat.evaluate_kmeans_compat`, `clustering_metrics_compat` |

## 2. Explicit Method & Three-Path Legacy Pseudo Behavior Table

A single boolean `enable_pseudo_labeling` is insufficient because legacy `main`
contains three distinct pseudo mechanisms. Every profile declares all switches
explicitly:

| Profile / Branch | Method Parts + Tail (`capacity_w`) | Known Selector (`30..120`) | Novel Selector (`50..100`) | Persistent Promotion Store | Extra Inline Swapped Pseudo-CE (`w=0.35`, warmup `10`) | EMA Model Teacher (`m0=0.996`) | Native BaCon Self-Distillation & SoftCon |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `main` — `legacy_full_no_teacher` (**default reproduce**) | ON (`0.05`, warm-start ON) | **ON** | **ON** | **ON** | **ON** | **OFF** | ON |
| `main` — `legacy_full_with_teacher` (preserved, not launched) | ON (`0.05`, warm-start ON) | **ON** | **ON** | **ON** | **ON** | **ON** | ON |
| `main` — `legacy_prototype_tail` (ablation reference, not launched) | ON (`0.05`, warm-start ON) | **OFF** | **OFF** | **OFF** | **OFF** | **OFF** | ON |
| `main` — `official_native_prototail` (stock BaCon + hooks, not launched) | ON (`0.05`, warm-start OFF) | **OFF** | **OFF** | **OFF** | **OFF** | **OFF** | ON |
| `idea1/reliability` (seeded ref for Agent 2) | ON + Reliability (Agent 2) | **OFF** | **OFF** | **OFF** | **OFF** | **OFF** | ON |
| `idea2/contrastive-matching` (seeded ref for Agent 3) | ON + Matching (Agent 3) | **OFF** | **OFF** | **OFF** | **OFF** | **OFF** | ON |

## 3. Host Adapter Capabilities & Support Status

| Host Baseline | Branch Layout | Adapter Module | Support Status | Notes |
| --- | --- | --- | --- | --- |
| **BaCon** (`JianhongBai/BaCon` `f602de5`) | Two branches (`classification`, `contrastive`) | `prototail_ijcnn.adapters.bacon` + `adapters/bacon/official_f602de5.patch` | **Implemented (local checks passed; GPU/dataset run NOT RUN)** | Hook-only patch verified via `git apply --check`; external `BaconRuntime` strictly separates `official_native` (`model.reg_loss` + `model.softconloss` + `model.dist_est`) from `legacy_compat` (declared archived compatibility helpers) and persists `best_test_acc` / `best_test_epoch` across resume. |
| **SimGCD** | Single branch (`canonical` / `student`) | `prototail_ijcnn.adapters.simgcd` | **CONTRACT ONLY — NOT YET SUPPORTED** | Declarative capability & tensor mapping only; no real SimGCD host hook patch implemented or tested yet. |
| **SELEx** | Single branch (`canonical` / `student`) | `prototail_ijcnn.adapters.selex` | **CONTRACT ONLY — NOT YET SUPPORTED** | Declarative capability & tensor mapping only; no real SELEx host hook patch implemented or tested yet. |
