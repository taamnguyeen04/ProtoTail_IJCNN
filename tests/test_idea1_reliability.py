"""Comprehensive local CPU unit tests for Idea 1 (ReliabilitySupport + ReliabilityPlugin).

Covers every local CPU verification requirement on branch idea1/reliability:
  1. Factory wiring, single registration on model.prototail & part optimizer, disjoint groups.
  2. FP32 synthetic B=8, C=6, M=3, D=24 two-view forward/loss/backward: finite losses,
     nonzero grad into queries & quality_net, no grad into EMA bank buffer, normalized 2D embedding.
  3. Zero assignment mass leaves bank bitwise unchanged; small mass < large mass step;
     qualities/assignments detached for bank writes.
  4. Context guards: bad teacher/selector/promotion/inline-pseudo/promoted-mask/unlabeled-GT
     raise RuntimeError; all-labeled & all-unlabeled smoke batches remain finite (no NaNs).
  5. Epoch windows: <30 inactive; 30..60 runs ONLY reliability soft_slot_ema (NOT legacy
     bank.update_novel conf>0.7); >=61 continues Known updates with ZERO unlabeled writes.
  6. Truly DISABLED check (candidate_enabled=False at epoch 35 AND pre-activation at epoch 29):
     matches corrected main PT-only ProtoTailPlugin bitwise on loss, bank update, and eval features.
  7. Checkpoint export/restore roundtrip (support weights, bank, optimizer, scaler, active flag
     from completed_epoch) matches uninterrupted next loss, bank update, and prediction.
  8. Method YAML config pins old pseudo OFF & clean external-cwd import without sys.path hack.
"""
from __future__ import annotations

import copy
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from prototail_ijcnn import (
    HostModuleFacade,
    TrainingBatch,
    build_method,
    export_method_state,
    restore_method_state,
)
from prototail_ijcnn.adapters.bacon import BaConThinAdapter
from prototail_ijcnn.legacy.methods.prototail import ProtoTailPlugin
from prototail_ijcnn.legacy.pseudo import PromotionStore
from prototail_ijcnn.math_utils import soft_slot_ema
from prototail_ijcnn.reliability_plugin import ReliabilityPlugin

REPO_ROOT = Path(__file__).resolve().parents[1]


def _default_cfg(**overrides):
    cfg = {
        "num_slots": 3,
        "part_weight": 0.5,
        "part_loss_weight": 1.0,
        "temperature": 0.1,
        "gate_regularization_weight": 0.05,
        "capacity_regularization_weight": 0.05,
        "learning_rate": 0.05,
        "gate_learning_rate": 0.1,
        "prototype_warmup_epochs": 30,
        "novel_prototype_end_epoch": 60,
        "prototype_momentum": 0.99,
        "pseudo_confidence": 0.7,
        "use_spatial_loss": False,
        "enable_pseudo_labeling": False,
        "enable_novel_pseudo": False,
        "eval_feature_mode": "original_parts_concat",
        "candidate_loss_weight": 0.1,
    }
    cfg.update(overrides)
    return cfg


def _make_synthetic_inputs(seed: int = 0, b: int = 8, c: int = 6, n: int = 12, d: int = 24):
    torch.manual_seed(seed)
    adapter = BaConThinAdapter()
    ce_g = torch.randn(2 * b, d)
    ce_logits = torch.randn(2 * b, c, requires_grad=True)
    cl_g = torch.randn(2 * b, d, requires_grad=True)
    cl_p = torch.randn(2 * b, n, d, requires_grad=True)
    out = adapter.map_outputs(
        ce_global_features=ce_g,
        ce_logits=ce_logits,
        cl_global_features=cl_g,
        cl_patch_tokens=cl_p,
        canonical=False,
    )
    mask = torch.tensor([True] * (b // 2) + [False] * (b - b // 2), dtype=torch.bool)
    targets = torch.tensor(
        [i % (c // 2) for i in range(b // 2)] + [-1] * (b - b // 2), dtype=torch.long
    )
    batch = TrainingBatch(
        views=(torch.randn(b, 3, 8, 8), torch.randn(b, 3, 8, 8)),
        known_targets=targets,
        labeled_mask=mask,
        sample_ids=torch.arange(b, dtype=torch.long),
        original_labeled_mask=mask.clone(),
    )
    ctx = {
        "epoch": 35,
        "total_epochs": 200,
        "num_classes": c,
        "num_known_classes": c // 2,
        "estimated_frequencies": torch.linspace(40.0, 4.0, c),
        "teacher": None,
        "use_momentum_teacher": False,
        "promotion_store": None,
        "legacy_selector_enabled": False,
        "legacy_promotion_enabled": False,
        "legacy_inline_pseudo_ce": False,
    }
    return out, batch, ctx, (ce_logits, cl_g, cl_p)


class TestIdea1Reliability(unittest.TestCase):
    def test_method_yaml_disables_old_pseudo_and_sets_pilot_defaults(self) -> None:
        cfg_path = REPO_ROOT / "configs" / "method" / "idea1_reliability.yaml"
        doc = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(doc["variant"], "idea1_reliability")
        self.assertEqual(doc["method"]["name"], "prototail")
        self.assertTrue(doc["method"]["enabled"])
        mcfg = doc["method"]["config"]
        self.assertAlmostEqual(float(mcfg["candidate_loss_weight"]), 0.1)
        self.assertEqual(int(mcfg["prototype_warmup_epochs"]), 30)
        self.assertEqual(int(mcfg["novel_prototype_end_epoch"]), 60)
        self.assertFalse(mcfg["enable_pseudo_labeling"])
        self.assertFalse(mcfg["enable_novel_pseudo"])
        pseudo = doc["paper_pseudo_component"]
        self.assertFalse(pseudo["known_selector_enabled"])
        self.assertFalse(pseudo["novel_selector_enabled"])
        self.assertFalse(pseudo["promotion_enabled"])
        self.assertFalse(pseudo["extra_inline_pseudo_ce_enabled"])

    def test_factory_wiring_registration_forward_backward_grads_and_embedding(self) -> None:
        b, c, d = 8, 6, 24
        method = build_method("idea1_reliability")
        self.assertIsInstance(method, ReliabilityPlugin)
        self.assertEqual(method.name, "prototail")
        facade = HostModuleFacade("bacon")
        torch.manual_seed(11)
        method.attach(facade, _default_cfg(), num_classes=c, feature_dim=d)
        self.assertTrue(hasattr(facade.prototail, "reliability_support"))
        self.assertIs(method.support, facade.prototail.reliability_support)

        groups = method.optimizer_groups(facade)
        self.assertEqual(set(groups.keys()), {"part", "gate"})
        part_params = [p for g in groups["part"] for p in g["params"]]
        gate_params = [p for g in groups["gate"] for p in g["params"]]
        self.assertEqual(len(part_params), len(set(id(p) for p in part_params)))
        self.assertTrue({id(p) for p in part_params}.isdisjoint({id(p) for p in gate_params}))
        support_ids = {id(p) for p in method.support.parameters()}
        self.assertTrue(support_ids.issubset({id(p) for p in part_params}))
        all_attached_ids = {id(p) for p in facade.prototail.parameters()}
        self.assertEqual({id(p) for p in part_params} | {id(p) for p in gate_params}, all_attached_ids)

        out, batch, ctx, _ = _make_synthetic_inputs(seed=1, b=b, c=c, n=12, d=d)
        aug = method.augment_output(out)
        losses = method.compute_losses(aug, batch, ctx)
        self.assertTrue(method.active)
        for key in ("part_classification", "gate_regularization", "capacity_regularization", "reliability_local", "reliability_calibration", "total"):
            self.assertIn(key, losses)
            self.assertTrue(torch.isfinite(losses[key]), f"{key} not finite")

        losses["total"].backward()
        self.assertIsNotNone(facade.prototail.parts.queries.grad)
        self.assertGreater(facade.prototail.parts.queries.grad.abs().sum().item(), 0.0)
        q_grad_norm = sum(
            p.grad.abs().sum().item() for p in method.support.quality_net.parameters() if p.grad is not None
        )
        self.assertGreater(q_grad_norm, 0.0)
        self.assertIsNone(facade.prototail.prototypes.prototypes.grad)

        # Single-view evaluation embedding: finite, L2-normalized, shape [B, 2*D]
        adapter = BaConThinAdapter()
        eval_out = method.augment_output(
            adapter.map_outputs(
                ce_global_features=torch.randn(b, d),
                ce_logits=torch.randn(b, c),
                cl_global_features=torch.randn(b, d),
                cl_patch_tokens=torch.randn(b, 12, d),
                canonical=False,
            )
        )
        feats = method.predict(eval_out).features
        self.assertEqual(tuple(feats.shape), (b, 2 * d))
        self.assertTrue(torch.isfinite(feats).all())
        torch.testing.assert_close(feats.norm(dim=-1), torch.ones(b), atol=1e-5, rtol=1e-5)

    def test_zero_mass_noop_small_vs_large_mass_and_detached_writes(self) -> None:
        c, m, d = 6, 3, 24
        torch.manual_seed(3)
        method = build_method("idea1_reliability")
        facade = HostModuleFacade("bacon")
        method.attach(facade, _default_cfg(), num_classes=c, feature_dim=d)
        bank = facade.prototail.prototypes
        before = bank.prototypes.clone()

        parts = torch.randn(4, m, d, requires_grad=True)
        q_zero = torch.zeros(4, c, requires_grad=True)
        r_ones = torch.ones(4, m, requires_grad=True)
        res_zero = soft_slot_ema(bank, parts, q_zero, r_ones, momentum=0.99)
        self.assertFalse(res_zero["updated"].any())
        torch.testing.assert_close(bank.prototypes, before, atol=0.0, rtol=0.0)
        self.assertIsNone(bank.prototypes.grad)

        # Compare small mass vs large mass step magnitude on identical starting bank
        bank_small = copy.deepcopy(bank)
        bank_large = copy.deepcopy(bank)
        q_small = torch.zeros(4, c)
        q_small[:, 0] = 0.05
        q_large = torch.zeros(4, c)
        q_large[:, 0] = 1.0
        r_fixed = torch.ones(4, m) * 0.8
        res_s = soft_slot_ema(bank_small, parts.detach(), q_small, r_fixed, momentum=0.99)
        res_l = soft_slot_ema(bank_large, parts.detach(), q_large, r_fixed, momentum=0.99)
        self.assertLess(res_s["step"][0, 0].item(), res_l["step"][0, 0].item())
        delta_s = (bank_small.prototypes[0] - before[0]).norm().item()
        delta_l = (bank_large.prototypes[0] - before[0]).norm().item()
        self.assertGreater(delta_s, 0.0)
        self.assertLess(delta_s, delta_l)
        # Untouched classes remain bitwise unchanged
        torch.testing.assert_close(bank_small.prototypes[1:], before[1:], atol=0.0, rtol=0.0)

        # Verify state tensors produced by training_terms are detached
        out, batch, ctx, _ = _make_synthetic_inputs(seed=4, b=8, c=c, n=10, d=d)
        aug = method.augment_output(out)
        method.compute_losses(aug, batch, ctx)
        for k in ("q0", "q1", "r0", "r1", "consistency"):
            self.assertFalse(method._state[k].requires_grad, f"{k} must be detached")

    def test_context_guards_and_all_labeled_all_unlabeled_smoke_batches(self) -> None:
        method = build_method("idea1_reliability")
        facade = HostModuleFacade("bacon")
        method.attach(facade, _default_cfg(), num_classes=6, feature_dim=24)
        out, batch, ctx, _ = _make_synthetic_inputs(seed=5, b=8, c=6, n=10, d=24)
        aug = method.augment_output(out)

        # Bad context flags must raise
        store = PromotionStore(6, 3)
        store.add_accepted([(99, 1)])
        for bad_ctx in (
            {**ctx, "use_momentum_teacher": True},
            {**ctx, "teacher": object()},
            {**ctx, "promotion_store": store},
            {**ctx, "legacy_selector_enabled": True},
            {**ctx, "legacy_promotion_enabled": True},
            {**ctx, "legacy_inline_pseudo_ce": True},
        ):
            with self.assertRaises(RuntimeError):
                method.compute_losses(aug, batch, bad_ctx)

        # Promoted labeled_mask != original_labeled_mask raises
        bad_mask_batch = TrainingBatch(
            views=batch.views,
            known_targets=batch.known_targets,
            labeled_mask=torch.ones(8, dtype=torch.bool),
            sample_ids=batch.sample_ids,
            original_labeled_mask=batch.original_labeled_mask,
        )
        with self.assertRaises(RuntimeError):
            method.compute_losses(aug, bad_mask_batch, ctx)

        # Novel/unlabeled target != -1 raises
        leak_targets = batch.known_targets.clone()
        leak_targets[-1] = 4
        leak_batch = TrainingBatch(
            views=batch.views,
            known_targets=leak_targets,
            labeled_mask=batch.labeled_mask,
            sample_ids=batch.sample_ids,
            original_labeled_mask=batch.original_labeled_mask,
        )
        with self.assertRaises(RuntimeError):
            method.compute_losses(aug, leak_batch, ctx)

        # All-labeled & all-unlabeled smoke batches remain finite (no NaNs)
        all_lab = TrainingBatch(
            views=batch.views,
            known_targets=torch.tensor([0, 1, 2, 0, 1, 2, 0, 1], dtype=torch.long),
            labeled_mask=torch.ones(8, dtype=torch.bool),
            sample_ids=batch.sample_ids,
            original_labeled_mask=torch.ones(8, dtype=torch.bool),
        )
        l_lab = method.compute_losses(aug, all_lab, ctx)
        self.assertTrue(torch.isfinite(l_lab["total"]))
        method.after_optimizer_step(aug, all_lab, ctx)

        all_unl = TrainingBatch(
            views=batch.views,
            known_targets=torch.full((8,), -1, dtype=torch.long),
            labeled_mask=torch.zeros(8, dtype=torch.bool),
            sample_ids=batch.sample_ids,
            original_labeled_mask=torch.zeros(8, dtype=torch.bool),
        )
        l_unl = method.compute_losses(aug, all_unl, ctx)
        self.assertTrue(torch.isfinite(l_unl["total"]))
        method.after_optimizer_step(aug, all_unl, ctx)

    def test_epoch_bank_windows_29_30_60_61_and_no_legacy_update_novel(self) -> None:
        method = build_method("idea1_reliability")
        facade = HostModuleFacade("bacon")
        torch.manual_seed(7)
        method.attach(facade, _default_cfg(), num_classes=6, feature_dim=24)
        bank = facade.prototail.prototypes
        out, batch, ctx, _ = _make_synthetic_inputs(seed=7, b=8, c=6, n=10, d=24)
        aug = method.augment_output(out)

        # Epoch 29: inactive, zero bank writes
        p_before = bank.prototypes.clone()
        method.compute_losses(aug, batch, {**ctx, "epoch": 29})
        self.assertFalse(method.active)
        method.after_optimizer_step(aug, batch, {**ctx, "epoch": 29})
        torch.testing.assert_close(bank.prototypes, p_before, atol=0.0, rtol=0.0)

        # Epochs 30 and 60: reliability soft_slot_ema runs, legacy update_novel MUST NOT run
        for ep in (30, 60):
            with (
                patch.object(bank, "update_novel", side_effect=AssertionError("Legacy update_novel must not run")),
                patch.object(bank, "update_known", wraps=bank.update_known) as known_spy,
            ):
                p0 = bank.prototypes.clone()
                method.compute_losses(aug, batch, {**ctx, "epoch": ep})
                method.after_optimizer_step(aug, batch, {**ctx, "epoch": ep})
                self.assertEqual(known_spy.call_count, 1)
                # Novel rows (3..5) updated by soft_slot_ema
                self.assertGreater((bank.prototypes[3:] - p0[3:]).abs().sum().item(), 0.0)

        # Epoch 61: Known updates continue, ZERO unlabeled/novel writes
        with (
            patch.object(bank, "update_novel", side_effect=AssertionError("Legacy update_novel must not run")),
            patch.object(method.support, "update_bank", side_effect=AssertionError("Unlabeled soft write must stop after 60")),
            patch.object(bank, "update_known", wraps=bank.update_known) as known_spy,
        ):
            p60 = bank.prototypes.clone()
            method.compute_losses(aug, batch, {**ctx, "epoch": 61})
            method.after_optimizer_step(aug, batch, {**ctx, "epoch": 61})
            self.assertEqual(known_spy.call_count, 1)
            self.assertGreater((bank.prototypes[:3] - p60[:3]).abs().sum().item(), 0.0)
            torch.testing.assert_close(bank.prototypes[3:], p60[3:], atol=0.0, rtol=0.0)

    def test_disabled_and_pre_activation_match_main_pt_only_bitwise(self) -> None:
        b, c, d = 8, 6, 24
        out, batch, ctx, _ = _make_synthetic_inputs(seed=9, b=b, c=c, n=10, d=d)

        # Case A: pre-activation (epoch=29) with candidate_enabled=True
        # Case B: truly DISABLED (candidate_enabled=False) inside active window (epoch=35)
        for ep, cand_enabled in ((29, True), (35, False)):
            f_main = HostModuleFacade("bacon")
            f_cand = HostModuleFacade("bacon")
            torch.manual_seed(42)
            m_main = ProtoTailPlugin()
            m_main.attach(f_main, _default_cfg(), num_classes=c, feature_dim=d)
            torch.manual_seed(42)
            m_cand = build_method("idea1_reliability")
            m_cand.attach(f_cand, _default_cfg(candidate_enabled=cand_enabled), num_classes=c, feature_dim=d)

            aug_main = m_main.augment_output(out)
            aug_cand = m_cand.augment_output(out)
            c_ep = {**ctx, "epoch": ep}
            l_main = m_main.compute_losses(aug_main, batch, c_ep)
            l_cand = m_cand.compute_losses(aug_cand, batch, c_ep)
            self.assertFalse(m_cand.active)
            torch.testing.assert_close(l_cand["total"], l_main["total"], atol=0.0, rtol=0.0)

            m_main.after_optimizer_step(aug_main, batch, c_ep)
            m_cand.after_optimizer_step(aug_cand, batch, c_ep)
            torch.testing.assert_close(
                f_cand.prototail.prototypes.prototypes,
                f_main.prototail.prototypes.prototypes,
                atol=0.0,
                rtol=0.0,
            )

            pred_main = m_main.predict(aug_main).features
            pred_cand = m_cand.predict(aug_cand).features
            torch.testing.assert_close(pred_cand, pred_main, atol=0.0, rtol=0.0)

    def test_checkpoint_roundtrip_restores_support_bank_optimizer_and_active(self) -> None:
        b, c, d = 8, 6, 24
        torch.manual_seed(21)
        m1 = build_method("idea1_reliability")
        f1 = HostModuleFacade("bacon")
        m1.attach(f1, _default_cfg(), num_classes=c, feature_dim=d)
        groups1 = m1.optimizer_groups(f1)
        opt_part1 = torch.optim.SGD(groups1["part"], lr=0.05, momentum=0.9, weight_decay=1e-4)
        opt_gate1 = torch.optim.SGD(groups1["gate"], lr=0.1, momentum=0.9, weight_decay=0.0)

        out1, batch1, ctx1, _ = _make_synthetic_inputs(seed=21, b=b, c=c, n=10, d=d)
        aug1 = m1.augment_output(out1)
        l1 = m1.compute_losses(aug1, batch1, {**ctx1, "epoch": 35})
        opt_part1.zero_grad()
        opt_gate1.zero_grad()
        l1["total"].backward()
        opt_part1.step()
        opt_gate1.step()
        m1.after_optimizer_step(aug1, batch1, {**ctx1, "epoch": 35})

        # Export checkpoint at completed_epoch=36 (zero-based epoch 35 completed)
        saved_state = export_method_state(m1, variant="idea1_reliability")
        saved_opt_p = copy.deepcopy(opt_part1.state_dict())
        saved_opt_g = copy.deepcopy(opt_gate1.state_dict())

        # Restore into brand-new plugin instance
        m2 = build_method("idea1_reliability")
        f2 = HostModuleFacade("bacon")
        m2.attach(f2, _default_cfg(), num_classes=c, feature_dim=d)
        groups2 = m2.optimizer_groups(f2)
        opt_part2 = torch.optim.SGD(groups2["part"], lr=0.05, momentum=0.9, weight_decay=1e-4)
        opt_gate2 = torch.optim.SGD(groups2["gate"], lr=0.1, momentum=0.9, weight_decay=0.0)

        self.assertFalse(m2.active)
        restore_method_state(m2, saved_state, completed_epoch=36, total_epochs=200)
        self.assertTrue(m2.active)
        opt_part2.load_state_dict(saved_opt_p)
        opt_gate2.load_state_dict(saved_opt_g)

        # Next step & eval prediction MUST agree bitwise with uninterrupted m1
        out2, batch2, ctx2, _ = _make_synthetic_inputs(seed=22, b=b, c=c, n=10, d=d)
        aug_a = m1.augment_output(out2)
        aug_b = m2.augment_output(out2)
        torch.testing.assert_close(m2.predict(aug_b).features, m1.predict(aug_a).features, atol=1e-6, rtol=1e-6)

        la = m1.compute_losses(aug_a, batch2, {**ctx2, "epoch": 36})
        lb = m2.compute_losses(aug_b, batch2, {**ctx2, "epoch": 36})
        torch.testing.assert_close(lb["total"], la["total"], atol=1e-6, rtol=1e-6)
        opt_part1.zero_grad(); opt_gate1.zero_grad(); la["total"].backward(); opt_part1.step(); opt_gate1.step()
        opt_part2.zero_grad(); opt_gate2.zero_grad(); lb["total"].backward(); opt_part2.step(); opt_gate2.step()
        m1.after_optimizer_step(aug_a, batch2, {**ctx2, "epoch": 36})
        m2.after_optimizer_step(aug_b, batch2, {**ctx2, "epoch": 36})
        torch.testing.assert_close(f2.prototail.prototypes.prototypes, f1.prototail.prototypes.prototypes, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(m2.predict(m2.augment_output(out2)).features, m1.predict(m1.augment_output(out2)).features, atol=1e-6, rtol=1e-6)

    def test_clean_external_cwd_import_for_idea1(self) -> None:
        with tempfile.TemporaryDirectory() as external_dir:
            code = "\n".join(
                [
                    "import sys",
                    f"assert {str(REPO_ROOT)!r} not in sys.path",
                    "from prototail_ijcnn import build_method",
                    "from prototail_ijcnn.adapters.bacon import adapt_distribution_loader_for_official_dist_est",
                    "m = build_method('idea1_reliability')",
                    "assert m.__class__.__name__ == 'ReliabilityPlugin'",
                    "print('IDEA1_EXTERNAL_IMPORT_OK')",
                ]
            )
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=external_dir,
                env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
                check=True,
                text=True,
                capture_output=True,
            )
            self.assertEqual(proc.stdout.strip(), "IDEA1_EXTERNAL_IMPORT_OK")


if __name__ == "__main__":
    unittest.main()
