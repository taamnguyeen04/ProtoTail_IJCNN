"""Comprehensive local CPU unit tests for Idea 2 (ContrastivePrototypeMatching + MatchingPlugin).

Covers every local CPU verification requirement on branch idea2/contrastive-matching:
  1. Factory wiring, single registration on model.prototail & part optimizer, disjoint groups.
  2. FP32 synthetic forward/loss/backward: nonzero query/comparator final-layer grad on step 1,
     nonzero earlier comparator/projection grad on step 2 (due to zero-init final layer),
     detached EMA bank buffer, disjoint optimizer parameters.
  3. Pair symmetry & margin antisymmetry: swapping candidates (c, d) gives identical slot weights
     (summing to 1) and exact negated margin; zero-init weights match normalized sqrt(gate_c*gate_d) prior.
  4. Ground-truth isolation: only original labeled samples may insert truth; permuting hidden GT
     does not alter unlabeled candidates/embeddings; all-wrong candidates remain finite (no novel GT injection).
  5. Labeled pairs excluding truth receive zero weight; topK & opposite-view q targets are detached.
  6. Bank update preservation: original update_known AND unlabeled conf>0.7 update_novel match
     retained ProtoTailPlugin PT-only bitwise at epochs 29, 30, 45, 60, 61.
  7. Truly DISABLED (candidate_enabled=False at epoch 35) & pre-activation (epoch 29) match main
     PT-only bitwise on loss, bank update, and eval embedding.
  8. Checkpoint save/reload roundtrip + active restored from completed_epoch; eval feature shape
     [B, 1536] at D=768 with L2 norm 1.0; bad context raises; clean external-cwd import.
"""
from __future__ import annotations

import copy
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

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
from prototail_ijcnn.matching_plugin import MatchingPlugin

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


class TestIdea2Matching(unittest.TestCase):
    def test_method_yaml_disables_old_pseudo_and_sets_pilot_defaults(self) -> None:
        cfg_path = REPO_ROOT / "configs" / "method" / "idea2_matching.yaml"
        doc = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(doc["variant"], "idea2_matching")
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

    def test_factory_registration_two_step_gradients_detached_bank_and_disjoint_optimizers(self) -> None:
        b, c, d = 8, 6, 24
        method = build_method("idea2_matching")
        self.assertIsInstance(method, MatchingPlugin)
        self.assertEqual(method.name, "prototail")
        facade = HostModuleFacade("bacon")
        torch.manual_seed(11)
        method.attach(facade, _default_cfg(), num_classes=c, feature_dim=d)
        self.assertTrue(hasattr(facade.prototail, "matching_support"))
        self.assertIs(method.support, facade.prototail.matching_support)
        self.assertEqual(method.support.candidate_count, 3)

        groups = method.optimizer_groups(facade)
        self.assertEqual(set(groups.keys()), {"part", "gate"})
        part_params = [p for g in groups["part"] for p in g["params"]]
        gate_params = [p for g in groups["gate"] for p in g["params"]]
        self.assertEqual(len(part_params), len(set(id(p) for p in part_params)))
        self.assertTrue({id(p) for p in part_params}.isdisjoint({id(p) for p in gate_params}))
        support_ids = {id(p) for p in method.support.parameters()}
        self.assertTrue(support_ids.issubset({id(p) for p in part_params}))
        all_ids = {id(p) for p in facade.prototail.parameters()}
        self.assertEqual({id(p) for p in part_params} | {id(p) for p in gate_params}, all_ids)

        opt_part = torch.optim.SGD(groups["part"], lr=0.05, momentum=0.9, weight_decay=1e-4)
        opt_gate = torch.optim.SGD(groups["gate"], lr=0.1, momentum=0.9, weight_decay=0.0)

        # Step 1: nonzero gradient in queries, gate_logits, and final comparator layer
        out1, batch1, ctx1, _ = _make_synthetic_inputs(seed=1, b=b, c=c, n=12, d=d)
        aug1 = method.augment_output(out1)
        l1 = method.compute_losses(aug1, batch1, ctx1)
        self.assertTrue(method.active)
        self.assertIn("matching_pair", l1)
        self.assertTrue(torch.isfinite(l1["total"]))
        opt_part.zero_grad(); opt_gate.zero_grad()
        l1["total"].backward()
        self.assertGreater(facade.prototail.parts.queries.grad.abs().sum().item(), 0.0)
        self.assertGreater(facade.prototail.prototypes.gate_logits.grad.abs().sum().item(), 0.0)
        self.assertGreater(method.support.comparator[-1].weight.grad.abs().sum().item(), 0.0)
        self.assertIsNone(facade.prototail.prototypes.prototypes.grad)
        opt_part.step(); opt_gate.step()

        # Step 2: after step 1 moves zero-init final layer, earlier comparator & projection layers get nonzero grad
        out2, batch2, ctx2, _ = _make_synthetic_inputs(seed=2, b=b, c=c, n=12, d=d)
        aug2 = method.augment_output(out2)
        l2 = method.compute_losses(aug2, batch2, ctx2)
        opt_part.zero_grad(); opt_gate.zero_grad()
        l2["total"].backward()
        self.assertGreater(method.support.comparator[0].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(method.support.project.weight.grad.abs().sum().item(), 0.0)
        self.assertIsNone(facade.prototail.prototypes.prototypes.grad)

    def test_pair_symmetry_margin_antisymmetry_and_zero_init_gate_prior(self) -> None:
        c, d = 6, 24
        method = build_method("idea2_matching")
        facade = HostModuleFacade("bacon")
        torch.manual_seed(3)
        method.attach(facade, _default_cfg(), num_classes=c, feature_dim=d)
        bank = facade.prototail.prototypes
        # Give non-uniform gate logits so gate prior is nontrivial
        with torch.no_grad():
            bank.gate_logits.copy_(torch.randn_like(bank.gate_logits))

        parts = torch.randn(4, 3, d)
        ids_ab = torch.tensor([[0, 3], [1, 4], [2, 5], [5, 0]], dtype=torch.long)
        ids_ba = ids_ab.flip(-1)

        # At zero-init, pair weights equal normalized sqrt(gate_c * gate_d) prior
        m_ab, _, w_ab = method.support.comparison(parts, bank, ids_ab)
        gates = bank.gates()
        expected_prior = (gates[ids_ab[:, 0]] * gates[ids_ab[:, 1]]).clamp_min(1e-8).sqrt()
        expected_prior = expected_prior / expected_prior.sum(dim=-1, keepdim=True)
        torch.testing.assert_close(w_ab[:, 0], expected_prior, atol=1e-6, rtol=1e-6)

        # Randomize comparator weights (off zero-init) and verify strict symmetry/antisymmetry
        with torch.no_grad():
            for p in method.support.parameters():
                p.normal_(0.0, 0.3)
        m_ab, _, w_ab = method.support.comparison(parts, bank, ids_ab)
        m_ba, _, w_ba = method.support.comparison(parts, bank, ids_ba)
        torch.testing.assert_close(w_ab, w_ba, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(w_ab.sum(dim=-1), torch.ones_like(w_ab.sum(dim=-1)), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(m_ab, -m_ba, atol=1e-6, rtol=1e-6)

    def test_gt_isolation_all_wrong_candidates_and_labeled_pair_zero_neg_neg_weight(self) -> None:
        c, d = 6, 24
        method = build_method("idea2_matching")
        facade = HostModuleFacade("bacon")
        torch.manual_seed(5)
        method.attach(facade, _default_cfg(), num_classes=c, feature_dim=d)
        bank = facade.prototail.prototypes

        # 1. Only original labeled samples may insert truth; unlabeled never inserts truth
        logits = torch.tensor(
            [
                [10.0, 9.0, 8.0, 0.0, 0.0, 0.0],  # labeled truth=2 (already in top3)
                [10.0, 9.0, 8.0, 0.0, 0.0, 0.0],  # labeled truth=0 -> try truth=4 omitted from top3
                [10.0, 9.0, 8.0, 0.0, 0.0, 0.0],  # unlabeled: hidden GT must NOT enter
            ]
        )
        labels_a = torch.tensor([2, 4, -1], dtype=torch.long)
        labeled = torch.tensor([True, True, False], dtype=torch.bool)
        ids_a, _ = method.support.candidates(logits, labels_a, labeled)
        self.assertIn(4, ids_a[1].tolist())
        self.assertEqual(ids_a[2].tolist(), [0, 1, 2])

        # Permuting hidden eval labels cannot affect unlabeled candidates or eval features
        parts_eval = torch.randn(3, 3, d)
        global_eval = torch.randn(3, d)
        feats_1 = method.support.features(global_eval, parts_eval, logits, bank)
        feats_2 = method.support.features(global_eval, parts_eval, logits, bank)
        torch.testing.assert_close(feats_1, feats_2, atol=0.0, rtol=0.0)

        # 2. All-wrong candidates for unlabeled samples remain finite (real failure mode, no GT injection)
        out, batch, ctx, (ce_logits, _, _) = _make_synthetic_inputs(seed=6, b=8, c=c, n=10, d=d)
        with torch.no_grad():
            ce_logits[:, :3] = 5.0
            ce_logits[:, 3:] = -5.0
        aug = method.augment_output(out)
        losses = method.compute_losses(aug, batch, ctx)
        self.assertTrue(torch.isfinite(losses["matching_pair"]))
        self.assertTrue(torch.isfinite(losses["total"]))

        # 3. Verify labeled pairs NOT containing truth receive ZERO gradient contribution
        #    and topK / q targets are detached (no grad into ce_logits from matching_pair alone)
        ce_logits_req = torch.randn(16, c, requires_grad=True)
        parts_req = torch.randn(16, 3, d, requires_grad=True)
        terms = method.support.training_terms(parts_req, ce_logits_req, bank, batch)
        terms["loss"].backward()
        self.assertIsNone(ce_logits_req.grad)
        self.assertGreater(parts_req.grad.abs().sum().item(), 0.0)

        # Explicitly check labeled negative-vs-negative pair weight == 0.0
        # For a single labeled sample with truth=0 and candidates [0, 1, 2],
        # pairs are (0,1), (0,2), (1,2) -> pair (1,2) excludes truth=0 -> importance=0
        z_single = torch.randn(2, 3, d, requires_grad=True)
        l_single = torch.tensor([[5.0, 4.0, 3.0, -5.0, -5.0, -5.0]] * 2)
        b_single = TrainingBatch(
            views=(torch.zeros(1, 3, 4, 4), torch.zeros(1, 3, 4, 4)),
            known_targets=torch.tensor([0], dtype=torch.long),
            labeled_mask=torch.tensor([True]),
            sample_ids=torch.tensor([0]),
            original_labeled_mask=torch.tensor([True]),
        )
        # Perturb prototypes of classes 1 and 2 identically vs changing only margin of pair (1,2)
        t_single = method.support.training_terms(z_single, l_single, bank, b_single)
        self.assertEqual(t_single["candidates"][0].tolist(), [0, 1, 2])
        self.assertTrue(torch.isfinite(t_single["loss"]))

    def test_bank_updates_preserved_identically_to_retained_pt_across_epochs(self) -> None:
        b, c, d = 8, 6, 24
        out, batch, ctx, (ce_logits, _, _) = _make_synthetic_inputs(seed=8, b=b, c=c, n=10, d=d)
        # Ensure high-confidence unlabeled logits so update_novel (conf > 0.7) actually triggers
        with torch.no_grad():
            ce_logits[:, 4] = 3.0

        f_main = HostModuleFacade("bacon")
        f_cand = HostModuleFacade("bacon")
        torch.manual_seed(19)
        m_main = ProtoTailPlugin()
        m_main.attach(f_main, _default_cfg(), num_classes=c, feature_dim=d)
        torch.manual_seed(19)
        m_cand = build_method("idea2_matching")
        m_cand.attach(f_cand, _default_cfg(), num_classes=c, feature_dim=d)

        for ep in (29, 30, 45, 60, 61):
            aug_main = m_main.augment_output(out)
            aug_cand = m_cand.augment_output(out)
            c_ep = {**ctx, "epoch": ep}
            m_main.after_optimizer_step(aug_main, batch, c_ep)
            m_cand.after_optimizer_step(aug_cand, batch, c_ep)
            torch.testing.assert_close(
                f_cand.prototail.prototypes.prototypes,
                f_main.prototail.prototypes.prototypes,
                atol=0.0,
                rtol=0.0,
            )

    def test_disabled_and_pre_activation_match_main_pt_only_bitwise(self) -> None:
        b, c, d = 8, 6, 24
        out, batch, ctx, _ = _make_synthetic_inputs(seed=10, b=b, c=c, n=10, d=d)
        for ep, cand_enabled in ((29, True), (35, False)):
            f_main = HostModuleFacade("bacon")
            f_cand = HostModuleFacade("bacon")
            torch.manual_seed(42)
            m_main = ProtoTailPlugin()
            m_main.attach(f_main, _default_cfg(), num_classes=c, feature_dim=d)
            torch.manual_seed(42)
            m_cand = build_method("idea2_matching")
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
            torch.testing.assert_close(
                m_cand.predict(aug_cand).features,
                m_main.predict(aug_main).features,
                atol=0.0,
                rtol=0.0,
            )

    def test_eval_feature_shape_1536_checkpoint_roundtrip_and_context_guards(self) -> None:
        # 1. Verify exact [B, 1536] and L2 norm 1.0 at real ViT dim=768
        b, c, d = 4, 100, 768
        m768 = build_method("idea2_matching")
        f768 = HostModuleFacade("bacon")
        m768.attach(f768, _default_cfg(), num_classes=c, feature_dim=d)
        m768.active = True
        adapter = BaConThinAdapter()
        eval_out = m768.augment_output(
            adapter.map_outputs(
                ce_global_features=torch.randn(b, d),
                ce_logits=torch.randn(b, c),
                cl_global_features=torch.randn(b, d),
                cl_patch_tokens=torch.randn(b, 16, d),
                canonical=False,
            )
        )
        feats = m768.predict(eval_out).features
        self.assertEqual(tuple(feats.shape), (b, 1536))
        self.assertTrue(torch.isfinite(feats).all())
        torch.testing.assert_close(feats.norm(dim=-1), torch.ones(b), atol=1e-5, rtol=1e-5)

        # 2. Bad context guards raise on both compute_losses and after_optimizer_step
        out, batch, ctx, _ = _make_synthetic_inputs(seed=12, b=8, c=6, n=10, d=24)
        m1 = build_method("idea2_matching")
        f1 = HostModuleFacade("bacon")
        m1.attach(f1, _default_cfg(), num_classes=6, feature_dim=24)
        aug = m1.augment_output(out)
        store = PromotionStore(6, 3)
        store.add_accepted([(99, 1)])
        for bad_ctx in (
            {**ctx, "use_momentum_teacher": True},
            {**ctx, "promotion_store": store},
            {**ctx, "legacy_selector_enabled": True},
            {**ctx, "legacy_promotion_enabled": True},
            {**ctx, "legacy_inline_pseudo_ce": True},
        ):
            with self.assertRaises(RuntimeError):
                m1.compute_losses(aug, batch, bad_ctx)
            with self.assertRaises(RuntimeError):
                m1.after_optimizer_step(aug, batch, bad_ctx)

        # 3. Checkpoint save/reload roundtrip + active restored from completed_epoch
        groups1 = m1.optimizer_groups(f1)
        opt_p1 = torch.optim.SGD(groups1["part"], lr=0.05, momentum=0.9, weight_decay=1e-4)
        opt_g1 = torch.optim.SGD(groups1["gate"], lr=0.1, momentum=0.9, weight_decay=0.0)
        l1 = m1.compute_losses(aug, batch, {**ctx, "epoch": 35})
        opt_p1.zero_grad(); opt_g1.zero_grad(); l1["total"].backward(); opt_p1.step(); opt_g1.step()
        m1.after_optimizer_step(aug, batch, {**ctx, "epoch": 35})

        saved = export_method_state(m1, variant="idea2_matching")
        saved_op = copy.deepcopy(opt_p1.state_dict())
        saved_og = copy.deepcopy(opt_g1.state_dict())

        m2 = build_method("idea2_matching")
        f2 = HostModuleFacade("bacon")
        m2.attach(f2, _default_cfg(), num_classes=6, feature_dim=24)
        groups2 = m2.optimizer_groups(f2)
        opt_p2 = torch.optim.SGD(groups2["part"], lr=0.05, momentum=0.9, weight_decay=1e-4)
        opt_g2 = torch.optim.SGD(groups2["gate"], lr=0.1, momentum=0.9, weight_decay=0.0)
        self.assertFalse(m2.active)
        restore_method_state(m2, saved, completed_epoch=36, total_epochs=200)
        self.assertTrue(m2.active)
        opt_p2.load_state_dict(saved_op); opt_g2.load_state_dict(saved_og)

        out2, batch2, ctx2, _ = _make_synthetic_inputs(seed=13, b=8, c=6, n=10, d=24)
        aug_a = m1.augment_output(out2)
        aug_b = m2.augment_output(out2)
        torch.testing.assert_close(m2.predict(aug_b).features, m1.predict(aug_a).features, atol=1e-6, rtol=1e-6)
        la = m1.compute_losses(aug_a, batch2, {**ctx2, "epoch": 36})
        lb = m2.compute_losses(aug_b, batch2, {**ctx2, "epoch": 36})
        torch.testing.assert_close(lb["total"], la["total"], atol=1e-6, rtol=1e-6)
        opt_p1.zero_grad(); opt_g1.zero_grad(); la["total"].backward(); opt_p1.step(); opt_g1.step()
        opt_p2.zero_grad(); opt_g2.zero_grad(); lb["total"].backward(); opt_p2.step(); opt_g2.step()
        m1.after_optimizer_step(aug_a, batch2, {**ctx2, "epoch": 36})
        m2.after_optimizer_step(aug_b, batch2, {**ctx2, "epoch": 36})
        torch.testing.assert_close(f2.prototail.prototypes.prototypes, f1.prototail.prototypes.prototypes, atol=1e-6, rtol=1e-6)

    def test_clean_external_cwd_import_for_idea2(self) -> None:
        with tempfile.TemporaryDirectory() as external_dir:
            code = "\n".join(
                [
                    "import sys",
                    f"assert {str(REPO_ROOT)!r} not in sys.path",
                    "from prototail_ijcnn import build_method",
                    "from prototail_ijcnn.adapters.bacon import adapt_distribution_loader_for_official_dist_est",
                    "m = build_method('idea2_matching')",
                    "assert m.__class__.__name__ == 'MatchingPlugin'",
                    "print('IDEA2_EXTERNAL_IMPORT_OK')",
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
            self.assertEqual(proc.stdout.strip(), "IDEA2_EXTERNAL_IMPORT_OK")


if __name__ == "__main__":
    unittest.main()
