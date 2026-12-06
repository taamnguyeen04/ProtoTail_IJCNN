"""Boundary, host-neutral contract, mock-adapter equivalence, and split-lock tests."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from prototail_ijcnn import (
    UNKNOWN_TARGET,
    CanonicalFeatures,
    DistributionBatch,
    HostModuleFacade,
    TrainingBatch,
    build_method,
    export_method_state,
    restore_method_state,
    to_canonical_model_output,
)
from prototail_ijcnn.adapters.bacon import (
    BACON_CAPABILITIES,
    BaConThinAdapter,
    adapt_distribution_batch_for_official_dist_est,
    adapt_distribution_loader_for_official_dist_est,
)
from prototail_ijcnn.adapters.selex import SELEX_CAPABILITIES, SELExThinAdapter
from prototail_ijcnn.adapters.simgcd import SIMGCD_CAPABILITIES, SimGCDThinAdapter
from prototail_ijcnn.candidate_base import CandidateMixin
from prototail_ijcnn.legacy.diagnostics import Observer, audit
from prototail_ijcnn.legacy.methods.prototail import ProtoTailPlugin
from prototail_ijcnn.legacy.pseudo import PromotionStore

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_repo_script(script_name: str):
    path = REPO_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(f"_script_{path.stem}", str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


audit_repo = _load_repo_script("audit_boundary.py").audit_repo
_extract_mod = _load_repo_script("extract_legacy.py")
extract_legacy = _extract_mod.extract
EXPECTED_MANIFESTS = _load_repo_script("lock_imagenet100.py").EXPECTED


class TestBoundaryAndContracts(unittest.TestCase):
    def test_boundary_audit_and_clean_import(self) -> None:
        report = audit_repo(REPO_ROOT)
        self.assertTrue(report["passed"])
        self.assertEqual(report["clean_import"], "CLEAN_IMPORT_OK")

    def test_extract_legacy_refuses_in_repo_destination(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_wrapper = Path(td) / "wrapper.py"
            fake_wrapper.write_text("BUNDLE_B64 = 'abc'\n", encoding="utf-8")
            orig_w, orig_b = _extract_mod.EXPECTED_WRAPPER, _extract_mod.EXPECTED_B64
            try:
                raw = fake_wrapper.read_bytes()
                _extract_mod.EXPECTED_WRAPPER = hashlib.sha256(raw).hexdigest()
                _extract_mod.EXPECTED_B64 = hashlib.sha256(b"abc").hexdigest()
                with self.assertRaisesRegex(ValueError, "OUTSIDE ProtoTail_IJCNN"):
                    extract_legacy(fake_wrapper, REPO_ROOT / "illegal_oracle_dest")
            finally:
                _extract_mod.EXPECTED_WRAPPER, _extract_mod.EXPECTED_B64 = orig_w, orig_b

    def test_clean_external_cwd_import_without_repo_on_sys_path(self) -> None:
        """Verify prototail_ijcnn and prototail_ijcnn.adapters.* import cleanly
        from outside the repo directory with repo root absent from sys.path."""
        with tempfile.TemporaryDirectory() as external_dir:
            code = "\n".join(
                [
                    "import sys",
                    f"assert {str(REPO_ROOT)!r} not in sys.path",
                    "import prototail_ijcnn",
                    "import prototail_ijcnn.adapters",
                    "import prototail_ijcnn.adapters.base",
                    "import prototail_ijcnn.adapters.bacon",
                    "import prototail_ijcnn.adapters.simgcd",
                    "import prototail_ijcnn.adapters.selex",
                    "from prototail_ijcnn.adapters.bacon import BaConThinAdapter, map_bacon_outputs",
                    "print('EXTERNAL_IMPORT_OK')",
                ]
            )
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=external_dir,
                env={k: v for k, v in __import__("os").environ.items() if k != "PYTHONPATH"},
                check=True,
                text=True,
                capture_output=True,
            )
            self.assertEqual(proc.stdout.strip(), "EXTERNAL_IMPORT_OK")

    def test_diagnostics_observer_is_clean_noop_before_setup(self) -> None:
        obs = Observer()
        self.assertFalse(obs.configured)
        obs("wrote", 0, 1)
        obs("bank_route", None, None, None, None, None, 0.7)
        obs("inline_targets", None, None, None, None, None, None, None, None, None)
        self.assertEqual(obs.disabled_events, set())
        self.assertTrue(obs.enabled)
        # Global audit singleton must also not self-disable when unconfigured
        self.assertEqual(audit.disabled_events, set())

    def test_optimizer_groups_returns_only_method_params_without_backbone_probe(self) -> None:
        facade = HostModuleFacade(host_name="plain_host")
        method = build_method("legacy_full")
        cfg = {
            "num_slots": 3,
            "learning_rate": 0.05,
            "gate_learning_rate": 0.1,
            "capacity_regularization_weight": 0.05,
        }
        method.attach(facade, cfg, num_classes=10, feature_dim=32)
        # Must work on plain facade (no .backbone / .contrastive_backbone) AND with model=None
        groups_facade = method.optimizer_groups(facade)
        groups_none = method.optimizer_groups(None)
        self.assertEqual(set(groups_facade.keys()), {"part", "gate"})
        self.assertEqual(set(groups_none.keys()), {"part", "gate"})

        part_ids = {id(p) for g in groups_facade["part"] for p in g["params"]}
        gate_ids = {id(p) for g in groups_facade["gate"] for p in g["params"]}
        self.assertTrue(part_ids.isdisjoint(gate_ids))
        all_method_ids = {id(p) for p in facade.prototail.parameters()}
        self.assertEqual(part_ids | gate_ids, all_method_ids)
        self.assertEqual(groups_facade["gate"][0]["weight_decay"], 0.0)
        self.assertEqual(groups_facade["gate"][0]["lr"], 0.1)
        self.assertEqual(groups_facade["part"][0]["lr"], 0.05)

    def test_single_branch_and_two_branch_mock_adapters_identical_under_same_policy(self) -> None:
        """Single-branch and two-branch adapters feeding the same canonical
        tensors into the same method with the same policy MUST match bitwise."""
        torch.manual_seed(123)
        B, N, D, C = 8, 16, 32, 10
        global_feat = torch.randn(2 * B, D, requires_grad=True)
        patches = torch.randn(2 * B, N, D, requires_grad=True)
        logits = torch.randn(2 * B, C, requires_grad=True)
        ce_global_unused = torch.randn(2 * B, D)

        policy_cfg = {
            "num_slots": 3,
            "part_weight": 0.5,
            "part_loss_weight": 1.0,
            "temperature": 0.1,
            "gate_regularization_weight": 0.05,
            "capacity_regularization_weight": 0.05,
            "learning_rate": 0.05,
            "gate_learning_rate": 0.1,
            "prototype_warmup_epochs": 0,
            "novel_prototype_end_epoch": 60,
            "prototype_momentum": 0.99,
            "pseudo_confidence": 0.7,
            "supervision_view_policy": "first_view",
            "bank_assignment_policy": "global_plus_part",
            "gate_reg_without_labeled": False,
            "eval_feature_mode": "original_parts_concat",
        }
        facade_1 = HostModuleFacade("single_mock")
        facade_2 = HostModuleFacade("two_mock")
        torch.manual_seed(77)
        m1 = build_method("legacy_full")
        m1.attach(facade_1, dict(policy_cfg), num_classes=C, feature_dim=D)
        torch.manual_seed(77)
        m2 = build_method("legacy_full")
        m2.attach(facade_2, dict(policy_cfg), num_classes=C, feature_dim=D)

        batch = TrainingBatch(
            views=(torch.zeros(B, 3, 8, 8), torch.zeros(B, 3, 8, 8)),
            known_targets=torch.tensor([0, 1, 2, 3, -1, -1, -1, -1]),
            labeled_mask=torch.tensor([True, True, True, True, False, False, False, False]),
            sample_ids=torch.arange(B),
            original_labeled_mask=torch.tensor([True, True, True, True, False, False, False, False]),
        )
        ctx = {
            "epoch": 35,
            "total_epochs": 200,
            "num_classes": C,
            "num_known_classes": 5,
            "estimated_frequencies": torch.linspace(100.0, 5.0, C),
        }

        single_adapter = SimGCDThinAdapter()
        two_adapter = BaConThinAdapter()

        g1, p1, l1 = global_feat.detach().clone().requires_grad_(True), patches.detach().clone().requires_grad_(True), logits.detach().clone().requires_grad_(True)
        g2, p2, l2 = global_feat.detach().clone().requires_grad_(True), patches.detach().clone().requires_grad_(True), logits.detach().clone().requires_grad_(True)

        out1 = m1.augment_output(single_adapter.map_outputs(global_features=g1, patch_tokens=p1, class_logits=l1, canonical=True))
        out2 = m2.augment_output(two_adapter.map_outputs(ce_global_features=ce_global_unused, ce_logits=l2, cl_global_features=g2, cl_patch_tokens=p2, canonical=False))

        for key in ("parts", "attention", "part_scores", "gates"):
            torch.testing.assert_close(out1.auxiliary["prototail"][key], out2.auxiliary["prototail"][key], atol=0.0, rtol=0.0)

        loss1 = m1.compute_losses(out1, batch, ctx)
        loss2 = m2.compute_losses(out2, batch, ctx)
        for key in ("part_classification", "gate_regularization", "capacity_regularization", "total"):
            torch.testing.assert_close(loss1[key], loss2[key], atol=0.0, rtol=0.0)

        loss1["total"].backward()
        loss2["total"].backward()
        torch.testing.assert_close(p1.grad, p2.grad, atol=0.0, rtol=0.0)
        torch.testing.assert_close(l1.grad, l2.grad, atol=0.0, rtol=0.0)
        torch.testing.assert_close(facade_1.prototail.parts.queries.grad, facade_2.prototail.parts.queries.grad, atol=0.0, rtol=0.0)
        torch.testing.assert_close(facade_1.prototail.prototypes.gate_logits.grad, facade_2.prototail.prototypes.gate_logits.grad, atol=0.0, rtol=0.0)

        m1.after_optimizer_step(out1, batch, ctx)
        m2.after_optimizer_step(out2, batch, ctx)
        torch.testing.assert_close(facade_1.prototail.prototypes.prototypes, facade_2.prototail.prototypes.prototypes, atol=0.0, rtol=0.0)

        pred1 = m1.predict(out1).features
        pred2 = m2.predict(out2).features
        torch.testing.assert_close(pred1, pred2, atol=0.0, rtol=0.0)

    def test_host_capability_status_honesty(self) -> None:
        self.assertTrue(BACON_CAPABILITIES.supported)
        self.assertFalse(SIMGCD_CAPABILITIES.supported)
        self.assertFalse(SELEX_CAPABILITIES.supported)
        self.assertIn("not_tested", SIMGCD_CAPABILITIES.status)
        self.assertIn("not_tested", SELEX_CAPABILITIES.status)

    def test_candidate_mixin_context_guards_and_checkpoint_active_restore(self) -> None:
        class DummyCandidate(CandidateMixin, ProtoTailPlugin):
            def __init__(self) -> None:
                super().__init__()
                self.support = nn.Linear(4, 2)
                self.active = False

        cand = DummyCandidate()
        facade = HostModuleFacade("cand_host")
        cand.attach(facade, {"num_slots": 3, "prototype_warmup_epochs": 30, "learning_rate": 0.05}, 10, 16)
        groups = cand.optimizer_groups(facade)
        self.assertEqual(len(groups["part"]), 2)

        clean_batch = TrainingBatch(
            views=(torch.zeros(4, 3, 4, 4), torch.zeros(4, 3, 4, 4)),
            known_targets=torch.tensor([0, 1, -1, -1]),
            labeled_mask=torch.tensor([True, True, False, False]),
            sample_ids=torch.arange(4),
            original_labeled_mask=torch.tensor([True, True, False, False]),
        )
        clean_ctx = {
            "epoch": 30,
            "total_epochs": 200,
            "teacher": None,
            "use_momentum_teacher": False,
            "promotion_store": None,
            "legacy_inline_pseudo_ce": False,
            "legacy_selector_enabled": False,
            "legacy_promotion_enabled": False,
        }
        cand.check_candidate_context(clean_batch, clean_ctx)

        # Teacher forbidden
        with self.assertRaises(RuntimeError):
            cand.check_candidate_context(clean_batch, {**clean_ctx, "use_momentum_teacher": True})
        # Non-empty promotion store forbidden
        store = PromotionStore(10, 5)
        store.add_accepted([(99, 1)])
        with self.assertRaises(RuntimeError):
            cand.check_candidate_context(clean_batch, {**clean_ctx, "promotion_store": store})
        # Legacy flags forbidden
        for flag in ("legacy_inline_pseudo_ce", "legacy_selector_enabled", "legacy_promotion_enabled"):
            with self.assertRaises(RuntimeError):
                cand.check_candidate_context(clean_batch, {**clean_ctx, flag: True})
        # Promoted mask mismatch forbidden
        bad_mask_batch = TrainingBatch(
            views=clean_batch.views,
            known_targets=torch.tensor([0, 1, 2, -1]),
            labeled_mask=torch.tensor([True, True, True, False]),
            sample_ids=clean_batch.sample_ids,
            original_labeled_mask=torch.tensor([True, True, False, False]),
        )
        with self.assertRaises(RuntimeError):
            cand.check_candidate_context(bad_mask_batch, clean_ctx)
        # Unlabeled GT leak forbidden
        leak_batch = TrainingBatch(
            views=clean_batch.views,
            known_targets=torch.tensor([0, 1, 7, -1]),
            labeled_mask=clean_batch.labeled_mask,
            sample_ids=clean_batch.sample_ids,
            original_labeled_mask=clean_batch.original_labeled_mask,
        )
        with self.assertRaises(RuntimeError):
            cand.check_candidate_context(leak_batch, clean_ctx)

        # Checkpoint export & restore restores cand.active from completed_epoch
        cand.active = True
        saved = export_method_state(cand, variant="idea1_reliability")
        cand2 = DummyCandidate()
        facade2 = HostModuleFacade("cand_host2")
        cand2.attach(facade2, {"num_slots": 3, "prototype_warmup_epochs": 30, "learning_rate": 0.05}, 10, 16)
        self.assertFalse(cand2.active)
        restore_method_state(cand2, saved, completed_epoch=31, total_epochs=200)
        self.assertTrue(cand2.active)
        restore_method_state(cand2, saved, completed_epoch=10, total_epochs=200)
        self.assertFalse(cand2.active)

    def test_bacon_adapter_converts_1d_distribution_mask_to_2d_for_official_dist_est(self) -> None:
        imgs = torch.randn(4, 3, 8, 8)
        targets = torch.tensor([0, 1, -1, -1], dtype=torch.long)
        sids = torch.tensor([10, 11, 12, 13], dtype=torch.long)
        mask_1d = torch.tensor([True, True, False, False], dtype=torch.bool)
        dbatch = DistributionBatch(
            images=imgs, known_targets=targets, sample_ids=sids, labeled_mask=mask_1d
        )
        # Converting DistributionBatch [B] -> [B, 1] preserves official dist_est[:, 0] contract
        out_imgs, out_targets, out_sids, out_mask = adapt_distribution_batch_for_official_dist_est(dbatch)
        self.assertEqual(tuple(out_mask.shape), (4, 1))
        torch.testing.assert_close(out_mask[:, 0], mask_1d)
        self.assertIs(out_imgs, imgs)
        self.assertIs(out_targets, targets)
        self.assertIs(out_sids, sids)
        # Original DistributionBatch mask stays 1D [B] for PaperDualSelector
        self.assertEqual(tuple(dbatch.labeled_mask.shape), (4,))

        # Loader wrapper preserves len and converts both 1D and already-2D masks cleanly
        mask_2d = mask_1d.unsqueeze(1)
        wrapped = adapt_distribution_loader_for_official_dist_est(
            [dbatch, (imgs, targets, sids, mask_1d), (imgs, targets, sids, mask_2d)]
        )
        self.assertEqual(len(wrapped), 3)
        for batch in wrapped:
            _, _, _, m = batch
            self.assertEqual(tuple(m.shape), (4, 1))
            torch.testing.assert_close(m[:, 0], mask_1d)

    def test_locked_imagenet100_cmc_manifests_and_checksums(self) -> None:
        cmc_dir = REPO_ROOT / "protocols" / "imagenet100_cmc"
        for fname, expected in EXPECTED_MANIFESTS.items():
            actual = hashlib.sha256((cmc_dir / fname).read_bytes()).hexdigest()
            self.assertEqual(actual, expected)
        lock_json = json.loads((cmc_dir / "lock" / "split.lock.json").read_text(encoding="utf-8"))
        self.assertEqual(lock_json["labeled_known"], 3166)
        self.assertEqual(lock_json["unlabeled_known"], 3146)
        self.assertEqual(lock_json["unlabeled_novel"], 5893)
        self.assertEqual(lock_json["train"], 12205)
        self.assertEqual(lock_json["test"], 5000)
        self.assertEqual(lock_json["min_class_support"], 6)
        self.assertEqual(lock_json["max_class_support"], 1280)
        tsv_sha = hashlib.sha256((cmc_dir / "lock" / "train_membership.tsv").read_bytes()).hexdigest()
        self.assertEqual(tsv_sha, "440df91d26880a3df1b7e8e800de44da445e690c8321b49fb3e66014f2518b39")


if __name__ == "__main__":
    unittest.main()
