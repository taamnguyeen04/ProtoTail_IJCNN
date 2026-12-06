"""Legacy ProtoTail method math, bank boundaries, selector/store, and shared math_utils tests."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adapters.bacon import map_bacon_outputs
from prototail_ijcnn import (
    HostModuleFacade,
    TrainingBatch,
    build_method,
    export_method_state,
    restore_method_state,
)
from prototail_ijcnn.legacy.pseudo import PaperDualSelector, PromotionStore
from prototail_ijcnn.legacy.pseudo.paper_selector import Snapshot
from prototail_ijcnn.math_utils import normalized_embedding, soft_slot_ema, weighted_part_logits


class TestLegacyMethodAndBank(unittest.TestCase):
    def _make_method(self, num_classes: int = 10, feat_dim: int = 16):
        torch.manual_seed(0)
        facade = HostModuleFacade("bacon")
        method = build_method("legacy_full")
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
            "eval_feature_mode": "original_parts_concat",
        }
        method.attach(facade, cfg, num_classes=num_classes, feature_dim=feat_dim)
        return facade, method

    def test_bank_update_epoch_boundaries_29_30_60_61_and_routing(self) -> None:
        """Verify zero-based bank boundaries:
        - epoch 29: NO writes (known or unlabeled)
        - epoch 30: known writes AND unlabeled writes (can route to known OR novel rows!)
        - epoch 60: known writes AND unlabeled writes
        - epoch 61: known writes ONLY (unlabeled writes stop after 60)
        """
        C, D, N = 10, 16, 8
        for epoch, expect_known, expect_unlabeled in [
            (29, False, False),
            (30, True, True),
            (60, True, True),
            (61, True, False),
        ]:
            facade, method = self._make_method(C, D)
            bank = facade.prototail.prototypes
            init_proto = bank.prototypes.detach().clone()

            # Sample 0: original labeled class 0
            # Sample 1: unlabeled high-conf routed to KNOWN class 2
            # Sample 2: unlabeled high-conf routed to NOVEL class 7
            B = 3
            torch.manual_seed(42)
            patches = torch.randn(2 * B, N, D)
            cl_global = torch.randn(2 * B, D)
            ce_logits = torch.zeros(2 * B, C)
            ce_logits[1, 2] = 5.0  # high confidence -> known row 2
            ce_logits[2, 7] = 5.0  # high confidence -> novel row 7

            out = method.augment_output(
                map_bacon_outputs(
                    ce_global_features=cl_global,
                    ce_logits=ce_logits,
                    cl_global_features=cl_global,
                    cl_patch_tokens=patches,
                )
            )
            batch = TrainingBatch(
                views=(torch.zeros(B, 3, 4, 4), torch.zeros(B, 3, 4, 4)),
                known_targets=torch.tensor([0, -1, -1]),
                labeled_mask=torch.tensor([True, False, False]),
                sample_ids=torch.tensor([10, 11, 12]),
                original_labeled_mask=torch.tensor([True, False, False]),
            )
            ctx = {"epoch": epoch, "total_epochs": 200, "num_known_classes": 5}
            method.after_optimizer_step(out, batch, ctx)

            after = bank.prototypes.detach()
            known_changed = not torch.equal(after[0], init_proto[0])
            unl_known_row_changed = not torch.equal(after[2], init_proto[2])
            unl_novel_row_changed = not torch.equal(after[7], init_proto[7])
            untouched_changed = not torch.equal(after[9], init_proto[9])

            self.assertEqual(known_changed, expect_known, f"epoch={epoch} known row 0")
            self.assertEqual(unl_known_row_changed, expect_unlabeled, f"epoch={epoch} unlabeled->known row 2")
            self.assertEqual(unl_novel_row_changed, expect_unlabeled, f"epoch={epoch} unlabeled->novel row 7")
            self.assertFalse(untouched_changed, f"epoch={epoch} untouched row 9")

    def test_strict_confidence_gt_0_7_inequality(self) -> None:
        facade, _ = self._make_method(10, 16)
        bank = facade.prototail.prototypes
        before = bank.prototypes.clone()
        parts = F.normalize(torch.randn(2, 3, 16), dim=-1)
        # Exactly 0.7 MUST NOT update; 0.7001 MUST update
        bank.update_novel(parts[:1], torch.tensor([6]), torch.tensor([0.7]), threshold=0.7, momentum=0.99)
        self.assertTrue(torch.equal(bank.prototypes[6], before[6]))
        bank.update_novel(parts[1:], torch.tensor([6]), torch.tensor([0.7001]), threshold=0.7, momentum=0.99)
        self.assertFalse(torch.equal(bank.prototypes[6], before[6]))

    def test_fused_part_ce_ignores_promoted_samples_uses_original_first_view_only(self) -> None:
        facade, method = self._make_method(10, 16)
        B = 4
        torch.manual_seed(9)
        patches = torch.randn(2 * B, 8, 16)
        cl_global = torch.randn(2 * B, 16)
        ce_logits = torch.randn(2 * B, 10)
        out = method.augment_output(
            map_bacon_outputs(
                ce_global_features=cl_global,
                ce_logits=ce_logits,
                cl_global_features=cl_global,
                cl_patch_tokens=patches,
            )
        )
        # Batch A: sample 2 is NOT promoted
        batch_a = TrainingBatch(
            views=(torch.zeros(B, 3, 4, 4), torch.zeros(B, 3, 4, 4)),
            known_targets=torch.tensor([0, 1, -1, -1]),
            labeled_mask=torch.tensor([True, True, False, False]),
            sample_ids=torch.arange(B),
            original_labeled_mask=torch.tensor([True, True, False, False]),
        )
        # Batch B: sample 2 WAS promoted into labeled_mask=True, known_targets=3,
        # while original_labeled_mask[2] stays False!
        batch_b = TrainingBatch(
            views=batch_a.views,
            known_targets=torch.tensor([0, 1, 3, -1]),
            labeled_mask=torch.tensor([True, True, True, False]),
            sample_ids=batch_a.sample_ids,
            original_labeled_mask=torch.tensor([True, True, False, False]),
        )
        ctx = {
            "epoch": 40,
            "total_epochs": 200,
            "num_known_classes": 5,
            "estimated_frequencies": torch.linspace(50.0, 5.0, 10),
        }
        loss_a = method.compute_losses(out, batch_a, ctx)
        loss_b = method.compute_losses(out, batch_b, ctx)
        torch.testing.assert_close(loss_a["part_classification"], loss_b["part_classification"], atol=0.0, rtol=0.0)
        torch.testing.assert_close(loss_a["total"], loss_b["total"], atol=0.0, rtol=0.0)

    def test_selector_and_promotion_store_no_remap_and_checkpoint_roundtrip(self) -> None:
        store = PromotionStore(num_classes=6, num_known_classes=3)
        self.assertEqual(store.add_accepted([(100, 1), (101, 2)]), 2)
        # No-remap: attempting to change sample 100 to class 0 is ignored
        self.assertEqual(store.add_accepted([(100, 0), (102, 4)]), 1)
        self.assertEqual(store.lookup([100, 101, 102, 999]), {100: 1, 101: 2, 102: 4})

        # Selector rejects unlabeled GT leak
        with self.assertRaises(RuntimeError):
            Snapshot(
                sample_ids=np.array([0, 1, 2]),
                features=np.zeros((3, 4), dtype=np.float32),
                probs=np.full((3, 6), 1.0 / 6.0, dtype=np.float32),
                known_targets=np.array([0, 4, -1]),  # sample 1 unlabeled but target=4!
                originally_labeled=np.array([True, False, False]),
            )

        sel = PaperDualSelector(n_known=3, n_classes=6, known_epochs=(30, 40), novel_epochs=(50, 60), seed=0)
        sel.executed_known.add(30)
        sel.previous_accepted_dbi = 1.234
        sel._promoted_classes = {1}

        facade, method = self._make_method(6, 16)
        state = export_method_state(method, variant="legacy_full", selector=sel, promotion_store=store)

        sel2 = PaperDualSelector(n_known=3, n_classes=6, known_epochs=(30, 40), novel_epochs=(50, 60), seed=0)
        store2 = PromotionStore(num_classes=6, num_known_classes=3)
        facade2, method2 = self._make_method(6, 16)
        restore_method_state(method2, state, completed_epoch=31, total_epochs=200, selector=sel2, promotion_store=store2)
        self.assertEqual(sel2.executed_known, {30})
        self.assertAlmostEqual(sel2.previous_accepted_dbi, 1.234)
        self.assertEqual(sel2._promoted_classes, {1})
        self.assertEqual(store2.export_state(), store.export_state())

    def test_shared_math_utils_soft_slot_ema_and_zero_mass_noop(self) -> None:
        facade, _ = self._make_method(4, 8)
        bank = facade.prototail.prototypes
        before = bank.prototypes.clone()
        parts = F.normalize(torch.randn(6, 3, 8), dim=-1)
        zero_q = torch.zeros(6, 4)
        quality = torch.ones(6, 3)
        res_zero = soft_slot_ema(bank, parts, zero_q, quality, momentum=0.99, reference_mass=1.0)
        self.assertFalse(bool(res_zero["updated"].any()))
        self.assertTrue(torch.equal(bank.prototypes, before))

        q = F.softmax(torch.randn(6, 4), dim=-1)
        res_pos = soft_slot_ema(bank, parts, q, quality, momentum=0.99, reference_mass=1.0)
        self.assertTrue(bool(res_pos["updated"].all()))
        self.assertFalse(torch.equal(bank.prototypes, before))
        norms = bank.prototypes.norm(dim=-1)
        torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=1e-4)

        wlogits = weighted_part_logits(parts, bank.prototypes, bank.gates(), quality=quality)
        self.assertEqual(tuple(wlogits.shape), (6, 4))
        emb = normalized_embedding(torch.randn(6, 8), parts, quality)
        self.assertEqual(tuple(emb.shape), (6, 16))
        torch.testing.assert_close(emb.norm(dim=-1), torch.ones(6), atol=1e-5, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
