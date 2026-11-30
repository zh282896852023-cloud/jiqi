import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.optim import Adam

import splitter
from app import atomic_write_json, choose_resume_checkpoint, json_safe
from models.factory import build_model, normalize_architecture, resolve_checkpoint_architecture
from runner import atomic_save_checkpoint, checkpoint_payload, load_checkpoint_model, resolve_best_epoch, scheduler_signature, summarize_confusion


class WorkbenchTests(unittest.TestCase):
    def test_atomic_json_write_and_replace(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            atomic_write_json(path, {"status": "running", "值": 1})
            atomic_write_json(path, {"status": "completed", "值": 2})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["值"], 2)
            atomic_write_json(path, {"best": float("inf"), "loss": float("nan")})
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("Infinity", text)
            self.assertNotIn("NaN", text)
            self.assertEqual(json.loads(text), {"best": None, "loss": None})
            self.assertIsNone(json_safe(float("-inf")))
            self.assertFalse(path.with_name("state.json.tmp").exists())

    def test_atomic_checkpoint_contains_model_state_dict(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best_unet.pth"
            atomic_save_checkpoint(path, {
                "epoch": 1,
                "model_state_dict": {"weight": torch.tensor([1.0, 2.0])},
                "val_loss": 0.25,
            })
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(checkpoint["epoch"], 1)
            self.assertTrue(torch.equal(checkpoint["model_state_dict"]["weight"], torch.tensor([1.0, 2.0])))
            self.assertFalse(path.with_name("best_unet.pth.tmp").exists())

    def test_confusion_metrics_exclude_zero_union_classes(self):
        confusion = np.zeros((13, 13), dtype=np.int64)
        confusion[7, 7] = 80
        confusion[7, 1] = 10
        confusion[1, 7] = 10
        confusion[1, 1] = 50
        summary = summarize_confusion(confusion)
        self.assertEqual(summary["total_pixels"], 150)
        self.assertAlmostEqual(summary["pixel_accuracy"], 130 / 150)
        self.assertAlmostEqual(summary["per_class"][7]["iou"], 0.8)
        self.assertAlmostEqual(summary["per_class"][1]["iou"], 50 / 70)
        self.assertAlmostEqual(summary["miou"], (0.8 + 50 / 70) / 2)
        self.assertEqual(summary["evaluated_classes"], 2)
        self.assertIsNone(summary["per_class"][0]["iou"])
        self.assertFalse(summary["per_class"][0]["included"])


class SplitTests(unittest.TestCase):
    def test_ratio_validation(self):
        self.assertEqual(splitter.validate_ratios({"train": 60, "val": 20, "test": 20}), {"train": 60, "val": 20, "test": 20})
        for bad in (
            {"train": 60, "val": 20, "test": 30},
            {"train": 0, "val": 50, "test": 50},
            {"train": "x", "val": 50, "test": 50},
            {"train": 99, "val": 1, "test": 0},
        ):
            with self.assertRaises(ValueError):
                splitter.validate_ratios(bad)

    def test_expected_counts_sum_to_total(self):
        self.assertEqual(splitter.expected_counts(5000, {"train": 60, "val": 20, "test": 20}), {"train": 3000, "val": 1000, "test": 1000})
        counts = splitter.expected_counts(5001, {"train": 50, "val": 25, "test": 25})
        self.assertEqual(sum(counts.values()), 5001)
        counts = splitter.expected_counts(5000, {"train": 33, "val": 33, "test": 34})
        self.assertEqual(sum(counts.values()), 5000)

    def test_plan_split_is_reproducible_and_disjoint(self):
        rows = [
            {"image": f"data/x/{index:04d}.png", "mask": f"data/y/{index:04d}.png", "group": "dataA", "split": "train"}
            for index in range(200)
        ]
        ratios = {"train": 60, "val": 20, "test": 20}
        first = splitter.plan_split(rows, ratios, 7)
        second = splitter.plan_split(rows, ratios, 7)
        other = splitter.plan_split(rows, ratios, 8)
        self.assertEqual(first, second)
        self.assertNotEqual(first, other)
        self.assertEqual(len({row["image"] for row in first}), 200)
        self.assertEqual(Counter(row["split"] for row in first), Counter({"train": 120, "val": 40, "test": 40}))
        self.assertTrue(all(row["mask"].replace("y/", "x/") == row["image"] for row in first))


class ResumeCheckpointTests(unittest.TestCase):
    def test_resume_checkpoint_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            for name in ("last_unet.pth", "best_unet.pth", "epoch_0002.pth"):
                (run_dir / name).write_bytes(b"checkpoint")
            self.assertEqual(choose_resume_checkpoint(run_dir, "unet").name, "last_unet.pth")
            self.assertEqual(choose_resume_checkpoint(run_dir, "unet", "best_unet.pth").name, "best_unet.pth")
            self.assertEqual(choose_resume_checkpoint(run_dir, "unet", "epoch_0002.pth").name, "epoch_0002.pth")
            for invalid in ("../best_unet.pth", "last_fcn.pth", "epoch_0009.pth", "other.pth"):
                with self.assertRaises(ValueError):
                    choose_resume_checkpoint(run_dir, "unet", invalid)


class ArchitectureTests(unittest.TestCase):
    def test_legacy_checkpoint_defaults_to_unet(self):
        self.assertEqual(resolve_checkpoint_architecture({}), "unet")
        self.assertEqual(resolve_checkpoint_architecture({"architecture": None}), "unet")
        self.assertEqual(resolve_checkpoint_architecture({"architecture": "deeplabv3plus"}), "deeplabv3plus")

    def test_unknown_architecture_rejected(self):
        with self.assertRaises(ValueError):
            normalize_architecture("segformer")
        self.assertEqual(normalize_architecture(None), "unet")
        self.assertEqual(normalize_architecture(""), "unet")

    def test_checkpoint_payload_has_resume_fields(self):
        model = build_model("unet")
        optimizer = Adam(model.parameters(), lr=0.001)
        config = {
            "architecture": "unet", "optimizer": "adam", "scheduler": "step",
            "step_size": 2, "gamma": 0.5, "t_max": 0, "eta_min": 0.0,
            "plateau_factor": 0.5, "plateau_patience": 2,
        }
        payload = checkpoint_payload(3, model, optimizer, None, config, [{"epoch": 3, "val_loss": 0.5}], 0.4, 0.5, {"sha256": "abc", "counts": {"train": 1}}, paused=True)
        for key in ("model_state_dict", "optimizer_state_dict", "completed_epoch", "history", "config",
                    "best_val_loss", "split_sha256", "split_counts", "rng", "architecture", "num_classes", "paused"):
            self.assertIn(key, payload)
        self.assertEqual(payload["completed_epoch"], 3)
        self.assertEqual(payload["architecture"], "unet")
        self.assertTrue(payload["paused"])

    def test_checkpoint_payload_keeps_best_epoch(self):
        model = build_model("unet")
        optimizer = Adam(model.parameters(), lr=0.001)
        config = {"architecture": "unet", "optimizer": "adam", "scheduler": "none"}
        payload = checkpoint_payload(8, model, optimizer, None, config, [], 0.3, 0.6,
                                     {"sha256": "abc", "counts": {"train": 1}}, best_epoch=3)
        self.assertEqual(payload["completed_epoch"], 8)
        self.assertEqual(payload["best_epoch"], 3)

    def test_scheduler_signature_tracks_optimizer(self):
        base = {"scheduler": "cosine", "optimizer": "adam", "t_max": 10, "eta_min": 0.0}
        self.assertNotEqual(scheduler_signature(base), scheduler_signature({**base, "optimizer": "adamw"}))
        self.assertEqual(scheduler_signature(base), scheduler_signature({**base, "optimizer": "adam"}))

    def test_resolve_best_epoch(self):
        history = [{"epoch": 1, "val_loss": 0.5}, {"epoch": 2, "val_loss": 0.3}]
        self.assertEqual(resolve_best_epoch({"best_epoch": 1, "epoch": 3}, history), 1)
        self.assertEqual(resolve_best_epoch({"epoch": 3}, history), 2)
        self.assertEqual(resolve_best_epoch({"epoch": 3}, []), 3)

    def test_cross_architecture_load_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best_unet.pth"
            model = build_model("unet")
            atomic_save_checkpoint(path, {
                "epoch": 1,
                "architecture": "unet",
                "num_classes": 13,
                "model_state_dict": model.state_dict(),
            })
            loaded, _, architecture = load_checkpoint_model(path, torch.device("cpu"))
            self.assertEqual(architecture, "unet")
            self.assertIsInstance(loaded, torch.nn.Module)
            with self.assertRaises(RuntimeError):
                load_checkpoint_model(path, torch.device("cpu"), "fcn")


if __name__ == "__main__":
    unittest.main()
