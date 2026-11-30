import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from app import atomic_write_json
from runner import atomic_save_checkpoint, summarize_confusion


class WorkbenchTests(unittest.TestCase):
    def test_atomic_json_write_and_replace(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            atomic_write_json(path, {"status": "running", "值": 1})
            atomic_write_json(path, {"status": "completed", "值": 2})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["值"], 2)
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


if __name__ == "__main__":
    unittest.main()
