"""Leakage unit tests for ABIDE I data loading and CV splitters."""

import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_abide_aal
from src.splits import get_kfold_splits, get_loso_splits, load_config


class TestLeakage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config()
        cls.dataset = load_abide_aal(cls.config["dataset"]["cache_path"])

    def test_data_shapes_and_labels(self):
        """Verify expected subject/feature counts, binary recoding (0/1), and unique subject IDs."""
        connectivity_features = self.dataset["X"]
        asd_labels = self.dataset["y"]
        subject_ids = self.dataset["subject_id"]

        self.assertEqual(connectivity_features.shape, (1035, 6670))
        self.assertEqual(set(np.unique(asd_labels).tolist()), {0, 1})
        self.assertEqual(len(np.unique(subject_ids)), len(asd_labels))

    def test_kfold_no_subject_leakage(self):
        """Ensure no subject appears in both train and test in any 10-fold split."""
        asd_labels = self.dataset["y"]
        subject_ids = self.dataset["subject_id"]
        kfold_splits = get_kfold_splits(
            asd_labels,
            n_splits=self.config["cv"]["n_splits"],
            seed=self.config["cv"]["seed"],
        )

        all_test_indices = []
        for train_indices, test_indices in kfold_splits:
            self.assertTrue(set(train_indices).isdisjoint(test_indices))
            self.assertTrue(set(subject_ids[train_indices]).isdisjoint(subject_ids[test_indices]))
            self.assertEqual(len(train_indices) + len(test_indices), len(asd_labels))
            all_test_indices.extend(test_indices.tolist())

        # Every subject must be evaluated in exactly one test fold.
        self.assertEqual(sorted(all_test_indices), list(range(len(asd_labels))))

    def test_loso_no_subject_or_site_leakage(self):
        """Ensure the held-out site and its subjects never appear in LOSO training folds."""
        sites = self.dataset["site"]
        subject_ids = self.dataset["subject_id"]
        loso_splits = get_loso_splits(sites)

        all_test_indices = []
        for held_out_site, train_indices, test_indices in loso_splits:
            self.assertTrue(set(train_indices).isdisjoint(test_indices))
            self.assertTrue(set(subject_ids[train_indices]).isdisjoint(subject_ids[test_indices]))
            self.assertNotIn(held_out_site, set(sites[train_indices]))
            self.assertEqual(set(sites[test_indices]), {held_out_site})
            self.assertEqual(len(train_indices) + len(test_indices), len(sites))
            all_test_indices.extend(test_indices.tolist())

        self.assertEqual(sorted(all_test_indices), list(range(len(sites))))


if __name__ == "__main__":
    unittest.main()
