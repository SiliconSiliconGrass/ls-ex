"""Tests for merged grooved-shell FS report helpers."""

from __future__ import annotations

import unittest

from tools.summarize_merged_grooved_fs_study import classify


class MergedGroovedFsSummaryTest(unittest.TestCase):
    def test_classification_separates_extremes(self) -> None:
        self.assertEqual(classify(0.95, 5), "underfragmented")
        self.assertEqual(classify(0.55, 180), "over-eroded")
        self.assertEqual(classify(0.50, 5), "over-eroded")
        self.assertEqual(classify(0.70, 180), "erosion-heavy")
        self.assertEqual(classify(0.85, 180), "candidate")
        self.assertEqual(classify(0.97, 180), "review")


if __name__ == "__main__":
    unittest.main()
