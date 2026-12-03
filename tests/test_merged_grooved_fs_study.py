"""Tests for the merged grooved-shell FS study."""

from __future__ import annotations

import unittest

from tools.generate_merged_grooved_fs_study import (
    DEFAULT_FS_VALUES,
    case_id,
)


class MergedGroovedFsStudyTest(unittest.TestCase):
    def test_default_fs_matrix_is_bracketed(self) -> None:
        self.assertEqual(DEFAULT_FS_VALUES, (0.15, 0.25, 0.40, 0.60))
        self.assertTrue(all(value > 0.0 for value in DEFAULT_FS_VALUES))

    def test_case_ids_are_fixed_width(self) -> None:
        self.assertEqual(case_id(0.15), "MERGED-E2-FS015")
        self.assertEqual(case_id(0.4), "MERGED-E2-FS040")


if __name__ == "__main__":
    unittest.main()
