"""Iskelet testi: paket import edilebiliyor ve surum bilgisi var mi?"""

import unittest

import bozkurt
from bozkurt import dataset


class PackageSmokeTests(unittest.TestCase):
    def test_version_exists(self) -> None:
        parts = bozkurt.__version__.split(".")
        self.assertEqual(len(parts), 3)
        self.assertTrue(all(part.isdigit() for part in parts))

    def test_dataset_package_importable(self) -> None:
        self.assertIsNotNone(dataset)


if __name__ == "__main__":
    unittest.main()
