"""Acceptance checks for the JSON file cache."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.cache import cache_slug, make_cache_key, read_latest_cache, write_cache_entry


class CacheTests(unittest.TestCase):
    def test_make_cache_key_is_stable_for_equivalent_payloads(self) -> None:
        first_key = make_cache_key({"company": "Sobha", "depth": "Standard"})
        second_key = make_cache_key({"depth": "Standard", "company": "Sobha"})

        self.assertEqual(first_key, second_key)

    def test_write_and_read_latest_cache_entry(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir_name:
            temp_dir = Path(temp_dir_name)
            cache_key = make_cache_key("Brigade Group", "search")

            write_cache_entry(
                "search-results",
                "Brigade Group",
                cache_key,
                {"version": 1},
                cache_dir=temp_dir,
            )
            write_cache_entry(
                "search-results",
                "Brigade Group",
                cache_key,
                {"version": 2},
                cache_dir=temp_dir,
            )

            hit = read_latest_cache(
                "search-results",
                "Brigade Group",
                cache_key,
                lambda payload: payload,
                cache_dir=temp_dir,
            )

            self.assertIsNotNone(hit)
            self.assertEqual(hit.value, {"version": 2})
            self.assertTrue(hit.path.name.startswith("brigade-group--search-results"))

    def test_read_latest_cache_skips_malformed_newer_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir_name:
            temp_dir = Path(temp_dir_name)
            cache_key = make_cache_key("Adani Realty", "report")

            write_cache_entry(
                "generated-report",
                "Adani Realty",
                cache_key,
                {"ok": True},
                cache_dir=temp_dir,
            )
            malformed_path = (
                temp_dir
                / f"{cache_slug('Adani Realty')}--generated-report--{cache_key}--999999999999999999Z.json"
            )
            malformed_path.write_text("{not valid json", encoding="utf-8")

            hit = read_latest_cache(
                "generated-report",
                "Adani Realty",
                cache_key,
                lambda payload: payload,
                cache_dir=temp_dir,
            )

            self.assertIsNotNone(hit)
            self.assertEqual(hit.value, {"ok": True})


if __name__ == "__main__":
    unittest.main()
