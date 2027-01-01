"""Chunk versions: config/chunking.yaml, what it refuses, and the settings each version gives."""

import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import yaml
from analysis import RetrievalSettings
from indexing import (
    CUTTERS,
    ChunkSet,
    ChunkVersion,
    load_chunk_versions,
    resolve_chunk_versions_path,
)

from tests.paths import REPO_ROOT

WINDOW: dict[str, Any] = {
    "cutter": "window",
    "size": 1200,
    "overlap": 150,
    "cleanup": False,
    "context": False,
}


def changed(**changes: Any) -> ChunkVersion:
    """WINDOW as a version, with these values changed."""
    values: dict[str, Any] = WINDOW | changes
    return ChunkVersion(name="any", **values)


def recorded_settings(version: ChunkVersion) -> str:
    """What a run with this version and 8 Chunks records as its settings."""
    return RetrievalSettings(ChunkSet(version=version, embedding_model="nomic"), top_k=8).recorded()


class ChunkVersionsFileTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "chunking.yaml"

    def load(self, versions, **top):
        self.path.write_text(yaml.safe_dump({"default": "a", "versions": versions} | top))
        return load_chunk_versions(self.path)

    def refused(self, message, versions, **top):
        with self.assertRaisesRegex(ValueError, message):
            self.load(versions, **top)

    def test_the_shipped_file_holds_todays_version_as_default(self):
        version = load_chunk_versions(REPO_ROOT / "config" / "chunking.yaml").get()
        self.assertEqual(version, ChunkVersion(name="window-1200-150", **WINDOW))

    def test_the_shipped_file_holds_the_versions_to_compare(self):
        shipped = load_chunk_versions(REPO_ROOT / "config" / "chunking.yaml").versions
        self.assertEqual(
            {name: (v.cutter, v.size, v.cleanup, v.context) for name, v in shipped.items()},
            {
                "window-1200-150": ("window", 1200, False, False),
                "structure-1200": ("structure", 1200, True, False),
                "structure-1200-context": ("structure", 1200, True, True),
                "structure-2000-context": ("structure", 2000, True, True),
            },
        )

    def test_a_version_is_found_by_name_and_the_default_without_one(self):
        versions = self.load({"a": WINDOW, "b": WINDOW | {"cutter": "structure", "size": 900}})
        self.assertEqual(versions.get().name, "a")
        self.assertEqual((versions.get("b").name, versions.get("b").size), ("b", 900))
        with self.assertRaisesRegex(ValueError, "'c'.*a, b"):
            versions.get("c")

    def test_the_default_must_be_there_and_name_a_version(self):
        self.refused("'gone'", {"a": WINDOW}, default="gone")
        self.path.write_text(yaml.safe_dump({"versions": {"a": WINDOW}}))
        with self.assertRaisesRegex(ValueError, "default"):
            load_chunk_versions(self.path)

    def test_every_key_is_required_and_unknown_ones_are_refused(self):
        for key in WINDOW:
            entry = {k: v for k, v in WINDOW.items() if k != key}
            self.refused(rf"odd.*{key}", {"a": WINDOW, "odd": entry})
        self.refused("odd.*sise", {"a": WINDOW, "odd": WINDOW | {"sise": 1}})
        self.refused("odd.*name", {"a": WINDOW, "odd": WINDOW | {"name": "x"}})
        self.refused("extra", {"a": WINDOW}, extra=1)

    def test_bad_values_are_refused_naming_the_version(self):
        for change in (
            {"overlap": 1200},
            {"overlap": 1300},
            {"overlap": -1},
            {"size": 0, "overlap": 0},
            {"size": "1200"},
            {"cutter": "magic"},
        ):
            with self.subTest(change):
                self.refused("odd", {"a": WINDOW, "odd": WINDOW | change})

    def test_a_missing_or_unreadable_file_is_refused(self):
        with self.assertRaisesRegex(ValueError, "not found"):
            load_chunk_versions(self.path)
        for text in ("a: [", "- a", ""):
            self.path.write_text(text)
            with self.assertRaisesRegex(ValueError, "chunking.yaml"):
                load_chunk_versions(self.path)

    def test_the_path_comes_from_the_environment_or_the_image(self):
        with patch.dict("os.environ", {"CHUNKING_PATH": " x/y.yaml "}):
            self.assertEqual(resolve_chunk_versions_path(), Path("x/y.yaml"))
        with patch.dict("os.environ", {"CHUNKING_PATH": ""}):
            self.assertEqual(resolve_chunk_versions_path(), Path("/app/config/chunking.yaml"))


class RetrievalSettingsTest(unittest.TestCase):
    def test_a_window_version_gives_the_string_stored_findings_have(self):
        self.assertEqual(
            recorded_settings(ChunkVersion(name="any", **WINDOW)),
            "top_k=8;chunks=1200/150;embedding=nomic",
        )

    def test_a_structure_version_lists_all_its_effective_values(self):
        version = changed(cutter="structure")
        self.assertEqual(
            recorded_settings(version),
            "top_k=8;chunks=structure;revision=1;size=1200;overlap=150;cleanup=off;context=off;"
            "embedding=nomic",
        )

    def test_an_option_that_is_on_adds_its_revision(self):
        version = changed(cleanup=True, context=True)
        self.assertEqual(
            recorded_settings(version),
            "top_k=8;chunks=window;revision=1;size=1200;overlap=150;cleanup=on;context=on;"
            "cleanup_revision=1;context_revision=1;embedding=nomic",
        )

    def test_a_raised_revision_changes_the_settings_of_either_cutter(self):
        for cutter in ("window", "structure"):
            version = changed(cutter=cutter)
            before = recorded_settings(version)
            with patch.dict(CUTTERS, {cutter: CUTTERS[cutter]._replace(revision=2)}):
                after = recorded_settings(version)
            self.assertNotEqual(before, after)
            self.assertIn("revision=2", after)


if __name__ == "__main__":
    unittest.main()
