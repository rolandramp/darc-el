"""`prompts-export` and `prompts-import`: the prompt history to and from a file, by the CLI."""

import contextlib
import io
import os
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch

from analysis.history_zip import read_history_zip, write_history_zip
from analysis.prompt_sets import PromptSetVersion
from analysis.prompt_store import Neo4jPromptSetRepository, reset_seeded
from infra.neo4j import Neo4jConnection
from vocabulary import Property
from workspace import MemoryStorage

import analyze_cli
from tests.fakes import InMemoryPromptSetRepository
from tests.paths import SEED_ZIP
from tests.test_history_zip import version, yaml_text
from tests.typed import present

NEO4J_TEST_URI = os.getenv("NEO4J_TEST_URI")

OVERPOTENTIAL = Property.OVERPOTENTIAL
STABILITY = Property.STABILITY

HISTORY = [
    version(OVERPOTENTIAL, 1, note="η in mV"),
    version(STABILITY, 2, note="seeded from config/prompts"),
    version(STABILITY, 3, created_at="2026-12-21T08:00:00+00:00"),
]


def database(*versions: PromptSetVersion) -> InMemoryPromptSetRepository:
    repository = InMemoryPromptSetRepository()
    repository.import_versions(versions)
    return repository


class PromptsCliFixture(unittest.TestCase):
    def setUp(self):
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder)
        self.file = folder / "prompt history.zip"

    def run_cli(self, command: str, repository, *args: str) -> tuple[int, str, str]:
        """The exit code, stdout and stderr of the command on this database and self.file,
        or on the path of a `--file` in args: the last one counts."""
        storage = MemoryStorage(prompt_sets=lambda: repository)
        out, err = io.StringIO(), io.StringIO()
        with (
            patch.object(analyze_cli, "neo4j_storage", lambda args, **_: storage),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            code = analyze_cli.main([command, "--file", str(self.file), *args])
        return code, out.getvalue(), err.getvalue()


class OutputStreamsTest(PromptsCliFixture):
    """A stream without an encoding to set, such as a StringIO, is left as it is; the other one
    is still set to UTF-8."""

    def export(self, out, err) -> int:
        storage = MemoryStorage(prompt_sets=lambda: database(*HISTORY))
        with (
            patch.object(analyze_cli, "neo4j_storage", lambda args, **_: storage),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            return analyze_cli.main(["prompts-export", "--file", str(self.file)])

    def test_only_the_error_stream_is_replaced(self):
        out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")

        code = self.export(out, io.StringIO())

        self.assertEqual((code, out.encoding), (0, "utf-8"))

    def test_only_the_output_stream_is_replaced(self):
        err = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")

        code = self.export(io.StringIO(), err)

        self.assertEqual((code, err.encoding), (0, "utf-8"))


class ExportThenImportTest(PromptsCliFixture):
    def test_an_empty_database_gets_the_same_versions(self):
        exported, _, _ = self.run_cli("prompts-export", database(*HISTORY))
        empty = database()

        imported, _, _ = self.run_cli("prompts-import", empty)

        self.assertEqual((exported, imported), (0, 0))
        self.assertEqual(empty.all_versions(), HISTORY)

    def test_two_exports_without_a_change_are_identical(self):
        repository = database(*HISTORY)
        self.run_cli("prompts-export", repository)
        first = self.file.read_bytes()

        code, _, _ = self.run_cli("prompts-export", repository)

        self.assertEqual((code, self.file.read_bytes()), (0, first))


class ExportTest(PromptsCliFixture):
    def write_file(self, *versions: PromptSetVersion) -> bytes:
        self.file.write_bytes(write_history_zip(versions))
        return self.file.read_bytes()

    def test_an_empty_history_is_refused(self):
        code, _, err = self.run_cli("prompts-export", database())

        self.assertEqual(code, 1)
        self.assertIn("no Prompt Set Versions", err)
        self.assertFalse(self.file.exists())

    def test_an_empty_history_is_refused_even_with_force(self):
        before = self.write_file(*HISTORY)

        code, _, err = self.run_cli("prompts-export", database(), "--force")

        self.assertEqual(code, 1)
        self.assertIn("no Prompt Set Versions", err)
        self.assertEqual(self.file.read_bytes(), before)

    def test_a_refused_export_does_not_seed_an_empty_database(self):
        mine = version(STABILITY, 2, yaml_text("stability", "Unlike the seed."))
        self.write_file(mine)
        fresh = InMemoryPromptSetRepository(seed_zip=SEED_ZIP)

        code, _, err = self.run_cli("prompts-export", fresh)

        self.assertEqual(code, 1)
        self.assertIn("import the file first", err)
        code, _, _ = self.run_cli("prompts-import", fresh)
        self.assertEqual(code, 0)
        self.assertEqual(fresh.get(STABILITY, 2), mine)

    def test_a_file_with_versions_the_database_lacks_is_kept_and_they_are_named(self):
        before = self.write_file(*HISTORY, version(STABILITY, 4))

        code, _, err = self.run_cli("prompts-export", database(*HISTORY[1:]))

        self.assertEqual(code, 1)
        self.assertIn("overpotential: version 1 is not in the database", err)
        self.assertIn("stability: version 4 is not in the database", err)
        self.assertNotIn("stability: version 2 ", err)
        self.assertIn("prompts-import", err)
        self.assertIn("--force", err)
        self.assertEqual(self.file.read_bytes(), before)

    def test_a_file_with_a_different_text_is_kept_and_the_version_is_named(self):
        mine = version(STABILITY, 3, yaml_text("stability", "Mine."))
        before = self.write_file(*HISTORY[:2], mine)

        code, _, err = self.run_cli("prompts-export", database(*HISTORY))

        self.assertEqual(code, 1)
        self.assertIn("stability: version 3 ", err)
        self.assertIn("different text", err)
        self.assertNotIn("stability: version 2 ", err)
        self.assertNotIn("prompts-import", err)  # it would be refused too
        self.assertEqual(self.file.read_bytes(), before)

    def test_force_replaces_a_file_with_other_versions(self):
        self.write_file(*HISTORY, version(STABILITY, 4))

        code, _, _ = self.run_cli("prompts-export", database(*HISTORY), "--force")

        self.assertEqual(code, 0)
        self.assertEqual(read_history_zip(self.file.read_bytes()), HISTORY)

    def test_a_file_that_is_no_valid_history_zip_is_replaced_only_with_force(self):
        old_zip = io.BytesIO()
        with zipfile.ZipFile(old_zip, "w") as archive:
            archive.writestr("stability.yaml", yaml_text())
        targets = {
            "not a zip": b"my notes",
            "an old zip of the latest Prompt Sets": old_zip.getvalue(),
            "over 20 MiB": bytes(20 * 1024 * 1024 + 1),
        }
        reasons = ["not a zip", "old zip", "over 20 MiB"]
        for (name, content), reason in zip(targets.items(), reasons, strict=True):
            with self.subTest(name):
                self.file.write_bytes(content)

                code, _, err = self.run_cli("prompts-export", database(*HISTORY))

                self.assertEqual(code, 1)
                self.assertIn("not a valid History Zip", err)
                self.assertIn(reason, err)
                self.assertEqual(err.count("not a valid History Zip"), 1)
                self.assertIn("--force", err)
                self.assertNotIn("prompts-import", err)
                self.assertEqual(self.file.read_bytes(), content)

                code, _, _ = self.run_cli("prompts-export", database(*HISTORY), "--force")
                self.assertEqual(code, 0)
                self.assertEqual(read_history_zip(self.file.read_bytes()), HISTORY)

    def test_a_failed_write_leaves_the_file_as_it_was(self):
        before = self.write_file(*HISTORY[:2])

        with patch("os.replace", side_effect=PermissionError("the file is in use")):
            code, _, err = self.run_cli("prompts-export", database(*HISTORY))

        self.assertEqual(code, 1)
        self.assertIn("the file is in use", err)
        self.assertEqual(self.file.read_bytes(), before)
        self.assertEqual(list(self.file.parent.iterdir()), [self.file])

    def test_a_path_from_the_home_folder(self):
        home = str(self.file.parent)

        with patch.dict(os.environ, {"HOME": home, "USERPROFILE": home}):
            code, _, _ = self.run_cli(
                "prompts-export", database(*HISTORY), "--file", "~/history.zip"
            )

        self.assertEqual(code, 0)
        self.assertEqual(read_history_zip(Path(home, "history.zip").read_bytes()), HISTORY)

    def test_a_file_name_may_start_with_a_tilde(self):
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.file.parent)

        _, _, err = self.run_cli("prompts-import", database(), "--file", "~backup.zip")

        self.assertIn("there is no file ~backup.zip", err)

    def test_a_missing_folder_is_created(self):
        self.file = self.file.parent / "backups" / "history.zip"

        code, _, _ = self.run_cli("prompts-export", database(*HISTORY))

        self.assertEqual(code, 0)
        self.assertEqual(read_history_zip(self.file.read_bytes()), HISTORY)

    def test_it_prints_the_versions_of_every_property(self):
        code, out, _ = self.run_cli("prompts-export", database(*HISTORY))

        self.assertEqual(code, 0)
        self.assertIn("overpotential: v1\n", out)
        self.assertIn("stability: v2 to v3\n", out)
        self.assertIn("activation_energy: no versions\n", out)
        self.assertIn(str(self.file), out)


class ImportTest(PromptsCliFixture):
    def test_it_prints_what_it_did_per_property(self):
        self.file.write_bytes(write_history_zip([*HISTORY, version(STABILITY, 4)]))

        code, out, _ = self.run_cli("prompts-import", database(HISTORY[1]))

        self.assertEqual(code, 0)
        self.assertIn("overpotential: added v1, skipped 0, latest v1\n", out)
        self.assertIn("stability: added v3, v4, skipped 1, latest v4\n", out)
        self.assertNotIn("activation_energy", out)

    def test_a_second_import_adds_nothing_and_says_so(self):
        self.file.write_bytes(write_history_zip(HISTORY[1:]))

        code, out, _ = self.run_cli("prompts-import", database(*HISTORY))

        self.assertEqual(code, 0)
        self.assertIn("stability: added nothing, skipped 2, latest v3\n", out)

    def test_a_refused_import_lists_every_conflict(self):
        self.file.write_bytes(write_history_zip([*HISTORY, version(OVERPOTENTIAL, 2)]))
        stored = [
            version(OVERPOTENTIAL, 1, yaml_text("overpotential", "A.")),
            version(STABILITY, 2, yaml_text("stability", "B.")),
            version(STABILITY, 3, yaml_text("stability", "C.")),
        ]
        repository = database(*stored)

        code, _, err = self.run_cli("prompts-import", repository)

        self.assertEqual(code, 1)
        for name in ("overpotential: version 1 ", "stability: version 2 ", "stability: version 3 "):
            self.assertIn(f"\n  {name}", err)
        self.assertEqual(repository.all_versions(), stored)

    def test_an_invalid_zip_is_refused_with_every_problem(self):
        self.file.write_bytes(write_history_zip(HISTORY))
        with zipfile.ZipFile(self.file, "a") as archive:
            archive.writestr("a.txt", "x")
            archive.writestr("b.txt", "x")
        repository = database()

        code, _, err = self.run_cli("prompts-import", repository)

        self.assertEqual(code, 2)
        self.assertIn("\n  a.txt: ", err)
        self.assertIn("\n  b.txt: ", err)
        self.assertEqual(repository.all_versions(), [])

    def test_a_file_that_is_no_zip_or_too_large_is_named_and_refused(self):
        for content, reason in ((b"", "not a zip"), (bytes(20 * 1024 * 1024 + 1), "over 20 MiB")):
            with self.subTest(reason):
                self.file.write_bytes(content)

                code, _, err = self.run_cli("prompts-import", database())

                self.assertEqual(code, 2)
                self.assertIn(f"Nothing was imported, {self.file} is not a valid", err)
                self.assertIn(reason, err)

    def test_a_missing_file_is_named(self):
        code, _, err = self.run_cli("prompts-import", database())

        self.assertEqual(code, 2)
        self.assertIn(f"there is no file {self.file}", err)


class OnlyNeo4jIsNeededTest(unittest.TestCase):
    COMMANDS = ("prompts-export", "prompts-import")

    def setUp(self):
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder)
        self.file = folder / "history.zip"
        self.file.write_bytes(write_history_zip(HISTORY))

    def run_cli(self, *args: str) -> tuple[int, str]:
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            code = analyze_cli.main([*args, "--file", str(self.file)])
        return code, err.getvalue()

    def test_the_file_is_the_shipped_zip_unless_given(self):
        for command in self.COMMANDS:
            args = analyze_cli.build_parser().parse_args([command])
            self.assertEqual(args.file, SEED_ZIP)

    def test_the_repository_is_closed_also_after_an_error(self):
        for command in self.COMMANDS:
            for repository in (database(*HISTORY), database(version(STABILITY, 9))):
                close = Mock()
                storage = MemoryStorage(prompt_sets=lambda repository=repository: repository)
                with (
                    self.subTest(command),
                    patch.object(analyze_cli, "neo4j_storage", lambda args, **_: storage),
                    patch.object(repository, "close", close, create=True),
                ):
                    self.run_cli(command)
                    close.assert_called_once_with()

    def test_neither_a_workspace_nor_tracing_is_set_up(self):
        storage = MemoryStorage(prompt_sets=lambda: database(*HISTORY))
        for command in self.COMMANDS:
            with (
                self.subTest(command),
                patch.object(analyze_cli, "neo4j_storage", lambda args, **_: storage),
                patch.object(analyze_cli, "workspace_from_args", side_effect=AssertionError),
                patch("infra.tracing.start_tracing", side_effect=AssertionError),
            ):
                self.assertEqual(self.run_cli(command), (0, ""))

    def test_neo4j_out_of_reach_is_an_error_message(self):
        for command in self.COMMANDS:
            with self.subTest(command), patch.dict(os.environ, {"NEO4J_PASS": "x"}):
                code, err = self.run_cli(command, "--neo4j-uri", "bolt://127.0.0.1:1")
                self.assertEqual(code, 1)
                self.assertIn("Neo4j cannot be reached", err)

    def test_a_missing_neo4j_password_is_named(self):
        for command in self.COMMANDS:
            with (
                self.subTest(command),
                patch.dict(os.environ, {"NEO4J_PASS": ""}),  # .env does not replace it
            ):
                code, err = self.run_cli(command, "--neo4j-uri", "bolt://127.0.0.1:1")
                self.assertEqual((code, err), (2, "Missing Neo4j password\n"))


@unittest.skipUnless(NEO4J_TEST_URI, "NEO4J_TEST_URI is not set")
class PromptsCliOnNeo4jTest(unittest.TestCase):
    """The commands as they are run, against the throwaway database (it is wiped)."""

    def setUp(self):
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder)
        self.file = folder / "history.zip"
        self.wipe()
        self.addCleanup(self.wipe)

    def wipe(self) -> None:
        with (
            contextlib.closing(self.connection().create_driver()) as driver,
            driver.session() as session,
        ):
            session.run("MATCH (n) DETACH DELETE n").consume()
        reset_seeded()

    def connection(self) -> Neo4jConnection:
        return Neo4jConnection(
            uri=present(NEO4J_TEST_URI),
            user=os.getenv("NEO4J_TEST_USER", "neo4j"),
            password=present(os.getenv("NEO4J_TEST_PASS")),
        )

    def stored(self) -> list[PromptSetVersion]:
        with contextlib.closing(
            Neo4jPromptSetRepository(self.connection(), seed_zip=None)
        ) as repository:
            return repository.all_versions()

    def run_cli(self, *args: str) -> int:
        credentials = {
            "NEO4J_USER": os.getenv("NEO4J_TEST_USER", "neo4j"),
            "NEO4J_PASS": os.getenv("NEO4J_TEST_PASS", ""),
        }
        with (
            patch.dict(os.environ, credentials),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            return analyze_cli.main(
                [*args, "--file", str(self.file), "--neo4j-uri", present(NEO4J_TEST_URI)]
            )

    def test_an_export_seeds_an_empty_database_first(self):
        self.assertEqual(self.run_cli("prompts-export"), 0)

        exported = read_history_zip(self.file.read_bytes())
        self.assertEqual([found.property for found in exported], list(Property))
        self.assertEqual(exported, self.stored())

    def test_a_stored_text_that_is_no_longer_valid_is_named(self):
        self.file.write_bytes(write_history_zip(HISTORY))
        self.run_cli("prompts-import")
        with (
            contextlib.closing(self.connection().create_driver()) as driver,
            driver.session() as session,
        ):
            session.run(
                "MATCH (v:PromptSetVersion {property: 'stability', number: 3}) "
                "SET v.text = 'property: stability'"
            ).consume()
        err = io.StringIO()

        with contextlib.redirect_stderr(err):
            code = self.run_cli("prompts-export")

        self.assertEqual(code, 1)
        self.assertIn("stability version 3: ", err.getvalue())

    def test_an_import_into_an_empty_database_adds_only_what_the_zip_holds(self):
        self.file.write_bytes(write_history_zip(HISTORY))

        self.assertEqual(self.run_cli("prompts-import"), 0)

        self.assertEqual(self.stored(), HISTORY)


if __name__ == "__main__":
    unittest.main()
