"""`ground-truth-import`, and that every other command reads the Ground Truth from Neo4j."""

import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ground_truth import MAX_UPLOAD_BYTES, Neo4jGroundTruthStore, read_ground_truth_file
from infra.errors import NotConfigured, ServiceUnavailable, Unavailable
from infra.neo4j import Neo4jConnection, reset_applied
from workspace import MemoryStorage

import analyze_cli
from tests.fakes import ClosingGroundTruth, FakeModels, cli_workspace
from tests.test_analysis_run_service import A as WITH_VALUE
from tests.test_analysis_run_service import B as OTHER
from tests.test_analysis_run_service import RunFixture
from tests.test_retrieval import FakeEmbedder
from tests.typed import present

NEO4J_TEST_URI = os.getenv("NEO4J_TEST_URI")

A, B, C = "10.1000/a", "10.1000/b", "10.1000/c"
HEADER = "doi,material,Overpotential (mV)\n"


class GroundTruthCliFixture(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder)
        self.truth = ClosingGroundTruth()

    def write(self, rows: str, name: str = "truth.csv") -> Path:
        path = self.folder / name
        path.write_text(HEADER + rows, encoding="utf-8")
        return path

    def run_import(self, file, *args: str) -> tuple[int, str, str]:
        """The exit code, stdout and stderr of an import into self.truth."""
        out, err = io.StringIO(), io.StringIO()
        storage = MemoryStorage(ground_truth=lambda: self.truth)
        with (
            patch.object(analyze_cli, "neo4j_storage", lambda args, **_: storage),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            code = analyze_cli.main(["ground-truth-import", "--file", str(file), *args])
        return code, out.getvalue(), err.getvalue()

    def stored(self) -> dict[str, list[str | None]]:
        """The materials stored per Document."""
        return {
            stored.doi: [row.material for row in stored.ground_truth.materials]
            for stored in self.truth.read_all()
        }


class ImportTest(GroundTruthCliFixture):
    def test_new_documents_are_added_and_the_second_time_skipped(self):
        file = self.write(f"{A},Pt,270\n,Ni,300\n{B},Fe,1\n")

        code, out, err = self.run_import(file)

        self.assertEqual((code, err), (0, ""))
        self.assertIn("2 Documents added, 0 skipped, 0 replaced", out)
        self.assertEqual(self.stored(), {A: ["Pt", "Ni"], B: ["Fe"]})
        self.assertEqual({s.source_file for s in self.truth.read_all()}, {"truth.csv"})

        code, out, err = self.run_import(file)

        self.assertEqual((code, err), (0, ""))
        self.assertIn("0 Documents added, 2 skipped, 0 replaced", out)

    def test_a_conflict_keeps_the_stored_values_and_names_their_file_and_date(self):
        self.truth = ClosingGroundTruth(now=lambda: "2026-12-01T08:00:00+00:00")
        self.run_import(self.write(f"{A},Pt,270\n{B},Fe,1\n", "first.csv"))

        file = self.write(f"{A},Pt,999\n{B},Fe,1\n{C},Co,2\n", "second.csv")
        code, out, err = self.run_import(file)

        self.assertEqual(code, 1)
        self.assertIn("1 Document added, 1 skipped, 0 replaced", out)
        [conflict] = [line for line in err.splitlines() if line.startswith("  ")]
        for part in (A, "first.csv", "2026-12-01T08:00:00"):
            self.assertIn(part, conflict)
        self.assertIn("--replace", err)
        [kept, *_] = self.truth.read_all()
        self.assertEqual(kept.source_file, "first.csv")
        self.assertEqual(list(self.stored()), [A, B, C])

    def test_replace_overwrites_a_conflicting_document(self):
        self.run_import(self.write(f"{A},Pt,270\n{B},Fe,1\n", "first.csv"))

        file = self.write(f"{A},Ni,999\n", "second.csv")
        code, out, err = self.run_import(file, "--replace")

        self.assertEqual((code, err), (0, ""))
        self.assertIn("0 Documents added, 0 skipped, 1 replaced", out)
        self.assertEqual(self.stored(), {A: ["Ni"], B: ["Fe"]})

    def test_what_the_import_left_out_is_named(self):
        code, _, err = self.run_import(self.write(f",X,1\n,Y,1\n{A},Pt,~270\n"))

        self.assertEqual(code, 0)
        self.assertIn("Rows above the first DOI were left out: 2, 3", err)
        self.assertIn("1 cell is not a number", err)

        _, _, err = self.run_import(self.write(f"{A},Pt,~270\n,Ni,high\n"), "--replace")

        self.assertIn("2 cells are not numbers", err)
        self.assertNotIn("left out", err)

    def test_a_file_that_cannot_be_read_changes_nothing(self):
        (self.folder / "broken.xlsx").write_bytes(b"not a workbook")
        (self.folder / "large.csv").write_bytes(bytes(MAX_UPLOAD_BYTES + 1))
        for name, reason in (
            ("broken.xlsx", "broken.xlsx: not an .xlsx workbook"),
            ("large.csv", "large.csv: larger than 10 MB"),
            ("missing.csv", f"there is no file {self.folder / 'missing.csv'}"),
            (".", self.folder.name),  # a folder
        ):
            with self.subTest(name):
                code, out, err = self.run_import(self.folder / name)

                self.assertEqual((code, out), (2, ""))
                self.assertTrue(err.startswith("Nothing was imported: "), err)
                self.assertIn(reason, err)
        self.assertEqual(self.stored(), {})

    def test_a_file_without_documents_is_refused(self):
        for name, rows in (("header.csv", ""), ("no_doi.csv", ",Pt,270\n,Ni,300\n")):
            with self.subTest(name):
                code, out, err = self.run_import(self.write(rows, name))

                self.assertEqual((code, out), (2, ""))
                self.assertIn(f"Nothing was imported: {name} holds no Documents", err)


class OnlyNeo4jIsNeededTest(GroundTruthCliFixture):
    def run_cli(self, *args: str) -> tuple[int, str]:
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            code = analyze_cli.main([*args])
        return code, err.getvalue()

    def test_the_store_is_closed_also_after_an_error(self):
        for name, code in (("truth.csv", 0), ("missing.csv", 2)):
            with self.subTest(name):
                self.write(f"{A},Pt,270\n")
                self.truth = ClosingGroundTruth()
                self.assertEqual(self.run_import(self.folder / name)[0], code)
                self.assertEqual(self.truth.closed, 1)

    def test_neo4j_out_of_reach_is_an_error_message(self):
        file = self.write(f"{A},Pt,270\n")
        for password, code, message in (
            ("x", 1, "Neo4j cannot be reached"),
            ("", 2, "Missing Neo4j password"),  # .env does not replace it
        ):
            with self.subTest(message), patch.dict(os.environ, {"NEO4J_PASS": password}):
                arguments = ("--file", str(file), "--neo4j-uri", "bolt://127.0.0.1:1")
                found, err = self.run_cli("ground-truth-import", *arguments)
                self.assertEqual(found, code)
                self.assertIn(message, err)


class StoredGroundTruthTest(RunFixture):
    """The commands on the Ground Truth in Neo4j, for which an in-memory store stands in."""

    def setUp(self):
        super().setUp()
        self.truth = ClosingGroundTruth()

    def import_rows(self, *rows: str) -> None:
        data = "\n".join(["doi,material,Overpotential (mV)", *rows]).encode()
        self.truth.import_file(read_ground_truth_file("a.csv", data))

    def run_cli(self, command: str, *args: str, embedder=None) -> tuple[int, str, str]:
        neo4j = MemoryStorage(
            self.store, prompt_sets=lambda: self.prompt_sets, ground_truth=self.open_truth
        )
        out, err = io.StringIO(), io.StringIO()
        with (
            patch.object(analyze_cli, "neo4j_storage", lambda args, **_: neo4j),
            cli_workspace(models=FakeModels(self.client, embedder=embedder)),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            folder = ["--extracted-root", str(self.root / "extracted")]
            if command not in ("documents", "trial", "index"):
                folder += ["--out", str(self.root / "out")]
            code = analyze_cli.main([command, *folder, *args])
        return code, out.getvalue(), err.getvalue()

    def open_truth(self):
        return self.truth

    def no_password(self):
        raise NotConfigured("Missing Neo4j password")

    def report(self) -> dict:
        [path] = (self.root / "out").glob("*[0-9a-zA-Z].json")
        return json.loads(path.read_text(encoding="utf-8"))

    def test_documents_lists_the_ground_truth_documents_with_their_materials(self):
        self.import_rows(f"{WITH_VALUE},Pt,310", ",Ni,320", "10.1000/no-rendition,Fe,1")

        code, out, _ = self.run_cli("documents")

        self.assertEqual(code, 0)
        rows = {line.split()[0]: line.split()[-1] for line in out.splitlines()[1:]}
        self.assertEqual(rows, {WITH_VALUE: "2", "10.1000/no-rendition": "1"})

    def test_documents_without_neo4j_lists_the_renditions_and_says_why(self):
        self.truth.error = ServiceUnavailable("Neo4j cannot be reached")
        for reason in ("Neo4j cannot be reached", "Missing Neo4j password"):
            with self.subTest(reason):
                code, out, err = self.run_cli("documents")

                self.assertEqual(code, 0)
                self.assertEqual(
                    {line.split()[0] for line in out.splitlines()[1:]}, {WITH_VALUE, OTHER}
                )
                self.assertNotIn("materials", out)
                self.assertIn(reason, err)
            self.open_truth = self.no_password

    def test_documents_lists_the_renditions_also_with_a_malformed_address_or_a_damaged_node(self):
        for error in (ValueError("Port must be an integer"), Unavailable("It is damaged")):
            with self.subTest(error):
                self.truth.error = error

                code, out, err = self.run_cli("documents")

                self.assertEqual(code, 0)
                self.assertEqual(len(out.splitlines()), 3)
                self.assertIn(f"the Ground Truth could not be read: {error}", err)

    def test_a_trial_compares_with_it_also_with_no_store(self):
        self.import_rows(f"{WITH_VALUE},Pt,313")
        for store in ((), ("--no-store",)):
            with self.subTest(store):
                code, out, _ = self.run_cli(
                    "trial", "--doi", WITH_VALUE, "--property", "overpotential", *store
                )
                self.assertEqual(code, 0)
                self.assertRegex(out, "overpotential_mV: 313")

    def test_a_run_without_a_scope_covers_its_documents_also_with_no_store(self):
        self.import_rows(f"{WITH_VALUE},Pt,310")
        for store in ((), ("--no-store",)):
            with self.subTest(store):
                code, out, err = self.run_cli("run", "--properties", "overpotential", *store)
                self.assertEqual((code, err), (0, ""))
                self.assertIn(": 1 Documents x 1 Properties", out)

    def test_a_run_with_nothing_stored_covers_the_whole_corpus_and_says_so(self):
        code, out, err = self.run_cli("run", "--properties", "overpotential", "--no-store")

        self.assertEqual(code, 0)
        self.assertIn(": 2 Documents x 1 Properties", out)
        self.assertIn("no Ground Truth", err)
        self.assertIn("ground-truth-import", err)

    def test_the_other_commands_say_so_too(self):
        (self.root / "data").mkdir()
        for command, *args in (
            ("documents",),
            ("trial", "--doi", WITH_VALUE, "--property", "overpotential"),
            ("pipeline", "--methods", "prompted", "--source", str(self.root / "data")),
            ("retrieval-check",),
        ):
            with self.subTest(command):
                _, _, err = self.run_cli(command, *args, embedder=FakeEmbedder())
                self.assertIn("ground-truth-import", err)

    def test_an_unreadable_ground_truth_starts_nothing(self):
        self.truth.error = ServiceUnavailable("Neo4j cannot be reached")
        for command in ("run", "pipeline", "benchmark"):
            with self.subTest(command):
                code, out, err = self.run_cli(command)
                self.assertEqual((code, out), (1, ""))
                self.assertEqual(err, "Neo4j cannot be reached\n")
        self.assertEqual((self.client.calls, self.store.list_runs()), ([], []))

    def test_a_missing_password_is_an_error_message(self):
        self.open_truth = self.no_password
        for command in ("run", "pipeline", "benchmark"):
            with self.subTest(command):
                code, out, err = self.run_cli(command)
                self.assertEqual((code, out, err), (2, "", "Missing Neo4j password\n"))

    def test_a_benchmark_scores_against_it(self):
        self.import_rows(f"{WITH_VALUE},Pt,310", ",Ni,400")
        self.run_cli("run", "--properties", "overpotential")
        shutil.rmtree(self.root / "out")

        code, _, err = self.run_cli("benchmark", "--latest")

        self.assertEqual((code, err), (0, ""))
        report = self.report()
        self.assertEqual(report["ground_truth"], "Neo4j")
        [row] = report["rows"]
        self.assertEqual((row["value_precision"], row["value_recall"]), (1.0, 0.5))

    def test_a_benchmark_with_nothing_stored_says_why(self):
        code, _, err = self.run_cli("benchmark")

        self.assertEqual(code, 2)
        self.assertIn("There is no Ground Truth", err)

    def test_indexing_does_not_need_it(self):
        self.truth.error = ServiceUnavailable("Neo4j cannot be reached")

        code, _, err = self.run_cli("index", "--no-store", embedder=FakeEmbedder())

        self.assertEqual((code, err), (0, ""))


@unittest.skipUnless(NEO4J_TEST_URI, "NEO4J_TEST_URI is not set")
class ImportOnNeo4jTest(GroundTruthCliFixture):
    """The command as it is run, against the throwaway database (it is wiped)."""

    def setUp(self):
        super().setUp()
        self.wipe()
        self.addCleanup(self.wipe)

    def connection(self) -> Neo4jConnection:
        return Neo4jConnection(
            uri=present(NEO4J_TEST_URI),
            user=os.getenv("NEO4J_TEST_USER", "neo4j"),
            password=present(os.getenv("NEO4J_TEST_PASS")),
        )

    def cypher(self, query: str) -> list[dict]:
        with (
            contextlib.closing(self.connection().create_driver()) as driver,
            driver.session() as session,
        ):
            return session.run(query).data()

    def wipe(self) -> None:
        self.cypher("MATCH (n) DETACH DELETE n")

    def run_import(self, file, *args: str) -> tuple[int, str, str]:
        return self.run_cli("ground-truth-import", "--file", str(file), *args)

    def run_cli(self, *args: str) -> tuple[int, str, str]:
        credentials = {
            "NEO4J_USER": os.getenv("NEO4J_TEST_USER", "neo4j"),
            "NEO4J_PASS": os.getenv("NEO4J_TEST_PASS", ""),
        }
        out, err = io.StringIO(), io.StringIO()
        with (
            patch.dict(os.environ, credentials),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            code = analyze_cli.main([*args, "--neo4j-uri", present(NEO4J_TEST_URI)])
        return code, out.getvalue(), err.getvalue()

    def test_reading_leaves_a_database_without_the_constraints_as_it_is(self):
        self.run_import(self.write(f"{A},Pt,270\n"))
        self.cypher("DROP CONSTRAINT ground_truth_doi IF EXISTS")
        reset_applied()
        self.addCleanup(reset_applied)

        code, out, _ = self.run_cli("documents", "--extracted-root", str(self.folder))

        self.assertEqual(code, 0)
        self.assertEqual([line.split()[0] for line in out.splitlines()[1:]], [A])
        names = self.cypher("SHOW CONSTRAINTS YIELD name RETURN collect(name) AS names")
        self.assertNotIn("ground_truth_doi", names[0]["names"])

    def test_import_import_again_and_conflict(self):
        file = self.write(f"{A},Pt,270\n{B},Fe,1\n")
        self.assertIn("2 Documents added, 0 skipped", self.run_import(file)[1])
        self.assertIn("0 Documents added, 2 skipped", self.run_import(file)[1])

        code, _, err = self.run_import(self.write(f"{A},Pt,999\n", "other.csv"))

        self.assertEqual(code, 1)
        self.assertIn(f"{A}: from truth.csv", err)
        with contextlib.closing(Neo4jGroundTruthStore(self.connection())) as store:
            self.assertEqual([stored.doi for stored in store.read_all()], [A, B])
            self.assertEqual({stored.source_file for stored in store.read_all()}, {"truth.csv"})


if __name__ == "__main__":
    unittest.main()
