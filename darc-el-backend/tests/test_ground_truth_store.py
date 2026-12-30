"""The GroundTruthStore contract, run against the in-memory store and, when NEO4J_TEST_URI names
a throwaway database (it is wiped), against Neo4j."""

import os
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from analysis import Neo4jAnalysisStore, StoredFinding
from corpus import SourceText
from ground_truth import (
    GroundTruthFileContent,
    GroundTruthStore,
    ImportConflict,
    ImportResult,
    InMemoryGroundTruthStore,
    Neo4jGroundTruthStore,
    read_ground_truth_file,
)
from indexing import Neo4jChunkStore, RenditionChunk
from infra.errors import NotFound, ServiceUnavailable, Unavailable
from infra.neo4j import Neo4jConnection
from neo4j.exceptions import ConstraintError
from vocabulary import AnalysisMethod, Property, Rendition

from tests.fakes import WINDOW_SET
from tests.typed import ContractCase, present

NEO4J_TEST_URI = os.getenv("NEO4J_TEST_URI")
A, B, C = "10.1000/a", "10.1000/b", "10.1000/c"
# When the first, the second, ... import of a test happens.
DAYS = [f"2026-01-0{day}T08:00:00+00:00" for day in range(1, 10)]
DAY_1, DAY_2 = DAYS[:2]
HEADER = "doi,material,overpotential (mV),stability test (h),economic viability"


def file(*rows: str, name: str = "first.csv", header: str = HEADER) -> GroundTruthFileContent:
    """What the reader gives for a CSV file of these rows."""
    return read_ground_truth_file(name, "\n".join([header, *rows]).encode())


class StoreContract(ContractCase):
    store: GroundTruthStore

    def fresh_store(self) -> None:
        """Make self.store an empty store."""
        raise NotImplementedError

    def documents(self) -> dict:
        """What is stored, by DOI."""
        return {stored.doi: stored for stored in self.store.read_all()}

    def origins(self) -> dict:
        """The file and the date each Document was imported from."""
        return {doi: (s.source_file, s.imported_at) for doi, s in self.documents().items()}

    def contents(self) -> dict:
        return {doi: stored.ground_truth for doi, stored in self.documents().items()}

    def test_a_new_document_is_added_and_read_back(self):
        content = file(f"{A},Pt,270,12,cheap")

        result = self.store.import_file(content)

        self.assertEqual(result.added, [A])
        self.assertEqual(self.contents(), content.ground_truth.documents)

    def test_each_document_records_its_import_file_and_date(self):
        self.store.import_file(file(f"{A},Pt,270", name="first.csv"))
        self.store.import_file(file(f"{B},Ru,300", name="second.csv"))

        self.assertEqual(self.origins(), {A: ("first.csv", DAY_1), B: ("second.csv", DAY_2)})

    def test_a_document_stored_with_the_same_content_is_skipped(self):
        for replace in (False, True):
            with self.subTest(replace=replace):
                self.fresh_store()
                self.store.import_file(file(f"{A},Pt,270", name="first.csv"))

                result = self.store.import_file(
                    file(f"{A},Pt,270", name="second.csv"), replace=replace
                )

                self.assertEqual((result.added, result.skipped), ([], [A]))
                self.assertEqual((result.replaced, result.conflicts), ([], []))
                self.assertEqual(self.origins(), {A: ("first.csv", DAY_1)})

    def test_a_document_stored_with_other_content_is_a_conflict_and_keeps_its_rows(self):
        self.store.import_file(file(f"{A},Pt,270", name="first.csv"))
        before = self.documents()

        result = self.store.import_file(file(f"{A},Pt,280", f"{B},Ru,300", name="second.csv"))

        conflict = ImportConflict(doi=A, source_file="first.csv", imported_at=DAY_1)
        self.assertEqual(result, ImportResult(added=[B], conflicts=[conflict]))
        self.assertEqual(self.documents()[A], before[A])
        self.assertEqual(self.origins()[B], ("second.csv", DAY_2))

    def test_a_conflicting_document_is_replaced_when_told_to(self):
        self.store.import_file(file(f"{A},Pt,270", name="first.csv"))
        newer = file(f"{A},Pt,280", name="second.csv")

        result = self.store.import_file(newer, replace=True)

        self.assertEqual(result, ImportResult(replaced=[A]))
        self.assertEqual(self.contents(), newer.ground_truth.documents)
        self.assertEqual(self.origins(), {A: ("second.csv", DAY_2)})

    def test_documents_that_differ_only_in_row_order_are_the_same(self):
        self.store.import_file(file(f"{A},Pt,270", ",Ru,300", ",Pt,n.a."))

        result = self.store.import_file(file(f"{A},Pt,n.a.", ",Pt,270", ",Ru,300"))

        self.assertEqual(result, ImportResult(skipped=[A], unparsed_cell_count=1))

    def test_documents_that_differ_in_how_often_a_row_occurs_are_not_the_same(self):
        self.store.import_file(file(f"{A},Pt,270", ",Pt,270", ",Ru,300"))

        for rows in ([f"{A},Pt,270", ",Ru,300"], [f"{A},Pt,270", ",Ru,300", ",Ru,300"]):
            with self.subTest(rows=rows):
                result = self.store.import_file(file(*rows))
                self.assertEqual([conflict.doi for conflict in result.conflicts], [A])

    def test_documents_that_differ_in_covered_properties_are_not_the_same(self):
        self.store.import_file(file(f"{A},Pt,270,"))

        result = self.store.import_file(file(f"{A},Pt,270,not assessed"))

        self.assertEqual([conflict.doi for conflict in result.conflicts], [A])

    def test_the_result_names_the_rows_left_out_and_counts_cells_that_are_no_numbers(self):
        content = file(",Orphan,n.a.", f"{A},Pt,n.a.,long", ",Ru,300,inf")

        result = self.store.import_file(content)

        self.assertEqual(result, ImportResult(added=[A], orphan_rows=[2], unparsed_cell_count=3))

    def test_deleting_a_document_leaves_the_others(self):
        self.store.import_file(file(f"{A},Pt,270", f"{B},Ru,300"))

        self.store.delete(f"https://doi.org/{A.upper()}")

        self.assertEqual(list(self.documents()), [B])

    def test_deleting_what_is_not_there_is_not_found(self):
        with self.assertRaisesRegex(NotFound, A):
            self.store.delete(A)
        self.store.import_file(file(f"{A},Pt,270"))
        with self.assertRaisesRegex(NotFound, B):
            self.store.delete(B)
        with self.assertRaises(ValueError):
            self.store.delete("no doi")
        self.assertEqual(list(self.documents()), [A])

    def test_deleting_everything_gives_the_number_of_documents(self):
        self.store.import_file(file(f"{A},Pt,270", f"{B},Ru,300"))

        self.assertEqual(self.store.delete_all(), 2)
        self.assertEqual(self.store.read_all(), [])
        with self.assertRaises(NotFound):
            self.store.delete_all()

    def test_everything_the_file_says_is_read_back(self):
        content = file(
            f'{A},"Pt/C ""20 %"" \N{EN DASH} \N{GREEK SMALL LETTER BETA}",270.25,>100,not assessed',
            ",No values,,,not assessed",
            ",,1e-7,nan,not assessed",
            f"{B},Ru\N{SUBSCRIPT TWO},not assessed,not assessed,not assessed",
            f"{C},Zn,,,cheap; scalable",
        )

        self.store.import_file(content)

        self.assertEqual(self.contents(), content.ground_truth.documents)

    def test_documents_that_the_file_does_not_hold_are_left_alone(self):
        for replace in (False, True):
            with self.subTest(replace=replace):
                self.fresh_store()
                self.store.import_file(file(f"{A},Pt,270", name="first.csv"))

                result = self.store.import_file(
                    file(f"{B},Ru,300", name="second.csv"), replace=replace
                )

                self.assertEqual(result, ImportResult(added=[B]))
                self.assertEqual(
                    self.origins(), {A: ("first.csv", DAY_1), B: ("second.csv", DAY_2)}
                )

    def test_documents_are_reported_in_file_order_and_read_by_doi(self):
        result = self.store.import_file(file(f"{C},Pt,1", f"{A},Pt,2", f"{B},Pt,3"))

        self.assertEqual(result.added, [C, A, B])
        self.assertEqual([stored.doi for stored in self.store.read_all()], [A, B, C])

    def test_an_empty_store_reads_as_empty(self):
        self.assertEqual(self.store.read_all(), [])

    def test_a_row_with_another_material_or_entry_is_not_the_same(self):
        self.store.import_file(file(f"{A},Pt,270,long,cheap"))

        for row in ("Ru,270,long,cheap", "Pt,280,long,cheap", "Pt,270,short,cheap", "Pt,270,long,"):
            with self.subTest(row=row):
                result = self.store.import_file(file(f"{A},{row}"))
                self.assertEqual([conflict.doi for conflict in result.conflicts], [A])


class InMemoryStoreTest(StoreContract, unittest.TestCase):
    def setUp(self):
        self.fresh_store()

    def fresh_store(self):
        self.store = InMemoryGroundTruthStore(now=iter(DAYS).__next__)


class UnreachableNeo4jTest(unittest.TestCase):
    def test_every_call_raises_service_unavailable(self):
        connection = Neo4jConnection(uri="bolt://127.0.0.1:1", password="unused")
        store = Neo4jGroundTruthStore(connection)
        self.addCleanup(store.close)
        calls = {
            "read": store.read_all,
            "import": lambda: store.import_file(file(f"{A},Pt,270")),
            "delete": lambda: store.delete(A),
            "delete all": store.delete_all,
        }
        for name, call in calls.items():
            with self.subTest(name), self.assertRaises(ServiceUnavailable):
                call()

    def test_a_read_fails_at_once_also_when_the_schema_is_applied_already(self):
        # A server that lost Neo4j after its first use. The driver's managed transactions try
        # again for 30 s, longer than the UI waits for the Document list.
        connection = Neo4jConnection(
            uri="bolt://127.0.0.1:1", password="unused", apply_schema=False
        )
        store = Neo4jGroundTruthStore(connection)
        self.addCleanup(store.close)
        started = time.monotonic()
        with self.assertRaises(ServiceUnavailable):
            store.read_all()
        self.assertLess(time.monotonic() - started, 10)


@unittest.skipUnless(NEO4J_TEST_URI, "NEO4J_TEST_URI names no throwaway Neo4j")
class Neo4jStoreTest(StoreContract, unittest.TestCase):
    def setUp(self):
        self.connection = Neo4jConnection(
            uri=present(NEO4J_TEST_URI),
            user=os.getenv("NEO4J_TEST_USER", "neo4j"),
            password=os.getenv("NEO4J_TEST_PASS", ""),
        )
        self.driver = self.connection.create_driver()
        self.addCleanup(self.driver.close)
        self.fresh_store()

    def fresh_store(self):
        self.cypher("MATCH (n) DETACH DELETE n")
        self.store = self.new_store()

    def new_store(self):
        store = Neo4jGroundTruthStore(self.connection, now=iter(DAYS).__next__)
        self.addCleanup(store.close)
        return store

    def cypher(self, query, **params):
        with self.driver.session() as session:
            return session.run(query, **params).data()

    def test_deleting_keeps_only_documents_with_other_relationships(self):
        deletes = {
            "one by one": lambda: [self.store.delete(doi) for doi in (A, B)],
            "all": lambda: self.store.delete_all(),
        }
        for name, delete in deletes.items():
            with self.subTest(name):
                self.fresh_store()
                self.cypher("CREATE (:Document {doi: 'unrelated'})")
                self.store.import_file(file(f"{A},Pt,270", f"{B},Ru,300"))
                self.cypher(
                    "MATCH (d:Document {doi: $doi}) CREATE (d)-[:HAS_CHUNK]->(:DocumentChunk)",
                    doi=A,
                )

                delete()

                rows = self.cypher("MATCH (d:Document) RETURN d.doi AS doi ORDER BY doi")
                self.assertEqual([row["doi"] for row in rows], [A, "unrelated"])
                self.assertEqual(self.cypher("MATCH (g:GroundTruth) RETURN g"), [])

    def test_the_schema_refuses_a_second_ground_truth_for_a_document(self):
        self.store.import_file(file(f"{A},Pt,270"))

        with self.assertRaises(ConstraintError):
            self.cypher("CREATE (:GroundTruth {doi: $doi})", doi=A)

    def test_a_failure_during_an_import_leaves_the_store_as_it_was(self):
        self.store.import_file(file(f"{A},Pt,270"))
        before = self.documents()
        # Two Documents of one file break this, so the write fails after its first node.
        self.cypher(
            "CREATE CONSTRAINT one_document_per_file FOR (g:GroundTruth) "
            "REQUIRE g.source_file IS UNIQUE"
        )
        self.addCleanup(self.cypher, "DROP CONSTRAINT one_document_per_file")

        with self.assertRaises(Unavailable):
            self.store.import_file(
                file(f"{A},Pt,280", f"{B},Ru,300", name="second.csv"), replace=True
            )

        self.assertEqual(self.documents(), before)
        rows = self.cypher("MATCH (d:Document) RETURN d.doi AS doi")
        self.assertEqual(rows, [{"doi": A}])

    def test_a_damaged_node_is_unavailable_and_named(self):
        for damage in (
            "g.rows_json = null",
            "g.rows_json = 5",
            "g.rows_json = '[{'",
            "g.covered_properties = ['no such Property']",
            "g.source_file = null",
        ):
            with self.subTest(damage):
                self.store.import_file(file(f"{A},Pt,270"))
                self.cypher(f"MATCH (g:GroundTruth) SET {damage}")
                with self.assertRaises(Unavailable) as caught:
                    self.store.read_all()
                [message] = str(caught.exception).splitlines()
                self.assertIn(f"Ground Truth of {A} is damaged", message)
                self.assertIn(f"DELETE /ground-truth/{A}", message)
                self.store.delete(A)

    def test_imports_at_the_same_time_give_each_document_one_ground_truth(self):
        # Each file lists the Documents in another order and gives them other values.
        orders = [(A, B, C), (C, B, A), (B, C, A), (C, A, B), (A, C, B), (B, A, C)]
        stores = [self.new_store() for _ in orders]
        for store in stores:
            store.read_all()  # connected, so that they really start together

        def run(index):
            rows = [f"{doi},Pt,{index}" for doi in orders[index]]
            return stores[index].import_file(file(*rows, name=f"{index}.csv"))

        with ThreadPoolExecutor(len(stores)) as pool:
            results = list(pool.map(run, range(len(stores))))

        self.assertEqual(sorted(len(result.added) for result in results), [0, 0, 0, 0, 0, 3])
        self.assertEqual(sorted(len(result.conflicts) for result in results), [0, 3, 3, 3, 3, 3])
        rows = self.cypher(
            "MATCH (d:Document) OPTIONAL MATCH (d)-[:HAS_GROUND_TRUTH]->(g:GroundTruth) "
            "RETURN d.doi AS doi, count(g) AS found ORDER BY doi"
        )
        self.assertEqual(rows, [{"doi": doi, "found": 1} for doi in (A, B, C)])
        self.assertEqual(self.cypher("MATCH (g:GroundTruth) RETURN count(g) AS n"), [{"n": 3}])

    def test_an_import_compares_only_after_a_write_to_the_document_is_finished(self):
        self.store.import_file(file(f"{A},Pt,270"))
        importer = self.new_store()
        importer.read_all()  # connected, so that only the lock can hold it up
        with ThreadPoolExecutor(1) as pool, self.driver.session() as session:
            with session.begin_transaction() as tx:
                tx.run("MATCH (d:Document {doi: $doi}) SET d.held = true", doi=A).consume()
                pending = pool.submit(importer.import_file, file(f"{A},Pt,270"))
                with self.assertRaises(TimeoutError):
                    pending.result(timeout=1)
                tx.run("MATCH (g:GroundTruth) DETACH DELETE g").consume()
                tx.commit()
            self.assertEqual(pending.result(timeout=30).added, [A])

    def test_the_ground_truth_outlives_the_documents_chunks_and_runs(self):
        self.store.import_file(file(f"{A},Pt,270"))
        before = self.documents()
        chunks = Neo4jChunkStore(self.connection)
        self.addCleanup(chunks.close)
        analysis = Neo4jAnalysisStore(self.connection)
        self.addCleanup(analysis.close)
        chunk = RenditionChunk(
            doi=A, rendition=Rendition.OCR, index=0, page=1, text="Pt", embedding=[1.0]
        )
        chunks.replace(A, "a.pdf", Rendition.OCR, WINDOW_SET, [chunk], SourceText())
        self.cypher(
            "MATCH (d:Document {doi: $doi}) CREATE (d)-[:HAS_FINDING]->"
            "(:PropertyFinding {key: 'k'})<-[:INCLUDES]-(:AnalysisRun {id: 'run'})",
            doi=A,
        )

        self.assertEqual(chunks.delete_document(A), 1)
        self.assertEqual(analysis.delete_run("run"), 1)

        self.assertEqual(self.documents(), before)
        rows = self.cypher("MATCH (d:Document)-[r]->() RETURN d.doi AS doi, type(r) AS type")
        self.assertEqual(rows, [{"doi": A, "type": "HAS_GROUND_TRUTH"}])

    def test_an_import_locks_documents_in_doi_order_whatever_the_file_order(self):
        self.store.import_file(file(f"{A},Pt,270", f"{C},Ru,300"))
        importer = self.new_store()
        importer.read_all()  # connected, so that only the lock can hold it up
        lock = "MATCH (d:Document {doi: $doi}) SET d.held = true"
        with ThreadPoolExecutor(1) as pool, self.driver.session() as session:
            with session.begin_transaction() as tx:
                tx.run(lock, doi=A).consume()
                pending = pool.submit(importer.import_file, file(f"{C},Ru,300", f"{A},Pt,270"))
                with self.assertRaises(TimeoutError):
                    pending.result(timeout=1)
                # It waits for A and holds nothing yet: C first could block another import.
                with self.driver.session() as other, other.begin_transaction(timeout=5) as free:
                    free.run(lock, doi=C).consume()
            self.assertEqual(pending.result(timeout=30).skipped, [C, A])

    def test_a_delete_waits_for_an_import_that_is_not_finished(self):
        deletes = {
            "one": lambda store: store.delete(A),
            "all": lambda store: store.delete_all(),
        }
        for name, delete in deletes.items():
            with self.subTest(name):
                self.fresh_store()
                self.store.import_file(file(f"{A},Pt,270"))
                deleter = self.new_store()
                deleter.read_all()  # connected, so that only the lock can hold it up
                with ThreadPoolExecutor(1) as pool, self.driver.session() as session:
                    with session.begin_transaction() as tx:
                        tx.run("MATCH (d:Document {doi: $doi}) SET d.held = true", doi=A).consume()
                        pending = pool.submit(delete, deleter)
                        with self.assertRaises(TimeoutError):
                            pending.result(timeout=1)
                        tx.run(
                            "MATCH (d:Document {doi: $doi})-[:HAS_GROUND_TRUTH]->(g) "
                            "DETACH DELETE g CREATE (d)-[:HAS_GROUND_TRUTH]->(:GroundTruth) ",
                            doi=A,
                        ).consume()
                        tx.run("MATCH (g:GroundTruth) SET g.doi = $doi", doi=A).consume()
                        tx.commit()
                    pending.result(timeout=30)
                self.assertEqual(self.cypher("MATCH (n) RETURN n"), [])

    def test_an_import_that_waited_for_the_document_to_be_deleted_still_stores_it(self):
        self.store.import_file(file(f"{A},Pt,270", f"{B},Ru,300"))
        importer = self.new_store()
        importer.read_all()  # connected, so that only the lock can hold it up
        content = file(f"{A},Pt,280", f"{B},Ru,300", name="second.csv")
        with ThreadPoolExecutor(1) as pool, self.driver.session() as session:
            with session.begin_transaction() as tx:
                # What deleting the Ground Truth does; a PDF's or a run's delete ends alike.
                tx.run("MATCH (g:GroundTruth {doi: $doi}) DETACH DELETE g", doi=A).consume()
                tx.run("MATCH (d:Document {doi: $doi}) DELETE d", doi=A).consume()
                pending = pool.submit(importer.import_file, content)
                with self.assertRaises(TimeoutError):
                    pending.result(timeout=1)
                tx.commit()
            result = pending.result(timeout=30)

        self.assertEqual(result, ImportResult(added=[A], skipped=[B]))
        self.assertEqual(self.contents(), content.ground_truth.documents)
        rows = self.cypher("MATCH (d:Document)-[:HAS_GROUND_TRUTH]->() RETURN d.doi AS doi")
        self.assertEqual(sorted(row["doi"] for row in rows), [A, B])

    def test_other_writes_to_a_document_survive_the_delete_of_its_ground_truth(self):
        chunks = Neo4jChunkStore(self.connection)
        self.addCleanup(chunks.close)
        analysis = Neo4jAnalysisStore(self.connection)
        self.addCleanup(analysis.close)
        chunk = RenditionChunk(
            doi=A, rendition=Rendition.OCR, index=0, page=1, text="Pt", embedding=[1.0]
        )
        finding = StoredFinding(
            key="k",
            doi=A,
            file_name="a.pdf",
            property=Property.STABILITY,
            method=AnalysisMethod.PROMPTED,
            rendition=Rendition.OCR,
            model="m",
            prompt_version="v1",
            reported=False,
        )
        writes = {
            "HAS_CHUNK": lambda: chunks.replace(
                A, "a.pdf", Rendition.OCR, WINDOW_SET, [chunk], SourceText()
            ),
            "HAS_INDEX": lambda: chunks.record_index(
                A, "a.pdf", Rendition.OCR, WINDOW_SET, "indexed", 1, "h"
            ),
            "HAS_FINDING": lambda: analysis.save_finding("run", finding),
        }
        for relationship, write in writes.items():
            with self.subTest(relationship):
                self.fresh_store()
                self.store.import_file(file(f"{A},Pt,270"))
                chunks.count(A, Rendition.OCR, WINDOW_SET)  # connected, so that only the
                analysis.list_runs()  # lock can hold them up
                with ThreadPoolExecutor(1) as pool, self.driver.session() as session:
                    with session.begin_transaction() as tx:
                        tx.run("MATCH (g:GroundTruth) DETACH DELETE g").consume()
                        tx.run("MATCH (d:Document {doi: $doi}) DELETE d", doi=A).consume()
                        pending = pool.submit(write)
                        with self.assertRaises(TimeoutError):
                            pending.result(timeout=1)
                        tx.commit()
                    self.assertIsNone(pending.exception(timeout=30))

                rows = self.cypher(
                    f"MATCH (d:Document)-[:{relationship}]->() RETURN d.doi AS doi, "
                    "d.file_name AS file_name"
                )
                self.assertEqual(rows, [{"doi": A, "file_name": "a.pdf"}])


if __name__ == "__main__":
    unittest.main()
