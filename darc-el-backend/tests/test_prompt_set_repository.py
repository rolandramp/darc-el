"""The PromptSetRepository contract, run against the in-memory fake and, when NEO4J_TEST_URI
names a throwaway database (it is wiped), against Neo4j."""

import os
import unittest
from concurrent.futures import ThreadPoolExecutor

import yaml
from analysis.prompt_sets import PromptSetConflict
from analysis.prompt_store import Neo4jPromptSetRepository
from infra.errors import NotFound, ServiceUnavailable
from infra.neo4j import Neo4jConnection
from vocabulary import Property

from tests.fakes import InMemoryPromptSetRepository
from tests.test_prompt_set_service import prompt_set_data

NEO4J_TEST_URI = os.getenv("NEO4J_TEST_URI")

OVERPOTENTIAL = Property.OVERPOTENTIAL


def text(**overrides) -> str:
    return yaml.safe_dump(prompt_set_data(**overrides), allow_unicode=True)


class RepositoryContract:
    repository: object

    def test_versions_are_numbered_from_one_without_gaps(self):
        first = self.repository.save(OVERPOTENTIAL, text())
        second = self.repository.save(OVERPOTENTIAL, text(instructions="Report every η."))

        self.assertTrue(first.created)
        self.assertIsNone(first.previous)
        self.assertEqual(first.version.number, 1)
        self.assertEqual(second.version.number, 2)
        self.assertEqual(second.previous.number, 1)
        self.assertEqual(self.repository.latest(OVERPOTENTIAL).number, 2)

    def test_text_equal_to_the_latest_creates_no_version(self):
        saved = self.repository.save(OVERPOTENTIAL, "# kept\r\n" + text(), note="first")
        again = self.repository.save(OVERPOTENTIAL, "# kept\n" + text())

        self.assertFalse(again.created)
        self.assertEqual(again.version.number, 1)
        self.assertEqual(again.version.note, "first")
        self.assertEqual(len(self.repository.history(OVERPOTENTIAL)), 1)
        self.assertEqual(saved.version.text, "# kept\n" + text())

    def test_stored_text_ends_in_a_newline_and_keeps_comments(self):
        version = self.repository.save(OVERPOTENTIAL, "# why\r\n" + text().rstrip("\n")).version
        self.assertEqual(version.text, "# why\n" + text())
        self.assertEqual(version.tag, f"v1+{version.prompt_set.fingerprint()}")
        self.assertEqual(version.fingerprint, version.prompt_set.fingerprint())
        self.assertTrue(version.created_at)

    def test_a_stale_base_version_is_a_conflict_and_writes_nothing(self):
        self.repository.save(OVERPOTENTIAL, text())
        self.repository.save(OVERPOTENTIAL, text(instructions="Second."), base_version=1)

        with self.assertRaises(PromptSetConflict):
            self.repository.save(OVERPOTENTIAL, text(instructions="Third."), base_version=1)
        self.assertEqual(self.repository.latest(OVERPOTENTIAL).number, 2)

    def test_invalid_text_is_refused_and_writes_nothing(self):
        self.repository.save(OVERPOTENTIAL, text())
        invalid_texts = (
            "property: [",
            "- a list",
            text(instructions=""),
            text(property="stability", examples=[]),
        )
        for invalid in invalid_texts:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.repository.save(OVERPOTENTIAL, invalid)
        self.assertEqual(len(self.repository.history(OVERPOTENTIAL)), 1)

    def test_history_is_newest_first_and_get_finds_any_version(self):
        for instructions in ("One.", "Two.", "Three."):
            self.repository.save(OVERPOTENTIAL, text(instructions=instructions), note=instructions)

        history = self.repository.history(OVERPOTENTIAL)
        self.assertEqual([v.number for v in history], [3, 2, 1])
        self.assertEqual(self.repository.get(OVERPOTENTIAL, 2).note, "Two.")
        self.assertEqual(self.repository.get(OVERPOTENTIAL, 1).prompt_set.instructions, "One.")
        self.assertEqual(self.repository.history(Property.STABILITY), [])

    def test_a_missing_version_or_property_is_not_found(self):
        self.repository.save(OVERPOTENTIAL, text())
        with self.assertRaises(NotFound):
            self.repository.get(OVERPOTENTIAL, 2)
        with self.assertRaises(NotFound):
            self.repository.latest(Property.STABILITY)

    def test_list_latest_gives_each_property_its_latest_version(self):
        self.repository.save(OVERPOTENTIAL, text())
        self.repository.save(OVERPOTENTIAL, text(instructions="Second."))
        self.repository.save(Property.STABILITY, text(property="stability", examples=[]))

        latest = {v.property: v.number for v in self.repository.list_latest()}
        self.assertEqual(latest, {OVERPOTENTIAL: 2, Property.STABILITY: 1})


class InMemoryRepositoryTest(RepositoryContract, unittest.TestCase):
    def setUp(self):
        self.repository = InMemoryPromptSetRepository()


class UnreachableNeo4jTest(unittest.TestCase):
    def test_every_call_answers_service_unavailable(self):
        connection = Neo4jConnection(uri="bolt://127.0.0.1:1", password="unused")
        repository = Neo4jPromptSetRepository(connection)
        self.addCleanup(repository.close)
        calls = (
            repository.list_latest,
            lambda: repository.latest(OVERPOTENTIAL),
            lambda: repository.history(OVERPOTENTIAL),
            lambda: repository.get(OVERPOTENTIAL, 1),
            lambda: repository.save(OVERPOTENTIAL, text()),
        )
        for call in calls:
            with self.subTest(call=call), self.assertRaises(ServiceUnavailable):
                call()

    def test_invalid_text_is_refused_before_neo4j_is_asked(self):
        connection = Neo4jConnection(uri="bolt://127.0.0.1:1", password="unused")
        repository = Neo4jPromptSetRepository(connection)
        self.addCleanup(repository.close)
        with self.assertRaises(ValueError):
            repository.save(OVERPOTENTIAL, "property: [")


@unittest.skipUnless(NEO4J_TEST_URI, "NEO4J_TEST_URI names no throwaway Neo4j")
class Neo4jRepositoryTest(RepositoryContract, unittest.TestCase):
    def setUp(self):
        self.connection = Neo4jConnection(
            uri=NEO4J_TEST_URI,
            user=os.getenv("NEO4J_TEST_USER", "neo4j"),
            password=os.getenv("NEO4J_TEST_PASS", ""),
        )
        self.repository = self.new_repository()
        self.cypher("MATCH (n) DETACH DELETE n")

    def new_repository(self):
        repository = Neo4jPromptSetRepository(self.connection)
        self.addCleanup(repository.close)
        return repository

    def cypher(self, query, **params):
        with self.repository._session() as session:
            return session.run(query, **params).data()

    def test_concurrent_saves_get_distinct_numbers_without_gaps(self):
        self.repository.save(OVERPOTENTIAL, text())
        repositories = [self.new_repository() for _ in range(6)]

        def save(index):
            instructions = f"Edit {index}."
            return repositories[index].save(OVERPOTENTIAL, text(instructions=instructions))

        with ThreadPoolExecutor(len(repositories)) as pool:
            results = list(pool.map(save, range(len(repositories))))

        numbers = sorted(result.version.number for result in results)
        self.assertEqual(numbers, list(range(2, 2 + len(repositories))))
        self.assertEqual(len(self.repository.history(OVERPOTENTIAL)), 1 + len(repositories))

    def test_the_schema_refuses_a_second_version_with_the_same_number(self):
        self.repository.save(OVERPOTENTIAL, text())
        with self.assertRaises(Exception) as caught:
            self.cypher(
                "CREATE (:PromptSetVersion {property: $p, number: 1, text: 'x'})",
                p=OVERPOTENTIAL.value,
            )
        self.assertIn("constraint", str(caught.exception).lower())
        with self.assertRaises(Exception):
            self.cypher("CREATE (:PromptSet {property: $p})", p=OVERPOTENTIAL.value)

    def test_versions_are_linked_from_one_prompt_set(self):
        self.repository.save(OVERPOTENTIAL, text())
        self.repository.save(OVERPOTENTIAL, text(instructions="Second."))
        rows = self.cypher(
            "MATCH (s:PromptSet)-[:HAS_VERSION]->(v:PromptSetVersion) "
            "RETURN s.property AS property, count(v) AS versions"
        )
        self.assertEqual(rows, [{"property": "overpotential", "versions": 2}])


if __name__ == "__main__":
    unittest.main()
