"""The PromptSetRepository contract, run against the in-memory fake and, when NEO4J_TEST_URI
names a throwaway database (it is wiped), against Neo4j."""

import os
import shutil
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from analysis.prompt_sets import SEED_NOTE, PromptSetConflict
from analysis.prompt_store import Neo4jPromptSetRepository, reset_seeded
from infra.errors import NotFound, ServiceUnavailable
from infra.neo4j import Neo4jConnection
from vocabulary import Property

from tests.fakes import InMemoryPromptSetRepository
from tests.test_prompt_set_service import prompt_set_data

NEO4J_TEST_URI = os.getenv("NEO4J_TEST_URI")

OVERPOTENTIAL = Property.OVERPOTENTIAL
STABILITY = Property.STABILITY

# The seed files the image ships (COPY config).
CONFIG_PROMPTS = Path(__file__).resolve().parents[2] / "config" / "prompts"


def text(**overrides) -> str:
    return yaml.safe_dump(prompt_set_data(**overrides), allow_unicode=True)


class RepositoryContract:
    repository: object

    def seeded_repository(self, seed_dir):
        """A repository on the same storage that seeds from seed_dir, as after a restart."""
        raise NotImplementedError

    def seed_folder(self, **files: str) -> Path:
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder)
        for name, content in files.items():
            (folder / f"{name}.yaml").write_text(content, encoding="utf-8")
        return folder

    def test_the_first_call_seeds_every_property_from_config_prompts(self):
        repository = self.seeded_repository(CONFIG_PROMPTS)

        latest = repository.list_latest()

        self.assertEqual([v.property for v in latest], list(Property))
        self.assertEqual({v.number for v in latest}, {2})
        self.assertEqual({v.note for v in latest}, {SEED_NOTE})
        stability = (CONFIG_PROMPTS / "stability.yaml").read_text(encoding="utf-8")
        self.assertEqual(repository.latest(STABILITY).text, stability)

    def test_a_seed_file_without_a_version_key_starts_at_one(self):
        folder = self.seed_folder(overpotential=text())
        self.assertEqual(self.seeded_repository(folder).latest(OVERPOTENTIAL).number, 1)

    def test_a_seed_file_with_a_version_key_no_history_may_have_starts_at_one(self):
        folder = self.seed_folder(overpotential=text(version=202612201727))
        self.assertEqual(self.seeded_repository(folder).latest(OVERPOTENTIAL).number, 1)

    def test_seeding_again_or_after_a_restart_creates_no_duplicates(self):
        folder = self.seed_folder(overpotential=text(version=3))
        repository = self.seeded_repository(folder)
        repository.list_latest()
        repository.ensure_seeded()
        self.seeded_repository(folder).history(OVERPOTENTIAL)

        self.assertEqual([v.number for v in repository.history(OVERPOTENTIAL)], [3])

    def test_a_seeded_property_ignores_later_changes_to_its_seed_file(self):
        self.seeded_repository(self.seed_folder(overpotential=text(version=3))).list_latest()
        changed = self.seed_folder(
            overpotential=text(version=7, instructions="Changed."),
            stability=text(property="stability", examples=[]),
        )

        repository = self.seeded_repository(changed)

        self.assertEqual(repository.latest(OVERPOTENTIAL).number, 3)
        instructions = repository.latest(OVERPOTENTIAL).prompt_set.instructions
        self.assertEqual(instructions, "Report overpotentials.")
        self.assertEqual(repository.latest(STABILITY).number, 1)

    def test_a_missing_or_invalid_seed_file_leaves_only_that_property_without_a_prompt_set(self):
        folder = self.seed_folder(
            overpotential=text(),
            stability="property: [",
            activation_energy=text(),  # declares overpotential
        )
        repository = self.seeded_repository(folder)

        self.assertEqual([v.property for v in repository.list_latest()], [OVERPOTENTIAL])
        for prop in (STABILITY, Property.ACTIVATION_ENERGY, Property.ECONOMIC_VIABILITY):
            with self.subTest(prop=prop), self.assertRaises(NotFound):
                repository.latest(prop)

    def test_a_save_before_any_read_still_seeds_first(self):
        repository = self.seeded_repository(self.seed_folder(overpotential=text(version=2)))
        saved = repository.save(OVERPOTENTIAL, text(instructions="Edited."), base_version=2)
        self.assertEqual(saved.version.number, 3)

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

    def test_save_many_stores_each_changed_text_and_skips_the_unchanged(self):
        self.repository.save(OVERPOTENTIAL, text())
        stability = text(property="stability", examples=[])

        results = self.repository.save_many(
            {OVERPOTENTIAL: text(), STABILITY: stability}, note="import"
        )

        self.assertEqual([r.version.property for r in results], [OVERPOTENTIAL, STABILITY])
        self.assertEqual([r.created for r in results], [False, True])
        self.assertEqual(self.repository.latest(OVERPOTENTIAL).number, 1)
        self.assertEqual(self.repository.latest(STABILITY).note, "import")
        self.assertEqual(self.repository.latest(STABILITY).text, stability)

    def test_save_many_with_one_invalid_text_writes_nothing(self):
        texts = {OVERPOTENTIAL: text(), STABILITY: text(instructions="")}
        with self.assertRaises(ValueError):
            self.repository.save_many(texts)
        self.assertEqual(self.repository.list_latest(), [])


class InMemoryRepositoryTest(RepositoryContract, unittest.TestCase):
    def setUp(self):
        self.repository = InMemoryPromptSetRepository()

    def seeded_repository(self, seed_dir):
        return self.repository.restarted(seed_dir=seed_dir)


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
            lambda: repository.save_many({OVERPOTENTIAL: text()}),
        )
        for call in calls:
            with self.subTest(call=call), self.assertRaises(ServiceUnavailable):
                call()

    def test_seeding_with_neo4j_down_answers_service_unavailable(self):
        connection = Neo4jConnection(uri="bolt://127.0.0.1:1", password="unused")
        repository = Neo4jPromptSetRepository(connection, seed_dir=CONFIG_PROMPTS)
        self.addCleanup(repository.close)
        with self.assertRaises(ServiceUnavailable):
            repository.list_latest()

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

    def new_repository(self, seed_dir=None):
        repository = Neo4jPromptSetRepository(self.connection, seed_dir=seed_dir)
        self.addCleanup(repository.close)
        return repository

    def seeded_repository(self, seed_dir):
        reset_seeded()  # a new process
        return self.new_repository(seed_dir)

    def test_parallel_first_calls_seed_each_property_once(self):
        folder = self.seed_folder(overpotential=text(version=4))
        reset_seeded()
        repositories = [self.new_repository(folder) for _ in range(6)]

        def first_call(index):
            reset_seeded()  # each as its own process
            return repositories[index].history(OVERPOTENTIAL)

        with ThreadPoolExecutor(len(repositories)) as pool:
            list(pool.map(first_call, range(len(repositories))))

        self.assertEqual([v.number for v in self.repository.history(OVERPOTENTIAL)], [4])
        rows = self.cypher("MATCH (s:PromptSet) RETURN count(s) AS sets")
        self.assertEqual(rows, [{"sets": 1}])

    def test_seeding_waits_for_neo4j_and_happens_on_the_first_call_after_it_is_up(self):
        folder = self.seed_folder(overpotential=text())
        reset_seeded()
        repository = Neo4jPromptSetRepository(
            Neo4jConnection(uri="bolt://127.0.0.1:1", password="unused"), seed_dir=folder
        )
        self.addCleanup(repository.close)
        with self.assertRaises(ServiceUnavailable):
            repository.list_latest()

        repository.close()
        repository.connection = self.connection

        self.assertEqual([v.number for v in repository.history(OVERPOTENTIAL)], [1])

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
