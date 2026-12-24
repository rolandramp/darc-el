"""The PromptSetRepository contract, run against the in-memory fake and, when NEO4J_TEST_URI
names a throwaway database (it is wiped), against Neo4j."""

import os
import shutil
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from analysis.prompt_archive import read_history_zip, write_history_zip
from analysis.prompt_sets import (
    SEED_NOTE,
    PromptSetConflict,
    PromptSetVersion,
    parse_prompt_set,
)
from analysis.prompt_store import Neo4jPromptSetRepository, reset_seeded, version_to_node
from infra.errors import Conflict, NotFound, ServiceUnavailable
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


def version(prop: Property, number: int, instructions: str | None = None) -> PromptSetVersion:
    """A version as a History Zip brings it, dated and noted unlike anything saved here."""
    content = text(
        property=prop.value, instructions=instructions or f"Imported {number}.", examples=[]
    )
    prompt_set = parse_prompt_set(content, prop)
    return PromptSetVersion(
        property=prop,
        number=number,
        text=content,
        fingerprint=prompt_set.fingerprint(),
        created_at=f"2026-01-{number:02d}T08:00:00+00:00",
        note=f"note {number}",
        prompt_set=prompt_set,
    )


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

    def test_all_versions_are_listed_by_property_then_number(self):
        self.repository.save(STABILITY, version(STABILITY, 1).text)
        for number in (1, 2):
            self.repository.save(OVERPOTENTIAL, version(OVERPOTENTIAL, number).text)

        listed = [(v.property, v.number) for v in self.repository.all_versions()]

        self.assertEqual(listed, [(OVERPOTENTIAL, 1), (OVERPOTENTIAL, 2), (STABILITY, 1)])

    def test_reading_all_versions_seeds_first(self):
        repository = self.seeded_repository(self.seed_folder(overpotential=text(version=2)))
        self.assertEqual([v.number for v in repository.all_versions()], [2])

    def test_an_import_adds_missing_versions_with_their_number_date_and_note(self):
        history = [version(OVERPOTENTIAL, 1), version(STABILITY, 2), version(STABILITY, 3)]

        results = self.repository.import_versions(reversed(history))

        self.assertEqual(self.repository.all_versions(), history)
        self.assertEqual(
            [r.model_dump() for r in results],
            [
                {"property": OVERPOTENTIAL, "added": [1], "skipped": 0, "latest": 1},
                {"property": STABILITY, "added": [2, 3], "skipped": 0, "latest": 3},
            ],
        )

    def test_an_import_skips_a_version_with_the_same_text_and_keeps_its_date_and_note(self):
        stored = self.repository.save(OVERPOTENTIAL, version(OVERPOTENTIAL, 1).text, note="mine")

        [result] = self.repository.import_versions(
            [version(OVERPOTENTIAL, 1), version(OVERPOTENTIAL, 2)]
        )

        self.assertEqual((result.added, result.skipped, result.latest), ([2], 1, 2))
        self.assertEqual(self.repository.get(OVERPOTENTIAL, 1), stored.version)

    def test_an_import_leaves_versions_it_does_not_hold_alone(self):
        history = [version(STABILITY, 1), version(OVERPOTENTIAL, 1), version(OVERPOTENTIAL, 2)]
        self.repository.import_versions(history)

        [result] = self.repository.import_versions([version(OVERPOTENTIAL, 1)])

        self.assertEqual((result.added, result.skipped, result.latest), ([], 1, 2))
        self.assertEqual(len(self.repository.all_versions()), 3)

    def test_an_older_version_leaves_the_live_one_and_a_newer_one_becomes_live(self):
        self.repository.import_versions([version(OVERPOTENTIAL, 3)])

        [older] = self.repository.import_versions([version(OVERPOTENTIAL, 2)])
        self.assertEqual(self.repository.latest(OVERPOTENTIAL), version(OVERPOTENTIAL, 3))
        [newer] = self.repository.import_versions([version(OVERPOTENTIAL, 4)])
        self.assertEqual(self.repository.latest(OVERPOTENTIAL), version(OVERPOTENTIAL, 4))

        self.assertEqual((older.latest, newer.latest), (3, 4))
        saved = self.repository.save(OVERPOTENTIAL, text()).version
        self.assertEqual(saved.number, 5)

    def test_importing_the_same_zip_twice_changes_nothing_the_second_time(self):
        content = write_history_zip([version(OVERPOTENTIAL, 1), version(STABILITY, 2)])
        self.repository.import_versions(read_history_zip(content))
        before = self.repository.all_versions()

        results = self.repository.import_versions(read_history_zip(content))

        self.assertEqual([(r.added, r.skipped) for r in results], [([], 1), ([], 1)])
        self.assertEqual(self.repository.all_versions(), before)
        self.assertEqual(write_history_zip(before), content)

    def test_one_conflict_or_gap_imports_nothing_and_all_of_them_are_reported(self):
        self.repository.import_versions(
            [version(OVERPOTENTIAL, 1), version(OVERPOTENTIAL, 2), version(STABILITY, 1)]
        )
        before = self.repository.all_versions()

        with self.assertRaises(Conflict) as caught:
            self.repository.import_versions(
                [
                    version(Property.ACTIVATION_ENERGY, 1),  # would be fine on its own
                    version(OVERPOTENTIAL, 1, "Another text."),
                    version(OVERPOTENTIAL, 2, "Another text, too."),
                    version(OVERPOTENTIAL, 3),
                    version(STABILITY, 5),
                ]
            )

        self.assertEqual(self.repository.all_versions(), before)
        self.assertEqual(len(caught.exception.problems), 3)
        for problem, named in zip(
            caught.exception.problems,
            (
                "overpotential: version 1 ",
                "overpotential: version 2 ",
                "stability: versions 2 to 4 ",
            ),
        ):
            self.assertIn(named, problem)
            self.assertIn(problem, str(caught.exception))

    def test_an_import_below_the_stored_versions_may_not_leave_a_gap(self):
        self.repository.import_versions([version(OVERPOTENTIAL, 4)])
        with self.assertRaises(Conflict):
            self.repository.import_versions([version(OVERPOTENTIAL, 2)])
        self.assertEqual([v.number for v in self.repository.all_versions()], [4])

    def test_an_import_into_an_empty_database_does_not_seed_first(self):
        folder = self.seed_folder(
            overpotential=text(version=2), stability=text(property="stability", examples=[])
        )
        repository = self.seeded_repository(folder)

        repository.import_versions([version(OVERPOTENTIAL, 2)])

        # Its own text for version 2 is no conflict, and only the other Property is seeded.
        self.assertEqual(repository.history(OVERPOTENTIAL), [version(OVERPOTENTIAL, 2)])
        self.assertEqual(repository.latest(STABILITY).note, SEED_NOTE)

    def test_an_import_of_no_versions_does_nothing(self):
        self.assertEqual(self.repository.import_versions([]), [])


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
            repository.all_versions,
            lambda: repository.import_versions([version(OVERPOTENTIAL, 1)]),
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

    def test_imports_and_saves_at_the_same_time_leave_no_gap_and_no_double_number(self):
        self.repository.import_versions([version(OVERPOTENTIAL, 1)])
        imported = [version(OVERPOTENTIAL, 1), version(OVERPOTENTIAL, 2)]
        repositories = [self.new_repository() for _ in range(8)]

        def write(index):
            if index % 2:
                edit = text(instructions=f"Edit {index}.")
                return repositories[index].save(OVERPOTENTIAL, edit).version.number
            try:
                return repositories[index].import_versions(imported)[0].added
            except Conflict:  # a save took number 2 first
                return []

        with ThreadPoolExecutor(len(repositories)) as pool:
            results = list(pool.map(write, range(len(repositories))))

        saved = [result for result in results if isinstance(result, int)]
        added = [number for result in results if isinstance(result, list) for number in result]
        self.assertEqual(len(saved), 4)
        self.assertEqual(sorted([1, *saved, *added]), list(range(1, 2 + len(saved) + len(added))))
        numbers = [v.number for v in self.repository.all_versions()]
        self.assertEqual(numbers, sorted([1, *saved, *added]))

    def test_an_import_waits_for_a_save_that_is_not_finished(self):
        self.repository.import_versions([version(OVERPOTENTIAL, 1)])
        importer = self.new_repository()
        importer.import_versions([])  # connected, so that only the lock can hold it up
        with ThreadPoolExecutor(1) as pool, self.repository._session() as session:
            with session.begin_transaction() as tx:
                tx.run(
                    "MATCH (s:PromptSet {property: 'overpotential'}) SET s.held = true"
                ).consume()
                pending = pool.submit(importer.import_versions, [version(OVERPOTENTIAL, 3)])
                with self.assertRaises(TimeoutError):
                    pending.result(timeout=1)
                node = version_to_node(version(OVERPOTENTIAL, 2))
                tx.run(
                    "MATCH (s:PromptSet {property: 'overpotential'}) REMOVE s.held "
                    "CREATE (s)-[:HAS_VERSION]->(v:PromptSetVersion) SET v = $node",
                    node=node,
                ).consume()
                tx.commit()
            # It reads version 2 only after the wait, or version 3 would leave a gap.
            self.assertEqual(pending.result(timeout=30)[0].added, [3])

    def test_a_refused_import_leaves_no_empty_prompt_set_behind(self):
        self.repository.import_versions([version(STABILITY, 1)])
        with self.assertRaises(Conflict):
            self.repository.import_versions([version(OVERPOTENTIAL, 1), version(STABILITY, 3)])
        rows = self.cypher("MATCH (s:PromptSet) RETURN s.property AS property")
        self.assertEqual(rows, [{"property": "stability"}])

    def test_an_import_leaves_the_links_of_analysis_runs_alone(self):
        self.repository.import_versions([version(OVERPOTENTIAL, 2)])
        self.cypher(
            "MATCH (v:PromptSetVersion) "
            "CREATE (:AnalysisRun {id: 'run'})-[:USED_PROMPT {property: v.property}]->(v)"
        )

        self.repository.import_versions([version(OVERPOTENTIAL, n) for n in (1, 2, 3)])

        rows = self.cypher(
            "MATCH (r:AnalysisRun)-[u:USED_PROMPT]->(v:PromptSetVersion) "
            "RETURN r.id AS run, u.property AS property, v.number AS number"
        )
        self.assertEqual(rows, [{"run": "run", "property": "overpotential", "number": 2}])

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
