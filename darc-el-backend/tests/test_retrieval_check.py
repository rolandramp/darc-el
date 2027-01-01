"""The retrieval check: how often the passage with a known value or quote is retrieved."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from analysis import (
    AnalysisRun,
    Evidence,
    InMemoryAnalysisStore,
    PropertyValue,
    RetrievalMethod,
    StoredFinding,
)
from analysis.history_zip import write_history_zip
from corpus import RenditionStore, rendition_file
from ground_truth import parse_ground_truth_rows
from indexing import InMemoryChunkStore, RenditionIndexService
from infra.errors import NotConfigured, ServiceUnavailable
from neo4j.exceptions import ServiceUnavailable as DriverUnavailable
from pypdf import PdfWriter
from vocabulary import AnalysisMethod, Property, Quantity, Rendition
from workspace import MemoryStorage

import analyze_cli
from tests.fakes import (
    WINDOW,
    FakeModels,
    InMemoryPromptSetRepository,
    cli_workspace,
    config_prompt_sets,
    markdown,
    recording_traces,
)
from tests.test_history_zip import version as prompt_version
from tests.test_history_zip import yaml_text
from tests.test_retrieval import PROMPT_SETS, FakeEmbedder

DOI, OTHER, NO_RENDITION = "10.1039/d3mh02090h", "10.1002/adfm.202204086", "10.1000/none"
STEM, OTHER_STEM = "10.1039_D3MH02090H", "10.1002_adfm.202204086"

# Ranked below every Chunk about the overpotential.
OFF_TOPIC = "cost cost cost: 310 mV."

GROUND_TRUTH = parse_ground_truth_rows(
    [
        ("doi", "Material", "Overpotential (mV)", "Stability test (h)"),
        (DOI, "A", 310, 275),
        (DOI, "B", 350, None),
        (DOI, "C", 999, None),
        (NO_RENDITION, "D", 1, None),
    ]
)


def finding(key, quote, *, verified=True, method="prompted", rendition="ocr", doi=DOI):
    return StoredFinding(
        key=key,
        doi=doi,
        property=Property.OVERPOTENTIAL,
        reported=True,
        values=[
            PropertyValue(
                quantity=Quantity.OVERPOTENTIAL_MV,
                value=1,
                unit="mV",
                evidence=Evidence(quote=quote, page=1, verified=verified),
            )
        ],
        method=AnalysisMethod(method),
        rendition=Rendition(rendition),
        model="m",
        prompt_version="v1",
    )


def stored(*findings):
    """An analysis store holding each Finding in a run of its method and Rendition."""
    store = InMemoryAnalysisStore()
    for number, item in enumerate(findings):
        run = AnalysisRun(
            id=f"r{number}",
            method=item.method,
            rendition=item.rendition,
            model="m",
            properties=[item.property],
            prompt_versions={},
            dois=[item.doi],
            started_at=f"2026-01-01T00:00:0{number}",
        )
        store.save_run(run)
        store.save_finding(run.id, item)
    return store


def filler(length):
    return ("nothing of note here. " * length)[:length]


class BatchingEmbedder(FakeEmbedder):
    """Like the llama.cpp server: texts embedded together change each other's vectors a little,
    differently each time."""

    batches = 0

    def embed_documents(self, texts):
        self.batches += 1
        vectors = super().embed_documents(texts)
        if len(texts) > 1:
            for n, vector in enumerate(vectors):
                vector[1] += 7 * n * self.batches % 11
        return vectors


class RetrievalCheckTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "data"
        self.source.mkdir()
        self.embedder = FakeEmbedder()
        self.write({1: "Intro.", 2: "The overpotentials are 310, 350 and 390 mV.", 3: "For 275 h."})
        self.pdf(STEM, pages=3)

    def write(self, pages, stem=STEM, rendition="ocr"):
        path = rendition_file(self.root, Rendition(rendition), stem)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(markdown(pages), encoding="utf-8")

    def pdf(self, stem, pages):
        writer = PdfWriter()
        for _ in range(pages):
            writer.add_blank_page(100, 100)
        writer.write(self.source / f"{stem}.pdf")

    def check(self, *args, storage=None, ground_truth=GROUND_TRUTH, embedder=None, prompts=True):
        """Run the command; return (exit code, stdout, stderr, the JSON written or None)."""
        out = Path(tempfile.mkdtemp(dir=self.root))
        stdout, stderr = io.StringIO(), io.StringIO()
        changes = {
            "models": FakeModels(client=None, embedder=embedder or self.embedder),
            "storage": storage or MemoryStorage(),
            "ground_truth": ground_truth,
            "source_root": self.source,
        }
        if prompts:
            changes["prompt_sets"] = config_prompt_sets()
        with (
            cli_workspace(**changes),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            code = analyze_cli.main(
                ["retrieval-check", "--extracted-root", str(self.root), "--out", str(out), *args]
            )
        files = list(out.glob("*.json"))
        report = json.loads(files[0].read_text(encoding="utf-8")) if files else None
        return code, stdout.getvalue(), stderr.getvalue(), report

    def row(self, report, prop="overpotential", kind="value", rendition="ocr"):
        [row] = [
            r
            for r in report["rows"]
            if (r["property"], r["kind"], r["rendition"]) == (prop, kind, rendition)
        ]
        return row

    def test_counts_ground_truth_values_per_property(self):
        code, _, _, report = self.check("--renditions", "ocr")

        self.assertEqual(code, 0)
        row = self.row(report)
        self.assertEqual((row["targets"], row["not_in_text"], row["in_text"]), (3, 1, 2))
        self.assertEqual(row["found_in_top"], {"4": 2, "8": 2, "12": 2, "16": 2})
        self.assertEqual(row["found_in_budget"], 2)
        self.assertEqual(self.row(report, "stability")["in_text"], 1)

    def test_pypdf_and_ocr_by_default(self):
        self.write({1: "Only 310 mV here."}, rendition="pypdf")
        self.write({1: "Only 310 mV here."}, rendition="ocr_figures")
        _, _, _, report = self.check()

        self.assertEqual(self.row(report, rendition="pypdf")["in_text"], 1)
        self.assertEqual(self.row(report, rendition="ocr")["in_text"], 2)
        self.assertEqual({row["rendition"] for row in report["rows"]}, {"pypdf", "ocr"})

    def test_the_longest_rendition_name_keeps_the_columns_apart(self):
        pages = {n: "overpotential " * 20 for n in range(1, 10)}
        self.write(pages | {10: OFF_TOPIC}, rendition="ocr_figures")
        _, stdout, _, _ = self.check("--renditions", "ocr_figures")
        self.assertRegex(stdout, r"(?m)^ocr_figures +overpotential +value")
        self.assertRegex(stdout, rf"(?m)^  ocr_figures +{DOI} +p\. 10 ")

    def test_a_quote_cut_in_two_by_a_chunk_border_is_a_miss(self):
        quote = "overpotential " + "q" * 200 + " of 310 mV"  # longer than the overlap of 150
        whole = quote + "."
        cut = filler(1030) + " " + quote + "."
        for text, rank, found in ((whole, 1, 1), (cut, None, 0)):
            self.write({1: text})
            storage = MemoryStorage(analysis=stored(finding("k", quote)))
            _, stdout, _, report = self.check("--renditions", "ocr", storage=storage)

            row = self.row(report, kind="quote")
            self.assertEqual((row["in_text"], row["not_in_text"]), (1, 0))
            self.assertEqual(row["found_in_top"]["16"], found)
            [target] = [t for t in report["targets"] if t["kind"] == "quote"]
            self.assertEqual((target["rank"], target["pages"]), (rank, [1]))
            self.assertEqual("cut by a Chunk border" in stdout, not found)

    def test_quotes_are_verified_prompted_ones_of_the_same_rendition_once(self):
        self.write({1: "η of 310 mV, then η of 350 mV."})
        storage = MemoryStorage(
            analysis=stored(
                finding("a", "η of 310 mV"),
                finding("b", "η of  310 mV,"),  # the same quote, as evidence is compared
                finding("c", "η of 350 mV", verified=False),
                finding("d", "η of 350 mV", method="retrieval"),
                finding("e", "η of 350 mV", rendition="pypdf"),
                finding("f", "no longer in the text"),
            )
        )
        _, _, _, report = self.check("--renditions", "ocr", storage=storage)

        row = self.row(report, kind="quote")
        self.assertEqual((row["targets"], row["not_in_text"], row["in_text"]), (2, 1, 1))

    def test_quotes_of_documents_without_ground_truth_count(self):
        self.write({1: "η of 200 mV"}, stem=OTHER_STEM)
        storage = MemoryStorage(analysis=stored(finding("a", "η of 200 mV", doi=OTHER)))
        _, _, _, report = self.check("--renditions", "ocr", storage=storage)

        self.assertEqual(self.row(report, kind="quote")["in_text"], 1)

    def test_a_value_ranked_below_the_top_chunks_counts_only_further_down(self):
        # Five Chunks on topic outrank the one with the value.
        pages = {n: "overpotential " * 20 for n in range(1, 6)}
        self.write(pages | {6: OFF_TOPIC})
        _, _, _, report = self.check("--renditions", "ocr")

        row = self.row(report)
        self.assertEqual(row["found_in_top"], {"4": 0, "8": 1, "12": 1, "16": 1})
        [target] = [t for t in report["targets"] if t["value"] == 310]
        self.assertEqual(target["rank"], 6)

    def test_missed_targets_are_listed_with_their_page(self):
        pages = {n: "overpotential " * 20 for n in range(1, 10)}
        self.write(pages | {10: OFF_TOPIC})
        _, stdout, _, _ = self.check("--renditions", "ocr")

        self.assertRegex(stdout, rf"{DOI} +p\. 10 .*310 mV.*rank 10")

    def test_the_budget_ends_within_the_chunk_that_exceeds_it(self):
        # 8 full Chunks fill the 9,600 characters; the ninth is in the top 12 but outside.
        pages = {n: ("overpotential " * 100)[:1200].strip("o ") for n in range(1, 9)}
        pages = {n: text.ljust(1200, "x") for n, text in pages.items()}
        self.write(pages | {9: OFF_TOPIC})
        _, _, _, report = self.check("--renditions", "ocr")

        row = self.row(report)
        self.assertEqual(report["budget_characters"], 9600)
        self.assertEqual((row["found_in_top"]["12"], row["found_in_budget"]), (1, 0))

    def test_short_chunks_leave_room_in_the_budget_for_more_than_eight(self):
        pages = {n: "overpotential " * 20 for n in range(1, 10)}
        self.write(pages | {10: OFF_TOPIC})
        _, _, _, report = self.check("--renditions", "ocr")

        row = self.row(report)
        self.assertEqual((row["found_in_top"]["8"], row["found_in_budget"]), (0, 1))

    def test_ranks_agree_with_what_the_retrieval_method_retrieves(self):
        topics = ("overpotential", "stability", "cost", "neutral words", "mA cm⁻²")
        self.write(
            {n: f"{topics[n % 5]} " * (n % 7 + 1) + f"value {300 + n} mV" for n in range(1, 21)}
        )
        truth = parse_ground_truth_rows(
            [("doi", "Material", "Overpotential (mV)")]
            + [(DOI, str(n), 300 + n) for n in range(1, 21)]
        )
        renditions, chunks = RenditionStore(root=self.root), InMemoryChunkStore()
        indexer = RenditionIndexService(renditions, self.embedder, chunks, WINDOW)
        pages = {}
        for keyword_search, option in ((False, ()), (True, ("--option", "keyword"))):
            _, _, _, report = self.check("--renditions", "ocr", *option, ground_truth=truth)
            for top_k in (4, 8, 12, 16):
                method = RetrievalMethod(
                    None,  # ty: ignore[invalid-argument-type]  # only retrieves, asks nothing
                    self.embedder,
                    chunks,
                    renditions,
                    WINDOW,
                    indexer,
                    top_k=top_k,
                    keyword_search=keyword_search,
                )
                retrieved = method.retrieve(DOI, Rendition.OCR, PROMPT_SETS[Property.OVERPOTENTIAL])
                found = pages[keyword_search, top_k] = {c.page for c in retrieved}
                with self.subTest(keyword_search=keyword_search, top_k=top_k):
                    self.assertEqual(
                        {t["pages"][0] for t in report["targets"] if t["rank"] <= top_k}, found
                    )
                    self.assertEqual(
                        [c.index for c in retrieved], sorted(c.index for c in retrieved)
                    )
        self.assertNotEqual(pages[False, 4], pages[True, 4])

    def test_opens_no_step_in_langfuse(self):
        traces = recording_traces(self)
        _, _, _, report = self.check("--renditions", "ocr", "--option", "keyword")

        self.assertTrue(report["targets"])
        self.assertEqual((traces.scopes, traces.steps), ([], []))

    def test_names_documents_left_out_and_one_page_pdfs(self):
        self.pdf(STEM, pages=1)
        _, stdout, _, report = self.check("--renditions", "ocr")

        self.assertEqual(report["left_out"], {"ocr": [NO_RENDITION]})
        self.assertEqual(report["one_page_pdfs"], [DOI])
        self.assertIn(NO_RENDITION, stdout)
        self.assertRegex(stdout, rf"one-page PDF.*{DOI}")

    def test_a_one_page_ground_truth_document_is_named_also_when_left_out(self):
        self.pdf("10.1000_none", pages=1)
        _, _, _, report = self.check("--renditions", "ocr")
        self.assertEqual(report["one_page_pdfs"], [NO_RENDITION])

    def test_the_same_result_twice(self):
        storage = MemoryStorage(analysis=stored(finding("a", "310, 350 and 390 mV")))
        first = self.check("--renditions", "ocr", storage=storage)
        second = self.check("--renditions", "ocr", storage=storage)
        self.assertEqual(first[3], second[3])

    def test_the_same_result_twice_from_a_server_that_batches(self):
        embedder = BatchingEmbedder()
        self.write({n: "overpotential " * n + f"stability {300 + n} mV" for n in range(1, 9)})
        truth = parse_ground_truth_rows(
            [("doi", "Material", "Overpotential (mV)")]
            + [(DOI, str(n), 300 + n) for n in range(1, 9)]
        )
        first, second = (
            self.check("--renditions", "ocr", embedder=embedder, ground_truth=truth)[3]
            for _ in range(2)
        )
        self.assertEqual(first, second)

    def test_neo4j_is_only_read(self):
        args = analyze_cli.build_parser().parse_args(["retrieval-check"])
        with patch.dict(os.environ, {"NEO4J_PASS": "x"}):
            storage = analyze_cli.workspace_from_args(args).storage
            self.assertFalse(storage._connect().apply_schema)

    def test_stores_no_chunks(self):
        chunks = InMemoryChunkStore()
        self.check("--renditions", "ocr", storage=MemoryStorage(chunks=chunks))
        self.assertEqual((chunks.chunks, chunks.records), ({}, {}))

    def test_without_neo4j_it_stops_and_names_it(self):
        class FailingStore(InMemoryAnalysisStore):
            """Fails as the Neo4j driver does, whose errors this store lets through."""

            def list_runs(self):
                raise DriverUnavailable("connection refused")

        def fail(error):
            raise error

        no_password = NotConfigured("Missing Neo4j password")
        down = ServiceUnavailable("Neo4j cannot be reached")
        for name, storage, prompts, expected in (
            ("password", MemoryStorage(prompt_sets=lambda: fail(no_password)), False, 2),
            ("prompts", MemoryStorage(prompt_sets=lambda: fail(down)), False, 1),
            ("findings", MemoryStorage(analysis=FailingStore()), True, 1),
        ):
            with self.subTest(name):
                code, stdout, stderr, report = self.check(
                    "--renditions", "ocr", storage=storage, prompts=prompts
                )
                self.assertEqual((code, stdout, report), (expected, "", None))
                self.assertIn("Neo4j", stderr)

    def test_a_property_that_is_not_stored_takes_its_latest_seed_version(self):
        seed = self.root / "seed.zip"
        history = [
            prompt_version(
                prop, number, f"{yaml_text(prop.value)}retrieval_queries: [take {number}]\n"
            )
            for prop, number in (
                (Property.OVERPOTENTIAL, 2),
                (Property.OVERPOTENTIAL, 3),
                (Property.STABILITY, 1),
            )
        ]
        seed.write_bytes(write_history_zip(history))

        with patch.object(analyze_cli, "PROMPTS_ZIP", seed):
            nothing_stored = MemoryStorage(prompt_sets=InMemoryPromptSetRepository)
            code, stdout, _, report = self.check(
                "--renditions", "ocr", storage=nothing_stored, prompts=False
            )

        self.assertEqual(code, 0)
        self.assertEqual(report["seeded_prompt_sets"], ["overpotential", "stability"])
        self.assertIn("config/prompts/prompt-sets.zip", stdout)
        tags = {"overpotential": history[1].tag, "stability": history[2].tag}
        self.assertEqual(report["prompt_versions"], tags)
        self.assertEqual(report["queries"]["overpotential"], ["take 3"])

    def test_records_what_the_result_depends_on(self):
        _, _, _, report = self.check("--renditions", "ocr")

        self.assertEqual(report["chunk_version"], "window-1200-150")
        self.assertEqual(report["chunks"], "1200/150")
        self.assertEqual(report["embedding_model"], "fake-embed")
        self.assertEqual(
            report["queries"]["overpotential"],
            PROMPT_SETS[Property.OVERPOTENTIAL].retrieval_queries,
        )
        [document] = report["documents"]
        self.assertEqual((document["doi"], document["chunks"]), (DOI, 3))
        self.assertTrue(document["fingerprint"])

    def test_checks_the_chunk_version_named(self):
        # The windows cut the quote; the structure cutter starts a Chunk at its sentence.
        quote = "The overpotential " + "q" * 200 + " is 310 mV"
        self.write({1: filler(1030).strip() + ". " + quote + "."})
        storage = MemoryStorage(analysis=stored(finding("k", quote)))
        path = self.root / "chunking.yaml"
        path.write_text(
            """
            default: w
            versions:
              w: {cutter: window, size: 1200, overlap: 150, cleanup: false, context: false}
              s: {cutter: structure, size: 1200, overlap: 150, cleanup: false, context: false}
            """,
            encoding="utf-8",
        )
        for args, version, found in (((), "w", 0), (("--chunking", "s"), "s", 1)):
            code, stdout, _, report = self.check(
                "--renditions", "ocr", "--chunk-versions", str(path), *args, storage=storage
            )
            self.assertEqual((code, report["chunk_version"]), (0, version))
            self.assertEqual(self.row(report, kind="quote")["found_in_top"]["8"], found)
            self.assertIn(f"Chunks {version} (", stdout)
        self.assertIn("structure;revision=1;size=1200", report["chunks"])

    def test_neighbours_bring_the_chunks_beside_each_retrieved_one(self):
        # Ten Chunks on topic outrank the values. 310 mV stands right after the best one, 350 mV
        # two Chunks further, beside no other Chunk on topic.
        best, others = "overpotential " * 20, "overpotential stability " * 10
        pages = {1: best, 2: OFF_TOPIC, 3: "cost cost cost", 4: "cost cost cost: 350 mV."}
        pages |= {5: "cost cost cost"} | {n: others for n in range(6, 15)}
        self.write(pages)
        _, _, _, plain = self.check("--renditions", "ocr")
        _, stdout, _, report = self.check("--renditions", "ocr", "--option", "neighbours")

        self.assertEqual((plain["option"], report["option"]), (None, "neighbours"))
        self.assertIn("with neighbours", stdout)
        self.assertEqual(self.row(plain)["found_in_top"]["8"], 0)
        self.assertEqual(self.row(report)["found_in_top"]["8"], 1)
        ranks = {t["value"]: t["rank"] for t in report["targets"] if t["value"] in (310, 350)}
        self.assertEqual(ranks[310], 1)
        self.assertGreater(ranks[350], 8)

    def test_neighbours_use_up_the_budget(self):
        # The four best Chunks and their neighbours are 8 x 1,200 characters: the fifth on topic,
        # which holds the value, no longer fits.
        on_topic, off_topic = "overpotential " * 20, "cost cost cost"
        pages = {n: (on_topic if n % 2 else off_topic).ljust(1200, "x") for n in range(1, 9)}
        pages[9] = ("overpotential stability " * 20 + "310 mV").ljust(1200, ".")
        self.write(pages)
        _, _, _, plain = self.check("--renditions", "ocr")
        _, _, _, report = self.check("--renditions", "ocr", "--option", "neighbours")

        self.assertEqual(self.row(plain)["found_in_budget"], 1)
        row = self.row(report)
        self.assertEqual((row["found_in_top"]["8"], row["found_in_budget"]), (1, 0))

    def test_keyword_search_finds_the_terms_of_the_queries_however_they_are_written(self):
        # Closest to the queries' vectors are ten Chunks on topic. The value stands in a Chunk that
        # shares only the terms "η10" and "mA cm-2" with the queries.
        pages = {n: "overpotential stability " * 10 + "mV" for n in range(1, 11)}
        for terms in (
            "η10 and mA cm-2",
            r"$\eta_{10}$ and $\mathrm{mA~cm^{-2}}$",
            "η<sub>10</sub> and mA cm⁻²",
            "η10 and mA cm −2",
        ):
            self.write(pages | {11: f"cost cost cost {terms}: 310 mV."})
            _, _, _, plain = self.check("--renditions", "ocr")
            _, stdout, _, report = self.check("--renditions", "ocr", "--option", "keyword")

            self.assertEqual(self.row(plain)["found_in_top"]["8"], 0)
            self.assertEqual(self.row(report)["found_in_top"]["8"], 1, terms)
            self.assertIn("with keyword", stdout)

    def test_a_term_counts_the_same_in_every_spelling(self):
        # Ten other Chunks share all terms but "cm-2" with the value's, and are shorter.
        others = {n: "cost cost cost η10 mA mV" for n in range(2, 12)}

        def rank(terms):
            self.write({1: f"cost cost cost {terms}: 310 mV."} | others)
            _, _, _, report = self.check("--renditions", "ocr", "--option", "keyword")
            [target] = [t for t in report["targets"] if t["value"] == 310]
            return target["rank"]

        self.assertGreater(rank("η10 mA"), 1)
        for terms in (
            "η10 mA cm-2",
            "η10 mA cm /C02",  # a minus sign pypdf couldn't decode
            "η10 mA cm⁻²geo",
            "η10 mA/cm²",
            "pH < 3 η10 mA cm-2 pH > 1",  # no tag
        ):
            self.assertEqual(rank(terms), 1, terms)

    def test_an_unknown_chunk_version_is_refused(self):
        code, _, stderr, report = self.check("--chunking", "nope")
        self.assertEqual((code, report), (2, None))
        self.assertIn("'nope'", stderr)
        self.assertIn("window-1200-150", stderr)

    def test_an_unreachable_embedding_model_fails_without_a_report(self):
        code, _, stderr, report = self.check(
            "--renditions", "ocr", embedder=FakeEmbedder(fail=True)
        )

        self.assertEqual(code, 1)
        self.assertIn("embed server down", stderr)
        self.assertIsNone(report)

    def test_nothing_to_look_for_is_an_error(self):
        code, _, stderr, _ = self.check("--renditions", "ocr", ground_truth=None)
        self.assertEqual(code, 2)
        self.assertIn("nothing to look for", stderr)


if __name__ == "__main__":
    unittest.main()
