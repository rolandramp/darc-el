"""The History Zip: Prompt Set Versions as one file, written and read back."""

import io
import json
import tracemalloc
import unittest
import warnings
import zipfile
from typing import Any
from unittest import mock

from analysis.history_zip import (
    MAX_FILE_BYTES,
    MAX_HISTORY_ZIP_BYTES,
    HistoryZipInvalid,
    read_history_zip,
    write_history_zip,
)
from analysis.prompt_sets import PromptSetVersion, parse_prompt_set
from infra.errors import TooLarge
from vocabulary import Property


def yaml_text(prop: str = "stability", instructions: str = "Report it.") -> str:
    return f"# comment\nproperty: {prop}\ninstructions: {instructions}\n"


def version(
    prop: Property = Property.STABILITY,
    number: int = 1,
    text: str | None = None,
    created_at: str = "2026-12-20T17:27:51.485850+00:00",
    note: str | None = None,
) -> PromptSetVersion:
    text = text or yaml_text(prop.value, f"Report it, take {number}.")
    prompt_set = parse_prompt_set(text, prop)
    return PromptSetVersion(
        property=prop,
        number=number,
        text=text,
        created_at=created_at,
        note=note,
        prompt_set=prompt_set,
    )


HISTORY = [
    version(Property.OVERPOTENTIAL, 1, note="η in mV"),
    version(Property.STABILITY, 2, note="seeded from config/prompts"),
    version(Property.STABILITY, 3, created_at="2026-12-21T08:00:00+00:00"),
]


class RoundTripTest(unittest.TestCase):
    def test_reading_a_written_zip_gives_the_same_versions(self):
        self.assertEqual(read_history_zip(write_history_zip(HISTORY)), HISTORY)

    def test_texts_come_back_byte_for_byte(self):
        for text in ("\ufeff" + yaml_text(), yaml_text().replace("\n", "\r\n"), yaml_text()[:-1]):
            with self.subTest(text=text):
                [read] = read_history_zip(write_history_zip([version(text=text)]))
                self.assertEqual(read.text, text)

    def test_the_zip_is_laid_out_as_specified(self):
        with zipfile.ZipFile(io.BytesIO(write_history_zip(HISTORY))) as archive:
            self.assertEqual(
                archive.namelist(),
                [
                    "manifest.json",
                    "overpotential/v0001.yaml",
                    "stability/v0002.yaml",
                    "stability/v0003.yaml",
                ],
            )
            self.assertEqual(
                archive.read("stability/v0002.yaml").decode("utf-8"),
                "# comment\nproperty: stability\ninstructions: Report it, take 2.\n",
            )
            manifest = json.loads(archive.read("manifest.json"))
        self.assertEqual(manifest["format"], 1)
        self.assertEqual(
            manifest["versions"][1],
            {
                "property": "stability",
                "number": 2,
                "file": "stability/v0002.yaml",
                "created_at": "2026-12-20T17:27:51.485850+00:00",
                "note": "seeded from config/prompts",
            },
        )


class ReproducibleTest(unittest.TestCase):
    def test_any_order_gives_identical_bytes(self):
        self.assertEqual(write_history_zip(reversed(HISTORY)), write_history_zip(HISTORY))

    def test_the_time_of_writing_does_not_show(self):
        with mock.patch("time.time", return_value=1_000_000_000):
            earlier = write_history_zip(HISTORY)
        with mock.patch("time.time", return_value=1_700_000_000):
            self.assertEqual(write_history_zip(HISTORY), earlier)

    def test_the_operating_system_does_not_show(self):
        with mock.patch("sys.platform", "win32"):
            on_windows = write_history_zip(HISTORY)
        with mock.patch("sys.platform", "linux"):
            self.assertEqual(write_history_zip(HISTORY), on_windows)

    def test_entries_are_stored_uncompressed_and_readable_once_extracted(self):
        with zipfile.ZipFile(io.BytesIO(write_history_zip(HISTORY))) as archive:
            for info in archive.infolist():
                with self.subTest(info.filename):
                    self.assertEqual(info.compress_type, zipfile.ZIP_STORED)
                    self.assertTrue(info.external_attr >> 16 & 0o444)


def zipped(entries: dict[str, bytes | str], method: int = zipfile.ZIP_DEFLATED) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", method) as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def with_header(content: bytes, local: int, central: int, value: bytes) -> bytes:
    """The zip with a field of its first entry changed in both headers, at the offsets given."""
    changed = bytearray(content)
    for signature, offset in ((b"PK\x03\x04", local), (b"PK\x01\x02", central)):
        at = content.index(signature) + offset
        changed[at : at + len(value)] = value
    return bytes(changed)


def claiming_size(content: bytes, size: int) -> bytes:
    return with_header(content, 22, 24, size.to_bytes(4, "little"))


class SizeLimitTest(unittest.TestCase):
    def test_a_zip_over_the_limit_is_refused(self):
        with self.assertRaises(TooLarge):
            read_history_zip(b"x" * (MAX_HISTORY_ZIP_BYTES + 1))

    def test_entries_that_together_unpack_to_over_the_limit_are_refused(self):
        half = b"#" * (MAX_HISTORY_ZIP_BYTES // 2 + 1)
        with self.assertRaises(TooLarge):
            read_history_zip(zipped({"a.yaml": half, "b.yaml": half}))

    def test_a_lying_size_header_does_not_unpack_more_than_the_limit(self):
        for method in (zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA):
            bomb = zipped({"manifest.json": b" " * (5 * MAX_HISTORY_ZIP_BYTES)}, method)
            with self.subTest(method=method):
                tracemalloc.start()
                try:
                    with self.assertRaises(ValueError):
                        read_history_zip(claiming_size(bomb, 10))
                    _, peak = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
                self.assertLess(peak, MAX_HISTORY_ZIP_BYTES)

    def test_a_history_over_the_limit_is_not_written(self):
        huge = version().model_copy(update={"text": "#" * MAX_HISTORY_ZIP_BYTES})
        with self.assertRaises(TooLarge):
            write_history_zip([huge])

    def test_a_text_larger_than_an_uploaded_file_may_be_can_be_read_back(self):
        # A text saved through the API has no size cap, and must not make the export useless.
        large = [version(text=yaml_text(instructions="x" * MAX_FILE_BYTES))]
        self.assertEqual(read_history_zip(write_history_zip(large)), large)


def listed(prop: str = "stability", number: Any = 2, **changes: Any) -> dict[str, Any]:
    """One entry of a manifest's `versions`."""
    return {
        "property": prop,
        "number": number,
        "file": f"{prop}/v{number:04d}.yaml" if isinstance(number, int) else "",
        "created_at": "2026-12-20T17:27:51+00:00",
        "note": None,
    } | changes


def manifest(*versions: Any, **changes: Any) -> str:
    return json.dumps({"format": 1, "versions": list(versions)} | changes)


V2 = "stability/v0002.yaml"


class InvalidZipTest(unittest.TestCase):
    def problems(self, content: bytes) -> dict[str, str]:
        with self.assertRaises(HistoryZipInvalid) as caught:
            read_history_zip(content)
        return caught.exception.errors

    def assert_refused(self, content: bytes, expected: dict[str, str]) -> None:
        """Exactly the entries in expected are named, each with a problem matching its regex."""
        problems = self.problems(content)
        self.assertEqual(set(problems), set(expected), problems)
        for name, pattern in expected.items():
            self.assertRegex(problems[name], pattern)

    def test_a_file_that_is_not_a_zip(self):
        with self.assertRaisesRegex(ValueError, "not a zip"):
            read_history_zip(b"not a zip")

    def test_a_zip_of_a_later_zip_version(self):
        with self.assertRaisesRegex(ValueError, "not a zip"):
            read_history_zip(with_header(write_history_zip(HISTORY), 4, 6, b"\xff"))

    def test_no_manifest(self):
        self.assert_refused(zipped({V2: yaml_text()}), {"manifest.json": "missing"})

    def test_an_old_latest_only_zip_says_to_upload_its_files_one_by_one(self):
        old = zipped({"stability.yaml": yaml_text(), "overpotential.yaml": "?"})
        self.assert_refused(old, {"manifest.json": "upload its YAML files one by one"})

    def test_a_manifest_of_another_shape(self):
        cases = {
            "not JSON": ("{", "not valid JSON"),
            "not UTF-8": (b"\xff{}", "not valid JSON"),
            "nested too deep": ("[" * 100_000, "not valid JSON"),
            "not an object": ("[]", "object"),
            "no format": ('{"versions": []}', "unknown format"),
            "a later format": (manifest(format=2), "unknown format 2"),
            "format not a number": (manifest(format=True), "unknown format True"),
            "no versions": ('{"format": 1}', "versions"),
            "versions not a list": (manifest(versions={}), "versions"),
        }
        for name, (text, pattern) in cases.items():
            with self.subTest(name):
                self.assert_refused(zipped({"manifest.json": text}), {"manifest.json": pattern})

    def test_a_text_with_very_many_problems_gives_a_short_message(self):
        text = "property: stability\ninstructions: Report it.\nexamples: [" + "{}," * 5000 + "]\n"
        content = zipped({"manifest.json": manifest(listed()), V2: text})

        [(name, problem)] = self.problems(content).items()

        self.assertEqual(name, V2)
        self.assertIn("examples.0.text: Field required", problem)
        self.assertRegex(problem, r"and \d+ more")
        self.assertLess(len(problem), 5000)

    def test_a_text_with_far_too_many_values_is_refused_before_they_are_built(self):
        many = yaml_text() + "examples: [" + "{}," * 400_000 + "]\n"
        # 300 times 300 times 300 values, in a few KB.
        repeated = yaml_text() + (
            f"a: &a [{'{},' * 300}]\nb: &b [{'*a,' * 300}]\nexamples: [{'*b,' * 300}]\n"
        )
        # A string of 100 KB, 400 times: directly, and inside a list.
        long = f"a: &a {'x' * 100_000}\n"
        string = yaml_text() + long + f"b: [{'*a,' * 400}]\n"
        nested = yaml_text() + long + f"b: &b [*a]\nc: [{'*b,' * 400}]\n"
        cases = {
            "many": many,
            "repeated by aliases": repeated,
            "a long string repeated": string,
            "a long string repeated in a list": nested,
        }
        for name, text in cases.items():
            with self.subTest(name):
                content = zipped({"manifest.json": manifest(listed()), V2: text})
                tracemalloc.start()
                try:
                    self.assert_refused(content, {V2: "too many values"})
                    _, peak = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
                self.assertLess(peak, 50 * 1024 * 1024)

    def test_after_a_lot_of_invalid_text_the_other_files_are_named_but_not_checked(self):
        # Refusing a text can take long, so a zip full of invalid ones would take minutes.
        broken = "#" * 600_000 + "\nproperty: ["
        names = [f"stability/v000{number}.yaml" for number in (1, 2, 3)]
        content = zipped(
            {"manifest.json": manifest(*(listed(number=number) for number in (1, 2, 3)))}
            | dict.fromkeys(names, broken)
        )
        self.assert_refused(
            content,
            {names[0]: "not valid YAML", names[1]: "not valid YAML", names[2]: "^not checked"},
        )

    def test_a_manifest_listing_far_more_versions_than_files_gives_a_short_message(self):
        content = zipped({"manifest.json": manifest(*[{}] * 5000), V2: yaml_text()})

        [(name, problem)] = self.problems(content).items()

        self.assertEqual(name, "manifest.json")
        self.assertRegex(problem, "lists 5000 versions, but the zip holds 1 file")
        self.assertLess(len(problem), 1000)

    def test_an_invalid_field_of_a_version(self):
        cases = {
            "unknown Property": (listed(property="colour"), "property"),
            "number below 1": (listed(number=0, file=V2), "number"),
            "number as text": (listed(number="2", file=V2), "number"),
            "number as a boolean": (listed(number=True, file=V2), "number"),
            "number too large to store": (listed(number=2**31, file=V2), "number"),
            "a date only": (listed(created_at="2026-12-20"), "created_at.*ISO"),
            "no offset": (listed(created_at="2026-12-20T17:27:51"), "created_at.*ISO"),
            "another character before the time": (
                listed(created_at="2026-12-20\ud80017:27:51+00:00"),
                "created_at.*ISO",
            ),
            "not a time": (listed(created_at="yesterday"), "created_at.*ISO"),
            "time missing": ({k: v for k, v in listed().items() if k != "created_at"}, "created_"),
            "note not text": (listed(note=3), "note"),
            "note that is not Unicode": (listed(note="\ud800"), "note"),
        }
        for name, (entry, pattern) in cases.items():
            with self.subTest(name):
                content = zipped({"manifest.json": manifest(entry), V2: yaml_text()})
                self.assert_refused(content, {"manifest.json": pattern})

    def test_a_file_name_that_is_not_unicode(self):
        content = zipped({"manifest.json": manifest(listed(file="\ud800"))})
        self.assert_refused(content, {"manifest.json": "file"})

    def test_a_version_that_is_not_an_object(self):
        content = zipped({"manifest.json": manifest("stability")})
        self.assert_refused(content, {"manifest.json": "entry 1"})

    def test_a_listed_file_that_is_missing_and_one_that_is_not_listed(self):
        content = zipped({"manifest.json": manifest(listed()), "README.md": "hello"})
        self.assert_refused(content, {V2: "not in the zip", "README.md": "not listed"})

    def test_a_property_and_number_listed_twice(self):
        content = zipped(
            {
                "manifest.json": manifest(listed(), listed(file="other.yaml")),
                V2: yaml_text(),
                "other.yaml": yaml_text(),
            }
        )
        self.assert_refused(content, {"manifest.json": "stability.*version 2.*more than once"})

    def test_a_file_listed_for_two_versions(self):
        content = zipped(
            {"manifest.json": manifest(listed(), listed(number=3, file=V2)), V2: yaml_text()}
        )
        self.assert_refused(content, {V2: "listed more than once"})

    def test_a_missing_number_is_named_unless_an_invalid_entry_may_be_it(self):
        typo = {"property": "stabilty"}
        cases = {
            "invalid number": ([{}, {"number": "2"}, {}], None),
            "two invalid numbers": ([{}, {"number": "2"}, {"number": "3"}, {}], None),
            "more missing than invalid": ([{}, {"number": "2"}, {"number": 9}], "versions 2 to 8"),
            "invalid Property": ([{}, typo, {}], None),
            "invalid Property elsewhere": ([{}, {"number": 4}, typo], "version 2 is missing"),
            "invalid Property beyond the last": (
                [{}, {"number": 3}, typo | {"number": 9}],
                "version 2 is missing",
            ),
            "invalid number of another Property": (
                [{}, {"number": 3}, {"property": "overpotential", "number": "2"}],
                "version 2 is missing",
            ),
            "invalid Property and number": ([{}, typo | {"number": "2"}, {}], None),
        }
        for name, (changes, pattern) in cases.items():
            with self.subTest(name):
                files = [f"{n}.yaml" for n in range(1, len(changes) + 1)]
                entries = [
                    listed(number=n) | {"file": file} | change
                    for n, (file, change) in enumerate(zip(files, changes), start=1)
                ]
                content: dict[str, bytes | str] = {"manifest.json": manifest(*entries)}
                content |= dict.fromkeys(files, yaml_text())
                problem = self.problems(zipped(content))["manifest.json"]
                if pattern:
                    self.assertRegex(problem, pattern)
                else:
                    self.assertNotIn("missing", problem)

    def test_a_folder_entry_that_holds_data(self):
        content = zipped({"manifest.json": manifest(listed()), V2: yaml_text(), "extra/": "data"})
        self.assert_refused(content, {"extra/": "not listed"})

    def test_an_entry_that_is_twice_in_the_zip(self):
        buffer = io.BytesIO(zipped({"manifest.json": manifest(listed()), V2: yaml_text()}))
        with zipfile.ZipFile(buffer, "a") as archive, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            archive.writestr(V2, yaml_text(instructions="Another text."))
        self.assert_refused(buffer.getvalue(), {V2: "more than once"})

    def test_numbers_missing_in_the_sequence(self):
        numbers = (2, 4, 1_000_000_000)
        content = zipped(
            {"manifest.json": manifest(*(listed(number=n) for n in numbers))}
            | {f"stability/v{n:04d}.yaml": yaml_text() for n in numbers}
        )
        self.assert_refused(
            content, {"manifest.json": "version 3 is missing.*versions 5 to 999999999 are missing"}
        )

    def test_a_text_that_is_not_a_prompt_set_for_its_property(self):
        cases = {
            "another Property": (yaml_text("overpotential"), "declares property overpotential"),
            "no instructions": ("property: stability\n", "instructions"),
            "not YAML": ("property: [", "not valid YAML"),
            "nested too deep": ("[" * 100_000, "not valid YAML"),
            "a value that does not fit its tag": ("property: !!bool x", "not valid YAML"),
            "not UTF-8": (b"\xff", "not UTF-8"),
            "an escape that is not Unicode": (
                yaml_text() + 'retrieval_queries: ["\\ud800"]\n',
                "surrogate",
            ),
        }
        for name, (text, pattern) in cases.items():
            with self.subTest(name):
                content = zipped({"manifest.json": manifest(listed()), V2: text})
                self.assert_refused(content, {V2: pattern})

    def test_a_damaged_entry(self):
        content = write_history_zip([version(number=2)])
        damaged = content.replace(b"take 2", b"take 3")
        self.assert_refused(damaged, {V2: "cannot be read"})

    def test_a_damaged_compressed_entry(self):
        content = zipped({"manifest.json": manifest()})
        start = content.index(b"manifest.json") + len("manifest.json")
        damaged = content[:start] + b"\xff" + content[start + 1 :]
        self.assert_refused(damaged, {"manifest.json": "cannot be read"})

    def test_an_entry_that_runs_past_the_end_of_the_zip(self):
        content = zipped({"manifest.json": manifest()}, zipfile.ZIP_STORED)
        start = content.index(b"PK\x01\x02")
        end = content.index(b"PK\x05\x06")
        record = bytearray(content[start:end])
        record[20:28] = (100_000).to_bytes(4, "little") * 2  # packed and unpacked size
        # Listed twice, or zipfile notices the overlap with what follows and says so itself.
        tail = bytearray(content[end:])
        tail[8:12] = (2).to_bytes(2, "little") * 2
        tail[12:16] = (2 * len(record)).to_bytes(4, "little")
        damaged = content[:start] + bytes(record) * 2 + bytes(tail)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assert_refused(
                damaged, {"manifest.json": "cannot be read: .*cut off.*more than once"}
            )

    def test_an_entry_said_to_start_beyond_any_file(self):
        content = zipped({"manifest.json": manifest()})
        start = content.index(b"PK\x01\x02")
        end = content.index(b"PK\x05\x06")
        # A ZIP64 extra field holds the offset when the ordinary field is all ones.
        extra = b"\x01\x00\x08\x00" + (2**63).to_bytes(8, "little")
        record = bytearray(content[start:end] + extra)
        record[30:32] = len(extra).to_bytes(2, "little")
        record[42:46] = b"\xff" * 4
        tail = bytearray(content[end:])
        tail[12:16] = len(record).to_bytes(4, "little")
        damaged = content[:start] + bytes(record) + bytes(tail)
        self.assert_refused(damaged, {"manifest.json": "cannot be read"})

    def test_a_zip_without_its_first_bytes(self):
        self.assert_refused(
            zipped({"manifest.json": manifest()})[10:], {"manifest.json": "cannot be read"}
        )

    def test_an_encrypted_entry(self):
        content = with_header(zipped({"manifest.json": manifest()}), 6, 8, b"\x01")
        self.assert_refused(content, {"manifest.json": "cannot be read.*encrypted"})

    def test_every_problem_is_named(self):
        content = zipped(
            {
                "manifest.json": manifest(
                    listed(created_at="yesterday", note=3),
                    listed(number=4),
                    listed("overpotential", 1),
                    listed(property="colour", file="colour.yaml"),
                ),
                V2: "property: [",
                "stability/v0004.yaml": yaml_text("overpotential"),
                "colour.yaml": "- a list",
                "README.md": "hello",
            }
        )
        self.assert_refused(
            content,
            {
                "manifest.json": "(?s)created_at.*note.*property.*version 3 is missing",
                V2: "not valid YAML",
                "stability/v0004.yaml": "declares property overpotential",
                "overpotential/v0001.yaml": "not in the zip",
                "colour.yaml": "mapping",
                "README.md": "not listed",
            },
        )


class ValidZipTest(unittest.TestCase):
    def test_folder_entries_are_ignored(self):
        # Many tools add them when an extracted history is zipped again.
        content = zipped({"manifest.json": manifest(listed()), "stability/": "", V2: yaml_text()})
        self.assertEqual([read.number for read in read_history_zip(content)], [2])

    def test_versions_come_in_property_then_number_order_whatever_the_manifest_order(self):
        content = zipped(
            {
                "manifest.json": manifest(
                    listed(number=3), listed(number=2), listed("overpotential", 7)
                ),
                V2: yaml_text(),
                "stability/v0003.yaml": yaml_text(),
                "overpotential/v0007.yaml": yaml_text("overpotential"),
            }
        )
        self.assertEqual(
            [(read.property.value, read.number) for read in read_history_zip(content)],
            [("overpotential", 7), ("stability", 2), ("stability", 3)],
        )


if __name__ == "__main__":
    unittest.main()
