"""infra.files: writing a file whole or not at all."""

import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from infra.files import write_atomically


class WriteAtomicallyTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "new" / "a file.bin"

    def test_it_writes_the_content_as_it_is_and_replaces_it(self):
        for content in (b"%PDF\r\n\x00\xff", b"", b"later\n"):
            write_atomically(self.path, content)
            self.assertEqual(self.path.read_bytes(), content)

    def test_a_failure_leaves_the_old_file_and_nothing_else(self):
        write_atomically(self.path, b"old")
        with patch("os.replace", side_effect=PermissionError), self.assertRaises(PermissionError):
            write_atomically(self.path, b"new")
        self.assertEqual(self.path.read_bytes(), b"old")
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_a_finished_write_leaves_the_next_writers_temporary_file_alone(self):
        replace = os.replace

        def replace_and_let_the_next_one_start(temporary, path):
            replace(temporary, path)
            Path(temporary).write_bytes(b"next")

        with patch("os.replace", replace_and_let_the_next_one_start):
            write_atomically(self.path, b"first")

        others = [file for file in self.path.parent.iterdir() if file != self.path]
        self.assertEqual([file.read_bytes() for file in others], [b"next"])

    @unittest.skipIf(os.name == "nt", "Windows has no such modes")
    def test_a_private_file_is_for_its_owner_only(self):
        write_atomically(self.path, b"key", private=True)
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)


if __name__ == "__main__":
    unittest.main()
