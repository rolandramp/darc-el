import asyncio
import io
import threading
import unittest
from unittest.mock import patch

from infra.background_operations import (
    BackgroundOperations,
    Launch,
    NotRunning,
    OperationBusy,
    PrintingOperation,
)


class KeepOutTest(unittest.TestCase):
    def test_keeping_operations_out_and_starting_one_cannot_both_succeed(self):
        """An operation that is asked for between the check and the taking has to wait for both."""
        operations = BackgroundOperations()
        outcome = []

        def start():
            try:
                with operations.reserve("analysis"):
                    outcome.append("started")
            except OperationBusy:
                outcome.append("refused")

        starting = threading.Thread(target=start)
        check = operations.busy

        def slow_check():
            found = check()
            if threading.current_thread() is not starting:
                starting.start()
                starting.join(0.2)  # long enough to get in between, if nothing holds it back
            return found

        with patch.object(operations, "busy", slow_check), operations.keep_out("A save"):
            starting.join(5)
        self.assertEqual(outcome, ["refused"])


class BackgroundOperationsTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.operations = BackgroundOperations()

    async def test_finished_job_reports_the_fields_its_work_returned(self):
        with self.operations.reserve("indexing") as slot:
            task = slot.start(
                lambda operation: {"summary": {"indexed": 2}, "message": "2 indexed."},
                fields={"rendition": "ocr"},
                message="Indexing started.",
            )
        self.assertEqual(self.operations.status("indexing")["state"], "running")
        await task

        status = self.operations.status("indexing")
        self.assertEqual(status["state"], "completed")
        self.assertEqual(status["rendition"], "ocr")
        self.assertEqual(status["summary"], {"indexed": 2})
        self.assertEqual(status["message"], "2 indexed.")
        self.assertIsNotNone(status["finished_at"])
        self.assertIsNone(status["current"])

    async def test_each_operation_has_its_own_id_which_its_work_sees(self):
        seen = []
        for _ in range(2):
            with self.operations.reserve("extraction") as slot:
                task = slot.start(
                    lambda operation: seen.append(operation.id) or {},
                    fields={},
                    message="Extraction started.",
                )
            await task
            self.assertEqual(self.operations.status("extraction")["operation_id"], seen[-1])
        self.assertNotEqual(seen[0], seen[1])

    async def test_work_that_raises_leaves_a_failed_job(self):
        def work(operation):
            raise RuntimeError("embedder down")

        with self.operations.reserve("indexing") as slot:
            task = slot.start(work, fields={}, message="Indexing started.")
        await task

        status = self.operations.status("indexing")
        self.assertEqual(status["state"], "failed")
        self.assertEqual(status["message"], "Indexing failed: embedder down")
        self.assertIsNotNone(status["finished_at"])

    async def test_a_job_being_set_up_blocks_every_other_job(self):
        with self.operations.reserve("analysis"):
            with self.assertRaises(OperationBusy) as busy:
                self.operations.reserve("pipeline")
        self.assertEqual(str(busy.exception), "An Analysis Run is running")

    async def test_failed_setup_frees_the_slot(self):
        with self.assertRaises(ValueError):
            with self.operations.reserve("analysis"):
                raise ValueError("no Documents")
        with self.operations.reserve("pipeline"):
            pass

    async def test_running_job_blocks_until_it_finishes(self):
        release = threading.Event()

        def work(operation):
            release.wait(5)
            return {}

        with self.operations.reserve("extraction") as slot:
            task = slot.start(work, fields={}, message="")
        with self.assertRaises(OperationBusy) as busy:
            self.operations.reserve("indexing")
        self.assertEqual(str(busy.exception), "Text Extraction is running")

        release.set()
        await task
        with self.operations.reserve("indexing"):
            pass

    async def test_progress_keeps_the_newest_twenty_outcomes_first(self):
        def work(operation):
            for n in range(1, 26):
                operation.progress({"n": n}, done=n, total=25, current=f"doc-{n}")
            return {}

        with self.operations.reserve("indexing") as slot:
            task = slot.start(work, fields={}, message="")
        await task

        status = self.operations.status("indexing")
        self.assertEqual([o["n"] for o in status["recent"]], list(range(25, 5, -1)))
        self.assertEqual((status["done"], status["total"]), (25, 25))

    async def test_cancel_sets_the_flag_the_work_reads(self):
        seen = []

        def work(operation):
            while not operation.cancelled():
                pass
            seen.append(True)
            return {"state": "cancelled"}

        with self.operations.reserve("analysis") as slot:
            task = slot.start(work, fields={}, message="")
        self.operations.cancel("analysis")
        await task
        self.assertEqual(seen, [True])
        self.assertEqual(self.operations.status("analysis")["state"], "cancelled")

    async def test_cancel_without_a_running_job_raises(self):
        with self.assertRaises(NotRunning):
            self.operations.cancel("pipeline")

    async def test_cleanup_runs_after_success_and_failure(self):
        closed = []

        def failing(operation):
            return {"never": 1 / 0}

        for work in (lambda operation: {}, failing):
            with self.operations.reserve("indexing") as slot:
                task = slot.start(
                    work, fields={}, message="", cleanup=[lambda: closed.append(True)]
                )
            await task
        self.assertEqual(closed, [True, True])

    async def test_a_failing_cleanup_does_not_skip_the_next_one(self):
        closed = []

        def broken():
            raise OSError("socket gone")

        with self.operations.reserve("analysis") as slot:
            task = slot.start(
                lambda operation: {},
                fields={},
                message="",
                cleanup=[broken, lambda: closed.append(1)],
            )
        await task
        self.assertEqual(closed, [1])
        self.assertEqual(self.operations.status("analysis")["state"], "completed")

    def test_status_of_a_job_never_started_is_idle(self):
        status = self.operations.status("pipeline")
        self.assertEqual(status["state"], "idle")
        self.assertEqual(status["message"], "No pipeline has been started yet.")


class Resources:
    """What a launch opens for its operation, like a Workspace: it records being closed."""

    def __init__(self):
        self.closed = 0

    def close(self):
        self.closed += 1


class LaunchTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.operations = BackgroundOperations()
        self.resources = []

    async def finished(self, kind):
        for _ in range(500):
            if not self.operations.running(kind):
                return
            await asyncio.sleep(0.01)
        raise AssertionError(f"{kind} never finished")

    def open(self):
        resources = Resources()
        self.resources.append(resources)
        return resources

    async def test_failed_setup_closes_what_it_opened_and_frees_the_slot(self):
        def setup(resources):
            raise ValueError("no Documents")

        with self.assertRaises(ValueError):
            await self.operations.launch("analysis", self.open, setup)

        self.assertEqual([r.closed for r in self.resources], [1])
        self.assertIsNone(self.operations.busy())
        self.assertEqual(self.operations.status("analysis")["state"], "idle")

    async def test_busy_slot_opens_nothing(self):
        self.operations.status("extraction")["state"] = "running"
        with self.assertRaises(OperationBusy):
            await self.operations.launch(
                "indexing",
                self.open,
                lambda r: self.fail("set up while another operation runs"),
            )
        self.assertEqual(self.resources, [])

    async def test_started_work_uses_the_resources_and_closes_them_when_it_ends(self):
        release = threading.Event()
        seen = []

        def setup(resources):
            def work(operation):
                seen.append(resources.closed)
                release.wait(5)
                return {"message": "1 indexed."}

            return Launch(
                work,
                fields={"rendition": "ocr"},
                message="Indexing started.",
                reply={"status": "started"},
            )

        reply = await self.operations.launch("indexing", self.open, setup)

        self.assertEqual(reply, {"status": "started"})
        status = self.operations.status("indexing")
        self.assertEqual((status["state"], status["rendition"]), ("running", "ocr"))
        self.assertEqual(status["message"], "Indexing started.")
        release.set()
        await self.finished("indexing")
        self.assertEqual(seen, [0])
        self.assertEqual(self.resources[0].closed, 1)
        self.assertEqual(self.operations.status("indexing")["message"], "1 indexed.")


class PrintingOperationTest(unittest.TestCase):
    def test_each_progress_item_is_printed_as_one_line(self):
        out = io.StringIO()
        operation = PrintingOperation(lambda outcome: f"{outcome['status']} {outcome['doi']}", out)

        operation.progress({"status": "written", "doi": "a"}, done=1, total=2, current="a")
        operation.progress({"status": "failed", "doi": "b"}, done=2, total=None, current="b")

        self.assertEqual(out.getvalue(), "[1/2] written a\n[2/?] failed b\n")
        self.assertEqual(operation.status["done"], 2)

    def test_updates_are_kept_but_not_printed(self):
        out = io.StringIO()
        operation = PrintingOperation(str, out)
        operation.update(rendition="ocr")
        self.assertEqual(operation.status["rendition"], "ocr")
        self.assertEqual(out.getvalue(), "")

    def test_announced_events_are_printed_when_described(self):
        out = io.StringIO()
        operation = PrintingOperation(
            str, out, describe_event=lambda e: f"== {e['name']}" if e["kind"] == "stage" else None
        )
        operation.announce({"kind": "stage", "name": "extraction"})
        operation.announce({"kind": "other"})
        PrintingOperation(str, out).announce({"kind": "stage", "name": "indexing"})
        self.assertEqual(out.getvalue(), "== extraction\n")


if __name__ == "__main__":
    unittest.main()
