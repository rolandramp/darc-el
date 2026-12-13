import threading
import unittest

from api.background_jobs import BackgroundJobs, JobBusy, NotRunning


class BackgroundJobsTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.jobs = BackgroundJobs()

    async def test_finished_job_reports_the_fields_its_work_returned(self):
        with self.jobs.reserve("indexing") as slot:
            task = slot.start(
                lambda job: {"summary": {"indexed": 2}, "message": "2 indexed."},
                fields={"rendition": "ocr"},
                message="Indexing started.",
            )
        self.assertEqual(self.jobs.status("indexing")["state"], "running")
        await task

        status = self.jobs.status("indexing")
        self.assertEqual(status["state"], "completed")
        self.assertEqual(status["rendition"], "ocr")
        self.assertEqual(status["summary"], {"indexed": 2})
        self.assertEqual(status["message"], "2 indexed.")
        self.assertIsNotNone(status["finished_at"])
        self.assertIsNone(status["current"])

    async def test_work_that_raises_leaves_a_failed_job(self):
        def work(job):
            raise RuntimeError("embedder down")

        with self.jobs.reserve("indexing") as slot:
            task = slot.start(work, fields={}, message="Indexing started.")
        await task

        status = self.jobs.status("indexing")
        self.assertEqual(status["state"], "failed")
        self.assertEqual(status["message"], "Indexing failed: embedder down")
        self.assertIsNotNone(status["finished_at"])

    async def test_a_job_being_set_up_blocks_every_other_job(self):
        with self.jobs.reserve("analysis"):
            with self.assertRaises(JobBusy) as busy:
                self.jobs.reserve("pipeline")
        self.assertEqual(str(busy.exception), "An Analysis Run is running")

    async def test_failed_setup_frees_the_slot(self):
        with self.assertRaises(ValueError):
            with self.jobs.reserve("analysis"):
                raise ValueError("no Documents")
        with self.jobs.reserve("pipeline"):
            pass

    async def test_running_job_blocks_until_it_finishes(self):
        release = threading.Event()
        with self.jobs.reserve("extraction") as slot:
            task = slot.start(lambda job: release.wait(5) and {}, fields={}, message="")
        with self.assertRaises(JobBusy) as busy:
            self.jobs.reserve("indexing")
        self.assertEqual(str(busy.exception), "Text Extraction is running")

        release.set()
        await task
        with self.jobs.reserve("indexing"):
            pass

    async def test_progress_keeps_the_newest_twenty_outcomes_first(self):
        def work(job):
            for n in range(1, 26):
                job.progress({"n": n}, done=n, total=25, current=f"doc-{n}")
            return {}

        with self.jobs.reserve("indexing") as slot:
            task = slot.start(work, fields={}, message="")
        await task

        status = self.jobs.status("indexing")
        self.assertEqual([o["n"] for o in status["recent"]], list(range(25, 5, -1)))
        self.assertEqual((status["done"], status["total"]), (25, 25))

    async def test_cancel_sets_the_flag_the_work_reads(self):
        seen = []

        def work(job):
            while not job.cancelled():
                pass
            seen.append(True)
            return {"state": "cancelled"}

        with self.jobs.reserve("analysis") as slot:
            task = slot.start(work, fields={}, message="")
        self.jobs.cancel("analysis")
        await task
        self.assertEqual(seen, [True])
        self.assertEqual(self.jobs.status("analysis")["state"], "cancelled")

    async def test_cancel_without_a_running_job_raises(self):
        with self.assertRaises(NotRunning):
            self.jobs.cancel("pipeline")

    async def test_cleanup_runs_after_success_and_failure(self):
        closed = []
        for work in (lambda job: {}, lambda job: 1 / 0):
            with self.jobs.reserve("indexing") as slot:
                task = slot.start(
                    work, fields={}, message="", cleanup=[lambda: closed.append(True)]
                )
            await task
        self.assertEqual(closed, [True, True])

    async def test_a_failing_cleanup_does_not_skip_the_next_one(self):
        closed = []

        def broken():
            raise OSError("socket gone")

        with self.jobs.reserve("analysis") as slot:
            task = slot.start(
                lambda job: {}, fields={}, message="", cleanup=[broken, lambda: closed.append(1)]
            )
        await task
        self.assertEqual(closed, [1])
        self.assertEqual(self.jobs.status("analysis")["state"], "completed")

    def test_status_of_a_job_never_started_is_idle(self):
        status = self.jobs.status("pipeline")
        self.assertEqual(status["state"], "idle")
        self.assertEqual(status["message"], "No pipeline has been started yet.")


if __name__ == "__main__":
    unittest.main()
