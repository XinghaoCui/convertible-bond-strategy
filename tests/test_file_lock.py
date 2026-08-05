from __future__ import annotations

import multiprocessing
import tempfile
import unittest
from pathlib import Path

from src.data.file_lock import exclusive_artifact_lock


def _hold_lock(
    target: str,
    ready: multiprocessing.synchronize.Event,
    release: multiprocessing.synchronize.Event,
) -> None:
    with exclusive_artifact_lock(Path(target)):
        ready.set()
        release.wait(timeout=10)


class ExclusiveArtifactLockTest(unittest.TestCase):
    def test_second_writer_fails_and_lock_is_released(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "artifact.csv"
            with exclusive_artifact_lock(target):
                with self.assertRaisesRegex(
                    RuntimeError,
                    "already being updated",
                ):
                    with exclusive_artifact_lock(target):
                        pass

            with exclusive_artifact_lock(target):
                pass
            self.assertTrue(target.with_suffix(".csv.lock").exists())

    def test_separate_process_cannot_enter_while_lock_is_held(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "artifact.csv"
            context = multiprocessing.get_context("spawn")
            ready = context.Event()
            release = context.Event()
            process = context.Process(
                target=_hold_lock,
                args=(str(target), ready, release),
            )
            process.start()
            try:
                self.assertTrue(ready.wait(timeout=10))
                with self.assertRaisesRegex(
                    RuntimeError,
                    "already being updated",
                ):
                    with exclusive_artifact_lock(target):
                        pass
            finally:
                release.set()
                process.join(timeout=10)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5)
            self.assertEqual(process.exitcode, 0)
            with exclusive_artifact_lock(target):
                pass


if __name__ == "__main__":
    unittest.main()
