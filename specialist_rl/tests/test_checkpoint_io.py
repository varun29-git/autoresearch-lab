from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from specialist_rl.checkpoint_io import CheckpointSpaceError, protected_save


class CheckpointSafetyTests(unittest.TestCase):
    def test_shared_lock_serializes_writers_and_prunes_before_next_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entered, release, second_entered = threading.Event(), threading.Event(), threading.Event()
            errors = []
            old = root / "a" / "ckpt-000001.pt"
            old.parent.mkdir()
            old.touch()

            def first_writer(path, payload):
                entered.set()
                if not release.wait(5):
                    raise RuntimeError("test writer timed out")
                path.touch()

            def second_writer(path, payload):
                second_entered.set()
                self.assertFalse(old.exists())
                path.touch()

            def run(writer, path):
                try:
                    protected_save(writer, path, {}, lock_path=root / "shared.lock", reserve_bytes=0, buffer_bytes=0)
                except Exception as error:
                    errors.append(error)

            first = threading.Thread(target=run, args=(first_writer, old.with_name("ckpt-000002.pt")))
            second = threading.Thread(target=run, args=(second_writer, root / "b" / "ckpt-000001.pt"))
            first.start()
            self.assertTrue(entered.wait(5))
            second.start()
            try:
                self.assertFalse(second_entered.wait(.05))
            finally:
                release.set()
                first.join(5)
                second.join(5)
            self.assertFalse(errors, errors)
            self.assertTrue(second_entered.is_set())

    def test_low_space_retains_previous_checkpoint_without_calling_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / "ckpt-000001.pt"
            old.write_bytes(b"previous")
            writer = mock.Mock()
            with mock.patch("specialist_rl.checkpoint_io.shutil.disk_usage", return_value=mock.Mock(free=100)):
                with self.assertRaises(CheckpointSpaceError):
                    protected_save(writer, root / "ckpt-000002.pt", {}, reserve_bytes=100, buffer_bytes=0)
            writer.assert_not_called()
            self.assertEqual(old.read_bytes(), b"previous")

    def test_success_prunes_only_older_resume_points_after_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / "ckpt-000001.pt"
            old.write_bytes(b"previous")
            best = root / "model-best.pt"
            best.write_bytes(b"best")
            target = root / "ckpt-000002.pt"

            def writer(path, payload):
                self.assertTrue(old.exists())
                path.write_bytes(b"new")

            protected_save(writer, target, {}, reserve_bytes=0, buffer_bytes=0)
            self.assertFalse(old.exists())
            self.assertEqual(target.read_bytes(), b"new")
            self.assertEqual(best.read_bytes(), b"best")

    def test_failed_write_preserves_old_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / "ckpt-000001.pt"
            old.touch()
            with self.assertRaisesRegex(RuntimeError, "write failed"):
                protected_save(mock.Mock(side_effect=RuntimeError("write failed")),
                               root / "ckpt-000002.pt", {}, reserve_bytes=0, buffer_bytes=0)
            self.assertTrue(old.exists())


if __name__ == "__main__":
    unittest.main()
