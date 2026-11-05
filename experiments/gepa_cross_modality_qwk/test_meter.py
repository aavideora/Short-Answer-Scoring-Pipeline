import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from meter import Ledger


class MeterTests(unittest.TestCase):
    def test_concurrent_reservations_and_restart(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "ledger.sqlite"
            ledger = Ledger(path)

            def try_reserve(i):
                try:
                    ledger.reserve("test", "model", str(i), 0.25, 1)
                    return True
                except RuntimeError:
                    return False

            with ThreadPoolExecutor(max_workers=8) as pool:
                self.assertEqual(sum(pool.map(try_reserve, range(20))), 4)
            with self.assertRaises(RuntimeError):
                Ledger(path).reserve("test", "model", "again", 0.25, 1)

    def test_completed_request_is_reused_at_cap(self):
        with tempfile.TemporaryDirectory() as root:
            ledger = Ledger(Path(root) / "ledger.sqlite")
            rid, _ = ledger.reserve("test", "model", "key", 1, 1)
            ledger.db.execute(
                "UPDATE calls SET state='ok', reply='2' WHERE id=?", (rid,)
            )
            self.assertEqual(ledger.reserve("eval", "model", "key", 1, 1), (None, "2"))
            self.assertEqual(
                ledger.db.execute("SELECT COUNT(*) FROM calls").fetchone()[0], 1
            )
