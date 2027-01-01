import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src import maintenance
from src.mcp_client import call


class ApprovalFlow(unittest.TestCase):
    def test_mcp_draft_and_human_approval(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, MAINTIDOC_STATE_DIR=tmp):
            maintenance.init_local()
            history = call("intervention_history", asset="pompe-demo")
            self.assertEqual([r["id"] for r in history], ["DEMO-002", "DEMO-001"])
            draft = call("prepare_ticket", asset="pompe-demo", summary="Voyant à identifier.")
            with self.assertRaises(ValueError):
                call("approve", draft_id=draft["id"])
            with self.assertRaises(PermissionError):
                maintenance.approve(draft["id"], "incorrect")
            with maintenance.database() as db:
                self.assertEqual(db.execute("SELECT count(*) FROM tickets").fetchone()[0], 0)
            key = (Path(tmp) / "approval-key.txt").read_text()
            ticket = maintenance.approve(draft["id"], key)
            self.assertEqual(maintenance.approve(draft["id"], key), ticket)
            self.assertEqual(maintenance.pending("pompe-demo"), [])
            with maintenance.database() as db:
                self.assertEqual(db.execute("SELECT count(*) FROM tickets").fetchone()[0], 1)
