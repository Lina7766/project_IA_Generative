import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from src import maintenance


class WebFlow(unittest.TestCase):
    def test_review_form(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, MAINTIDOC_STATE_DIR=tmp):
            maintenance.init_local()
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=180).run()

            def click(label):
                next(b for b in app.button if b.label == label).click().run()
                self.assertFalse(list(app.exception), [e.value for e in app.exception])

            click("Consulter les interventions")
            self.assertEqual(len(app.table[0].value), 2)
            app.text_area[0].input("Revoir la référence du voyant avec le technicien.")
            click("Préparer un brouillon")
            self.assertEqual(maintenance.issued("POMPE-DEMO"), [])
            field = next(f for f in app.text_input if f.label == "Clé du valideur")
            field.input((Path(tmp) / "approval-key.txt").read_text())
            click("Valider et créer le ticket")
            self.assertEqual(len(maintenance.issued("POMPE-DEMO")), 1)
