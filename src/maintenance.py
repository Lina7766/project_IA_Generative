"""Local work orders. Only the human approval path can issue a ticket."""

import hmac
import os
import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

from src.config import ROOT_DIR


def directory():
    path = Path(os.environ.get("MAINTIDOC_STATE_DIR", ROOT_DIR / "data" / "maintenance"))
    path.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def database():
    conn = sqlite3.connect(directory() / "workorders.sqlite3", timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS interventions
                (id TEXT PRIMARY KEY, asset TEXT NOT NULL, date TEXT NOT NULL, summary TEXT NOT NULL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS drafts
                (id TEXT PRIMARY KEY, asset TEXT NOT NULL, summary TEXT NOT NULL,
                 created TEXT DEFAULT CURRENT_TIMESTAMP, approved TEXT)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS tickets
                (id TEXT PRIMARY KEY, draft_id TEXT UNIQUE NOT NULL, approved_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
            yield conn
    finally:
        conn.close()


def init_local():
    key = directory() / "approval-key.txt"
    try:
        fd = os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="ascii") as handle:
            handle.write(secrets.token_urlsafe(32))
    except FileExistsError:
        pass
    with database() as db:
        db.executemany("INSERT OR IGNORE INTO interventions VALUES (?, ?, ?, ?)", [
            ("DEMO-001", "POMPE-DEMO", "2026-10-12", "Exemple fictif : photographie du pupitre archivée."),
            ("DEMO-002", "POMPE-DEMO", "2026-11-18", "Exemple fictif : repérage des voyants consigné ; cause non établie."),
        ])


def asset_id(asset):
    asset = asset.strip().upper()
    if not 1 <= len(asset) <= 80:
        raise ValueError("Identifiant équipement requis (80 caractères maximum).")
    return asset


def history(asset):
    with database() as db:
        return [dict(r) for r in db.execute(
            "SELECT * FROM interventions WHERE asset=? ORDER BY date DESC,id DESC LIMIT 10", (asset_id(asset),))]


def prepare(asset, summary):
    if not 1 <= len(summary.strip()) <= 4000:
        raise ValueError("Résumé requis (4 000 caractères maximum).")
    draft = {"id": uuid.uuid4().hex, "asset": asset_id(asset), "summary": summary.strip()}
    with database() as db:
        db.execute("INSERT INTO drafts(id,asset,summary) VALUES (:id,:asset,:summary)", draft)
    return draft


def pending(asset):
    with database() as db:
        return [dict(r) for r in db.execute(
            "SELECT * FROM drafts WHERE asset=? AND approved IS NULL ORDER BY rowid DESC", (asset_id(asset),))]


def issued(asset):
    with database() as db:
        return [dict(r) for r in db.execute("""
            SELECT tickets.id, tickets.approved_at, drafts.summary FROM tickets
            JOIN drafts ON drafts.id=tickets.draft_id WHERE drafts.asset=?
            ORDER BY tickets.rowid DESC LIMIT 20""", (asset_id(asset),))]


def approve(draft_id, key):
    path = directory() / "approval-key.txt"
    if not key or not path.exists() or not hmac.compare_digest(key.encode(), path.read_bytes()):
        raise PermissionError("Clé de validation incorrecte.")
    with database() as db:
        db.execute("BEGIN IMMEDIATE")
        if not db.execute("SELECT 1 FROM drafts WHERE id=?", (draft_id,)).fetchone():
            raise ValueError("Brouillon introuvable.")
        ticket = "MT-" + draft_id
        db.execute("INSERT OR IGNORE INTO tickets(id,draft_id) VALUES (?,?)", (ticket,draft_id))
        db.execute("UPDATE drafts SET approved=COALESCE(approved,CURRENT_TIMESTAMP) WHERE id=?", (draft_id,))
        return ticket


if __name__ == "__main__":
    init_local()
    print("Historique de démonstration initialisé. Clé du valideur dans", directory() / "approval-key.txt")
