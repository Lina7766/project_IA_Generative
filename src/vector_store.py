from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np


class VectorStore:
    def __init__(self, pg_config: dict[str, Any] | None = None, fallback_path: Path | None = None):
        self.pg_config = pg_config
        self.fallback_path = fallback_path
        self.pg_available = False
        self.mode = "memory"
        self._fallback: dict[str, list[dict[str, Any]]] = {"text": [], "table": [], "image": []}

        if fallback_path and fallback_path.exists():
            try:
                with fallback_path.open("rb") as handle:
                    self._fallback = pickle.load(handle)
                self.mode = "fallback"
            except Exception:
                pass

    def connect(self) -> bool:
        if not self.pg_config:
            return False
        try:
            import psycopg
            with psycopg.connect(**self.pg_config, autocommit=True) as conn:
                conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS maintidoc_chunks (
                        id TEXT PRIMARY KEY,
                        source TEXT,
                        page INTEGER,
                        kind TEXT,
                        content TEXT,
                        embedding vector(384),
                        metadata JSONB
                    )
                """)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS maintidoc_images (
                        id TEXT PRIMARY KEY,
                        source TEXT,
                        page INTEGER,
                        image_path TEXT,
                        description TEXT,
                        embedding vector(512),
                        metadata JSONB
                    )
                """)
            self.pg_available = True
            self.mode = "postgres"
            return True
        except Exception:
            self.pg_available = False
            self.mode = "fallback"
            return False

    def clear_document(self, source: str) -> None:
        if self.pg_available:
            import psycopg
            with psycopg.connect(**self.pg_config, autocommit=True) as conn:
                conn.execute("DELETE FROM maintidoc_chunks WHERE source = %s", (source,))
                conn.execute("DELETE FROM maintidoc_images WHERE source = %s", (source,))
        self._fallback = {
            kind: [item for item in items if item["metadata"].get("source") != source]
            for kind, items in self._fallback.items()
        }

    def has_document(self, source: str) -> bool:
        if self.pg_available:
            import psycopg
            with psycopg.connect(**self.pg_config) as conn:
                return conn.execute(
                    "SELECT EXISTS (SELECT 1 FROM maintidoc_chunks WHERE source = %s)",
                    (source,),
                ).fetchone()[0]
        return any(
            item["metadata"]["source"] == source
            for kind in ("text", "table", "caption")
            for item in self._fallback.get(kind, [])
        )

    def add_chunks(self, chunks: list[dict[str, Any]], embeddings: np.ndarray) -> None:
        if self.pg_available:
            import psycopg
            with psycopg.connect(**self.pg_config, autocommit=True) as conn:
                for chunk, embedding in zip(chunks, embeddings):
                    vector = "[" + ",".join(str(float(v)) for v in embedding) + "]"
                    conn.execute(
                        """
                        INSERT INTO maintidoc_chunks
                            (id, source, page, kind, content, embedding, metadata)
                        VALUES (%s,%s,%s,%s,%s,%s::vector,%s)
                        ON CONFLICT (id) DO UPDATE SET
                            source=EXCLUDED.source,
                            page=EXCLUDED.page,
                            kind=EXCLUDED.kind,
                            content=EXCLUDED.content,
                            embedding=EXCLUDED.embedding,
                            metadata=EXCLUDED.metadata
                        """,
                        (
                            chunk["chunk_id"],
                            chunk["source"],
                            chunk["page"],
                            chunk["kind"],
                            chunk["content"],
                            vector,
                            json.dumps(chunk),
                        ),
                    )
        for chunk, embedding in zip(chunks, embeddings):
            self._fallback.setdefault(chunk["kind"], []).append({
                "metadata": chunk,
                "content": chunk["content"],
                "embedding": embedding.astype(np.float32),
            })
        self._save_fallback()

    def add_image(
        self,
        image: dict[str, Any],
        clip_embedding: np.ndarray,
        caption: str,
    ) -> None:
        if self.pg_available:
            import psycopg
            vector = "[" + ",".join(str(float(v)) for v in clip_embedding) + "]"
            with psycopg.connect(**self.pg_config, autocommit=True) as conn:
                conn.execute(
                    """
                    INSERT INTO maintidoc_images
                        (id, source, page, image_path, description, embedding, metadata)
                    VALUES (%s,%s,%s,%s,%s,%s::vector,%s)
                    ON CONFLICT (id) DO UPDATE SET
                        source=EXCLUDED.source,
                        page=EXCLUDED.page,
                        image_path=EXCLUDED.image_path,
                        description=EXCLUDED.description,
                        embedding=EXCLUDED.embedding,
                        metadata=EXCLUDED.metadata
                    """,
                    (
                        image["chunk_id"],
                        image["source"],
                        image["page"],
                        image["image_path"],
                        caption,
                        vector,
                        json.dumps({**image, "description": caption}),
                    ),
                )
        self._fallback["image"].append({
            "metadata": {**image, "description": caption},
            "content": caption,
            "embedding": clip_embedding.astype(np.float32),
        })
        self._save_fallback()

    def search_text(
        self, query_embedding: np.ndarray, k: int = 6, source: str | None = None,
    ) -> list[dict[str, Any]]:
        if self.pg_available:
            import psycopg
            vector = "[" + ",".join(str(float(v)) for v in query_embedding) + "]"
            with psycopg.connect(**self.pg_config) as conn:
                rows = conn.execute(
                    """
                    SELECT id, source, page, kind, content, metadata,
                           1 - (embedding <=> %s::vector) AS score
                    FROM maintidoc_chunks
                    WHERE (%s::text IS NULL OR source = %s)
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (vector, source, source, vector, k),
                ).fetchall()
                return [
                    {
                        "chunk_id": row[0],
                        "source": row[1],
                        "page": row[2],
                        "kind": row[3],
                        "content": row[4],
                        "metadata": row[5],
                        "score": float(row[6]),
                    }
                    for row in rows
                ]
        return self._fallback_search(query_embedding, ["text", "table", "caption"], k, source)

    def search_images(
        self, query_embedding: np.ndarray, k: int = 4, source: str | None = None,
        figure_number: str | None = None,
    ) -> list[dict[str, Any]]:
        if self.pg_available:
            import psycopg
            vector = "[" + ",".join(str(float(v)) for v in query_embedding) + "]"
            with psycopg.connect(**self.pg_config) as conn:
                rows = conn.execute(
                    """
                    SELECT id, source, page, image_path, description, metadata,
                           1 - (embedding <=> %s::vector) AS score
                    FROM maintidoc_images
                    WHERE (%s::text IS NULL OR source = %s)
                    ORDER BY COALESCE(metadata->>'figure_number' = %s, false) DESC,
                             embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (vector, source, source, figure_number, vector, k),
                ).fetchall()
                return [
                    {
                        "chunk_id": row[0],
                        "source": row[1],
                        "page": row[2],
                        "image_path": row[3],
                        "description": row[4],
                        "metadata": row[5],
                        "score": float(row[6]),
                    }
                    for row in rows
                ]
        return self._fallback_search(query_embedding, ["image"], k, source, figure_number)

    def _fallback_search(
        self,
        query_embedding: np.ndarray,
        kinds: list[str],
        k: int,
        source: str | None,
        figure_number: str | None = None,
    ) -> list[dict[str, Any]]:
        candidates = []
        for kind in kinds:
            candidates.extend(
                item for item in self._fallback.get(kind, [])
                if source is None or item["metadata"]["source"] == source
            )
        if not candidates:
            return []
        scores = [
            float(np.dot(item["embedding"], query_embedding))
            for item in candidates
        ]
        indices = sorted(range(len(scores)), key=lambda i: (
            figure_number is not None and candidates[i]["metadata"].get("figure_number") == figure_number,
            scores[i],
        ), reverse=True)[:k]
        results = []
        for index in indices:
            item = candidates[int(index)]
            results.append({
                **item["metadata"],
                "content": item["content"],
                "score": scores[int(index)],
            })
        return results

    def _save_fallback(self) -> None:
        if not self.fallback_path:
            return
        self.fallback_path.parent.mkdir(parents=True, exist_ok=True)
        with self.fallback_path.open("wb") as handle:
            pickle.dump(self._fallback, handle)
