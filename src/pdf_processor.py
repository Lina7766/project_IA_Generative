from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import ImageDocument


class PDFProcessor:
    def __init__(self, image_dir: Path):
        self.image_dir = image_dir
        self.image_dir.mkdir(parents=True, exist_ok=True)

    def extract(self, pdf_path: str | Path) -> dict[str, list[dict[str, Any]]]:
        import pymupdf

        pdf_path = Path(pdf_path)
        text_chunks: list[dict[str, Any]] = []
        table_chunks: list[dict[str, Any]] = []
        image_chunks: list[dict[str, Any]] = []

        splitter = SentenceSplitter(chunk_size=450, chunk_overlap=60)
        with pymupdf.open(pdf_path) as pdf:
            for page_number, visual_page in enumerate(pdf, start=1):
                page_text = visual_page.get_text(sort=True)
                if page_text.strip():
                    document = Document(text=page_text, metadata={"page": page_number, "source": pdf_path.name})
                    for i, node in enumerate(splitter.get_nodes_from_documents([document])):
                        text_chunks.append({
                            "content": node.text,
                            **node.metadata,
                            "kind": "text",
                            "chunk_id": f"{pdf_path.stem}-p{page_number}-t{i}",
                        })

                tables = visual_page.find_tables(
                    horizontal_strategy="lines", vertical_strategy="text", min_words_vertical=2,
                ).tables
                for table_index, table in enumerate(tables, start=1):
                    # Preserve visual rows when a borderless table has merged cells.
                    layout = visual_page.get_text("text", clip=pymupdf.Rect(table.bbox), sort=True)
                    rows = layout.splitlines() if layout.strip() else [
                        " | ".join(value or "" for value in row) for row in table.extract()
                    ]
                    captions = [
                        block[4].strip() for block in visual_page.get_text("blocks", sort=True)
                        if block[3] <= table.bbox[1] and re.match(r"Table\s+\d+\s*:", block[4])
                    ]
                    if captions:
                        rows.insert(0, captions[-1])
                    document = Document(text="\n".join(rows), metadata={"page": page_number, "source": pdf_path.name})
                    table_chunks.append({
                        "content": document.text,
                        **document.metadata,
                        "kind": "table",
                        "chunk_id": f"{pdf_path.stem}-p{page_number}-table{table_index}",
                    })
                image_chunks.extend(self._extract_images(visual_page, pdf_path))
        return {"text": text_chunks, "table": table_chunks, "image": image_chunks}

    def _extract_images(self, page, pdf_path: Path) -> list[dict[str, Any]]:
        images = []
        page_number = page.number + 1
        figure_captions = []
        for block in page.get_text("blocks", sort=True):
            match = re.match(r"^\s*Fig(?:ure|\.)?\s*(\d+(?:\.\d+)*)\b\s*[:.\-–—]", block[4], re.I)
            if match:
                figure_captions.append((block, match.group(1)))
        for image_index, image_info in enumerate(page.get_images(full=True), start=1):
            extracted = page.parent.extract_image(image_info[0])
            if not extracted:
                continue
            image_name = f"{pdf_path.stem}-p{page_number}-i{image_index}"
            image_path = self.image_dir / f"{image_name}.{extracted['ext']}"
            image_path.write_bytes(extracted["image"])
            metadata = {"source": pdf_path.name, "page": page_number}
            nearby = [
                (block[1] - rect.y1, number, block[4])
                for rect in page.get_image_rects(image_info[0])
                for block, number in figure_captions
                if 0 <= block[1] - rect.y1 <= 60
                and block[0] < rect.x1 and rect.x0 < block[2]
            ]
            if nearby:
                _, metadata["figure_number"], caption = min(nearby)
                metadata["figure_caption"] = " ".join(caption.split())
            document = ImageDocument(
                id_=image_name,
                image_path=str(image_path),
                metadata=metadata,
            )
            images.append({
                **document.metadata,
                "content": "",
                "kind": "image",
                "chunk_id": document.id_,
                "image_path": document.image_path,
            })
        return images
