from __future__ import annotations

from pathlib import Path
from typing import Any

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter


class PDFProcessor:
    def __init__(self, image_dir: Path):
        self.image_dir = image_dir
        self.image_dir.mkdir(parents=True, exist_ok=True)

    def extract(self, pdf_path: str | Path) -> dict[str, list[dict[str, Any]]]:
        import fitz
        import pdfplumber

        pdf_path = Path(pdf_path)
        text_chunks: list[dict[str, Any]] = []
        table_chunks: list[dict[str, Any]] = []
        image_chunks: list[dict[str, Any]] = []

        fitz_doc = fitz.open(pdf_path)
        with pdfplumber.open(pdf_path) as pdf:
            for page_number, page in enumerate(pdf.pages, start=1):
                page_text = page.extract_text() or ""
                if page_text.strip():
                    for i, chunk in enumerate(SentenceSplitter(chunk_size=900, chunk_overlap=100).split_text(page_text)):
                        text_chunks.append({
                            "content": chunk,
                            "page": page_number,
                            "kind": "text",
                            "chunk_id": f"{pdf_path.stem}-p{page_number}-t{i}",
                            "source": pdf_path.name,
                        })

                for table_index, table in enumerate(page.extract_tables(), start=1):
                    rows = [" | ".join("" if value is None else str(value) for value in row) for row in table]
                    table_chunks.append({
                        "content": "\n".join(rows),
                        "page": page_number,
                        "kind": "table",
                        "chunk_id": f"{pdf_path.stem}-p{page_number}-table{table_index}",
                        "source": pdf_path.name,
                    })

        for page_number in range(len(fitz_doc)):
            page = fitz_doc[page_number]
            for image_index, image_info in enumerate(page.get_images(full=True), start=1):
                xref = image_info[0]
                try:
                    extracted = fitz_doc.extract_image(xref)
                    suffix = extracted["ext"]
                    image_bytes = extracted["image"]
                    image_name = f"{pdf_path.stem}-p{page_number + 1}-i{image_index}.{suffix}"
                    image_path = self.image_dir / image_name
                    image_path.write_bytes(image_bytes)
                    image_chunks.append({
                        "content": "",
                        "page": page_number + 1,
                        "kind": "image",
                        "chunk_id": f"{pdf_path.stem}-p{page_number + 1}-i{image_index}",
                        "source": pdf_path.name,
                        "image_path": str(image_path),
                    })
                except Exception:
                    continue

        fitz_doc.close()
        return {"text": text_chunks, "table": table_chunks, "image": image_chunks}

    @staticmethod
    def llama_documents(chunks: list[dict[str, Any]]) -> list[Document]:
        return [
            Document(
                text=chunk["content"],
                metadata={key: value for key, value in chunk.items() if key != "content"},
                id_=chunk["chunk_id"],
            )
            for chunk in chunks
            if chunk["content"].strip()
        ]
