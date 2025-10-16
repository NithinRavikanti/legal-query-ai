import sys
from typing import List
from pypdf import PdfReader
from orchestrator import Orchestrator


def read_pdf_text(path: str) -> str:
    reader = PdfReader(path)
    return "\n".join([p.extract_text() or "" for p in reader.pages])


def ingest_files(paths: List[str]):
    orch = Orchestrator()
    for p in paths:
        text = read_pdf_text(p)
        orch.ingest(title=p.split("/")[-1], content=text, metadata={"source": "pdf", "path": p})

if __name__ == "__main__":
    files = sys.argv[1:]
    if not files:
        print("Usage: python ingest_pdfs.py <file1.pdf> <file2.pdf> ...")
        sys.exit(1)
    ingest_files(files)
    print("Ingestion complete")
