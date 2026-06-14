from pathlib import Path
from pypdf import PdfReader
from docx import Document as DocxDocument

def extract_text_from_file(file_path: str, doc_type: str) -> str:
    p = Path(file_path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    if doc_type == "pdf":
        reader = PdfReader(str(p))
        parts = []
        for page in reader.pages:
            t = page.extract_text()
            if t:
                parts.append(t)
        return "\n".join(parts).strip()
    elif doc_type == "docx":
        d = DocxDocument(str(p))
        parts = [para.text for para in d.paragraphs if para.text]
        return "\n".join(parts).strip()
    elif doc_type == "txt":
        return p.read_text(encoding="utf-8", errors="ignore")
    else:
        # Try best-effort read as text
        return p.read_text(encoding="utf-8", errors="ignore")