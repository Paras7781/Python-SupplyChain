"""Ingestion utilities for preparing knowledge documents for retrieval."""
import re
from pathlib import Path


# Path to the knowledge_base folder (one level up from rag/)
KNOWLEDGE_BASE_DIR = Path(__file__).resolve().parent.parent / "knowledge_base"


def load_knowledge_documents() -> list[dict]:
    """
    Load all markdown documents from the knowledge_base folder.

    Returns a list of dictionaries. Each dictionary has:
      - 'filename': the name of the markdown file
      - 'title': the first heading found in the file (or filename if none)
      - 'content': the full text of the file
      - 'sections': list of (section_heading, section_text) tuples
    """
    documents = []

    # Read every .md file in the knowledge_base folder
    kb_path = KNOWLEDGE_BASE_DIR
    if not kb_path.exists():
        return []

    for md_file in sorted(kb_path.glob("*.md")):
        try:
            text = md_file.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            # Skip unreadable or malformed files
            continue

        # Find the first top-level heading as the document title
        title_match = re.search(r"^#\s+(.+)", text, re.MULTILINE)
        title = title_match.group(1).strip() if title_match else md_file.stem

        # Split the document into sections by markdown headings
        sections = _split_into_sections(text)

        documents.append({
            "filename": md_file.name,
            "title": title,
            "content": text,
            "sections": sections,
        })

    return documents


def _split_into_sections(text: str) -> list[tuple[str, str]]:
    """
    Split a markdown document into (heading, body_text) sections.

    Headings are any line starting with one or more '#' characters.
    Text before the first heading is grouped under '' (empty string heading).
    """
    # Pattern matches any markdown heading (## Heading, ### Sub-heading, etc.)
    heading_pattern = re.compile(r"^(#{1,6}\s+.+)$", re.MULTILINE)

    # Find all headings and their positions in the text
    matches = list(heading_pattern.finditer(text))

    if not matches:
        # No headings found; return the whole document as one section
        return [("", text.strip())]

    sections = []

    # Text before the very first heading (if any)
    intro = text[: matches[0].start()].strip()
    if intro:
        sections.append(("", intro))

    # Iterate through headings and collect text up to the next heading
    for i, match in enumerate(matches):
        heading = match.group(1).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        sections.append((heading, body))

    return sections