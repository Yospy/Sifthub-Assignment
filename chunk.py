from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from collections import Counter
import re

import tiktoken

from llama_index.readers.file import DocxReader
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.core import Document


def _load_env_from_dotenv(dotenv_path: str = ".env") -> None:
    if "OPENAI_API_KEY" in os.environ:
        return
    if not os.path.exists(dotenv_path):
        return
    try:
        with open(dotenv_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    if k and v and k not in os.environ:
                        os.environ[k] = v
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic chunking with 300-token cap")
    parser.add_argument("--input", default="ACME Enterprise Platform.docx", help="Path to .docx file")
    parser.add_argument("--output", default="chunks.json", help="Output JSON file path")
    parser.add_argument("--model", default="text-embedding-3-small", help="OpenAI embedding model ID")
    parser.add_argument("--chunk-size", type=int, default=300, help="Max tokens per chunk")
    args = parser.parse_args()

    _load_env_from_dotenv()

    doc_path = args.input
    model_id = args.model
    abs_src = os.path.abspath(doc_path)
    doc_id = os.path.basename(doc_path)

    # Load DOCX and flatten to single text block
    docs = DocxReader().load_data(file=doc_path)
    raw_text = "\n".join(d.text for d in docs if getattr(d, "text", ""))

    # Preprocess: strip TOC/front matter & leader lines; remove headers/footers; normalize bullets
    lines = [ln.rstrip() for ln in raw_text.splitlines()]
    cleaned_lines = []
    in_toc = False
    heading_pat = re.compile(r"^(\d+(?:\.\d+)*)\s+.*")
    leader_pat = re.compile(r"^.{0,80}\.{3,}\s*\d+\s*$")
    for ln in lines:
        s = ln.strip()
        if not s:
            cleaned_lines.append("")
            continue
        low = s.lower()
        if "table of contents" in low:
            in_toc = True
            continue
        if in_toc and heading_pat.match(s):
            in_toc = False
        if in_toc:
            continue
        if leader_pat.match(s):
            continue
        if any(k in low for k in ["acme confidential", "©", "all rights reserved"]):
            continue
        if re.fullmatch(r"(?:page\s*)?\d+", low):
            continue
        # Normalize bullet markers at line start (• ▪ ‣ – —)
        s = re.sub(r"^[•▪‣–—]+\s*", "- ", s)
        cleaned_lines.append(s)

    # Collapse duplicate blank lines
    tmp = []
    prev_blank = False
    for s in cleaned_lines:
        is_blank = (s.strip() == "")
        if is_blank and prev_blank:
            continue
        tmp.append(s)
        prev_blank = is_blank
    cleaned_lines = tmp

    # Build sections by numbered headings; keep heading with its body
    sections: list[str] = []
    cur: list[str] = []
    for s in cleaned_lines:
        if heading_pat.match(s):
            if cur:
                sections.append("\n".join(cur).strip())
                cur = []
            cur.append(s)
        else:
            if cur:
                cur.append(s)
            # ignore pre-heading text
    if cur:
        sections.append("\n".join(cur).strip())
    if not sections:
        sections = ["\n".join(cleaned_lines).strip()]

    # Build semantic splitter
    splitter = SemanticSplitterNodeParser(
        embed_model=OpenAIEmbedding(model=model_id),
        breakpoint_percentile_threshold=99,
    )

    # Tokenizer for packing to token cap
    try:
        enc = tiktoken.encoding_for_model(model_id)
    except Exception:
        enc = tiktoken.get_encoding("cl100k_base")

    cap = max(1, int(args.chunk_size))
    created_at = datetime.utcnow().isoformat() + "Z"

    def tok_len(text: str) -> int:
        return len(enc.encode(text or ""))

    def split_text_to_cap(text: str) -> list[str]:
        toks = enc.encode(text or "")
        if not toks:
            return []
        parts = []
        for i in range(0, len(toks), cap):
            parts.append(enc.decode(toks[i : i + cap]))
        return parts

    _STOP = {
        "the","and","for","with","that","this","from","into","your","you","are","but","not","have","has","was","were","will","can","our","their","about","what","when","where","which","how","why","of","in","to","on","as","by","at","or","be","an","a","is","it"
    }
    def top_terms(text: str, k: int = 6) -> list[str]:
        words = re.findall(r"\b[a-zA-Z][a-zA-Z0-9_-]{3,}\b", (text or "").lower())
        words = [w for w in words if w not in _STOP]
        if not words:
            return []
        cnt = Counter(words)
        return [w for w, _ in cnt.most_common(k)]

    # Build chunks per section
    chunks: list[dict] = []
    doc_cursor = 0  # token offset across entire cleaned doc

    for sec_text in sections:
        if not sec_text.strip():
            continue
        sec_nodes = splitter.get_nodes_from_documents([Document(text=sec_text)])
        segs: list[dict] = []  # {text, tok_len}
        for node in sec_nodes:
            text = (getattr(node, "text", None) or "").strip()
            if not text:
                continue
            tl = tok_len(text)
            if tl <= cap:
                segs.append({"text": text, "tok_len": tl})
            else:
                for part in split_text_to_cap(text):
                    pl = tok_len(part)
                    if part:
                        segs.append({"text": part, "tok_len": pl})

        buf_texts: list[str] = []
        buf_tokens = 0
        chunk_start = doc_cursor

        def flush_section_buf():
            nonlocal buf_texts, buf_tokens, chunk_start, doc_cursor
            if not buf_texts:
                return
            chunk_text = "\n".join(t.strip() for t in buf_texts if t.strip())
            chunk_id = f"c{len(chunks) + 1}"
            token_count = tok_len(chunk_text)
            preview = chunk_text[:160].replace("\n", " ")
            meta = {
                "id": chunk_id,
                "text": chunk_text,
                "doc_id": doc_id,
                "source_path": abs_src,
                "created_at": created_at,
                "splitter_model_id": model_id,
                "token_count": token_count,
                "word_count": len(chunk_text.split()),
                "char_count": len(chunk_text),
                "doc_token_start": chunk_start,
                "doc_token_end": chunk_start + token_count,  # exclusive
                "node_count": 0,
                "source_nodes": [],
                "preview": preview,
                "keywords": top_terms(chunk_text),
            }
            chunks.append(meta)
            doc_cursor = chunk_start + token_count
            buf_texts = []
            buf_tokens = 0

        for seg in segs:
            tl = seg["tok_len"]
            if buf_tokens == 0:
                chunk_start = doc_cursor
            if buf_tokens > 0 and buf_tokens + tl > cap:
                flush_section_buf()
                chunk_start = doc_cursor
            buf_texts.append(seg["text"])
            buf_tokens += tl
        flush_section_buf()

    # Write enriched schema
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
