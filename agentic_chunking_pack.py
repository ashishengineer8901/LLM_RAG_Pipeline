
'''
rag_chunking_tested_v2.py

Notebook-safe & CLI-friendly chunking script with robust NLTK fallback.
- If NLTK or its resources (punkt / punkt_tab) are missing, it falls back to a regex splitter.
- Same API as v1: run_pipeline(...) and CLI flags.

Usage (PowerShell one-liner):
  python .\rag_chunking_tested_v2.py --out ".\chunks.json" --use-semantic

'''

from __future__ import annotations
import re, math, json, sys
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple, Any
from collections import Counter

# ------------------------------ Tokenization ------------------------------

def _get_encoder():
    try:
        import tiktoken
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None

_ENCODER = _get_encoder()

def count_tokens(text: str) -> int:
    if _ENCODER:
        return len(_ENCODER.encode(text))
    return max(1, (len(text) + 3) // 4)

def _tokenize_text(text: str) -> List[str]:
    if _ENCODER:
        return [str(t) for t in _ENCODER.encode(text)]
    toks = []
    s = text
    while s:
        toks.append(s[:4])
        s = s[4:]
    return toks

def _detokenize_text(tokens: List[str]) -> str:
    if _ENCODER:
        ids = [int(t) for t in tokens]
        return _ENCODER.decode(ids)
    return "".join(tokens)

# ------------------------------ Sentence Splitter ------------------------------

def _regex_sentences(s: str) -> List[str]:
    return [x.strip() for x in re.split(r'(?<=[.!?])\s+', s) if x.strip()]

def _get_sentence_splitter():
    try:
        import nltk
        from nltk.tokenize import sent_tokenize
        # Attempt to ensure resources; ignore failures
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            try: nltk.download('punkt', quiet=True)
            except Exception: pass
        try:
            nltk.data.find('tokenizers/punkt_tab')
        except LookupError:
            try: nltk.download('punkt_tab', quiet=True)
            except Exception: pass

        def split(s: str) -> List[str]:
            try:
                return [x.strip() for x in sent_tokenize(s) if x.strip()]
            except LookupError:
                # Resource still missing; fall back
                return _regex_sentences(s)
        return split
    except Exception:
        return _regex_sentences

SPLIT_SENTENCES = _get_sentence_splitter()

# ------------------------------ Chunkers ------------------------------

class Chunker:
    def sentence_token_bounded(self, text: str, max_tokens: int = 350, overlap_tokens: int = 60) -> List[str]:
        sents = SPLIT_SENTENCES(text)
        chunks: List[str] = []
        cur: List[str] = []
        cur_tok = 0
        for s in sents:
            st = count_tokens(s)
            if cur and cur_tok + st > max_tokens:
                chunks.append(" ".join(cur))
                tail: List[str] = []
                tail_tok = 0
                for sent in reversed(cur):
                    t = count_tokens(sent)
                    if tail_tok + t > overlap_tokens:
                        break
                    tail_tok += t
                    tail.append(sent)
                cur = list(reversed(tail))
                cur_tok = sum(count_tokens(x) for x in cur)
            cur.append(s)
            cur_tok += st
        if cur:
            chunks.append(" ".join(cur))
        return chunks

    def structure_aware(self, text: str, max_tokens: int = 350, overlap_tokens: int = 60) -> List[str]:
        parts = re.split(r'(?m)^(#{1,6}\s+.+)$', text)
        grouped: List[str] = []
        if parts:
            it = iter(parts)
            pre = next(it, "")
            if pre.strip():
                grouped.append(pre)
            for head, body in zip(it, it):
                grouped.append(f"{head}\n{body}")
        else:
            grouped = [text]
        out: List[str] = []
        for sec in grouped:
            out.extend(self.sentence_token_bounded(sec, max_tokens, overlap_tokens))
        return out

    def topic_segment(self,
                      text: str,
                      embed_sentence: Callable[[str], List[float]],
                      change_threshold: float = 0.25,
                      max_tokens: int = 400,
                      overlap_tokens: int = 60) -> List[str]:
        sents = SPLIT_SENTENCES(text)
        if len(sents) <= 2:
            return self.sentence_token_bounded(text, max_tokens, overlap_tokens)
        vecs = [embed_sentence(s) for s in sents]

        def cos(a: List[float], b: List[float]) -> float:
            dot = sum(x*y for x, y in zip(a, b))
            na = math.sqrt(sum(x*x for x in a)) + 1e-9
            nb = math.sqrt(sum(x*x for x in b)) + 1e-9
            return dot / (na * nb)

        boundaries = [0]
        for i in range(1, len(sents)):
            c = cos(vecs[i-1], vecs[i])
            if 1.0 - c > change_threshold:
                boundaries.append(i)
        boundaries.append(len(sents))

        out: List[str] = []
        for a, b in zip(boundaries[:-1], boundaries[1:]):
            seg = " ".join(sents[a:b])
            out.extend(self.sentence_token_bounded(seg, max_tokens, overlap_tokens))
        return out

# ------------------------------ Planner ------------------------------

@dataclass
class Plan:
    methods: List[str]
    child_max_tokens: int
    overlap_tokens: int
    rules: List[str]
    notes: str

class AgenticPlanner:
    def plan_section(self, section_text: str, meta: Dict[str, Any]) -> Plan:
        looks_code = bool(re.search(r'(?m)^(def |class |#include |function\s+\w+\()', section_text))
        looks_table = sum(1 for ln in section_text.splitlines() if ',' in ln) > 3
        has_headers = bool(re.search(r'(?m)^#{1,6}\s+|^[-*]\s+', section_text))

        if looks_code:
            return Plan(["code_symbol"], 180, 25, ["keep_code_signature_with_body"], "Code symbols detected")
        if looks_table:
            return Plan(["table_row_group"], 9999, 0, ["repeat_table_headers"], "Table detected")
        if has_headers or (meta.get("doc_type_hint") in {"markdown","html"}):
            return Plan(["header_based","sentence_token"], 350, 60, ["keep_figure_caption_together"], "Structured prose")
        density = (meta.get("density_hint") or "mixed").lower()
        if density == "dense":
            return Plan(["semantic_topic","sentence_token"], 400, 60, [], "Dense prose → topic segmentation")
        return Plan(["sentence_token"], 350, 60, [], "Mixed prose → sentence token-bounded")

# ------------------------------ Boundary Finder ------------------------------

class BoundaryFinder:
    def __init__(self):
        self.chunker = Chunker()

    def split_with_plan(self, text: str, plan: Plan,
                        embed_sentence: Optional[Callable[[str], List[float]]] = None) -> List[Dict[str, Any]]:
        chunks: List[str] = []
        for m in plan.methods:
            if m == "header_based":
                chunks = self.chunker.structure_aware(text, plan.child_max_tokens, plan.overlap_tokens)
                break
            if m == "semantic_topic" and embed_sentence is not None:
                chunks = self.chunker.topic_segment(text, embed_sentence, 0.25, plan.child_max_tokens, plan.overlap_tokens)
                break
        if not chunks:
            chunks = self.chunker.sentence_token_bounded(text, plan.child_max_tokens, plan.overlap_tokens)

        out = []
        offset = 0
        for ch in chunks:
            start = text.find(ch, offset)
            if start == -1:
                start = max(0, offset)
            end = min(len(text), start + len(ch))
            out.append({
                "text": ch,
                "start_char": start,
                "end_char": end,
                "est_tokens": count_tokens(ch),
                "method": plan.methods[0] if plan.methods else "sentence_token"
            })
            offset = end
        return out

# ------------------------------ Parent–Child ------------------------------

class ParentChild:
    def pack(self, children: List[str], parent_max_tokens: int = 1100) -> Tuple[List[str], List[int]]:
        parents: List[str] = []
        mapping: List[int] = []
        cur: List[str] = []
        cur_tok = 0
        parent_idx = 0
        for ch in children:
            t = count_tokens(ch)
            if cur and cur_tok + t > parent_max_tokens:
                parents.append("\n\n".join(cur))
                cur, cur_tok = [], 0
                parent_idx += 1
            cur.append(ch)
            cur_tok += t
            mapping.append(parent_idx)
        if cur:
            parents.append("\n\n".join(cur))
        return parents, mapping

# ------------------------------ Utils ------------------------------

def default_embed_sentence(sentence: str, dim: int = 64) -> List[float]:
    import random
    rnd = random.Random(hash(sentence) & 0xffffffff)
    return [rnd.random() for _ in range(dim)]

def run_pipeline(text: str,
                 doc_type: str = "markdown",
                 density_hint: str = "mixed",
                 use_semantic: bool = False,
                 parent_max_tokens: int = 1100) -> Dict[str, Any]:
    meta = dict(doc_type_hint=doc_type, density_hint=density_hint)
    plan = AgenticPlanner().plan_section(text, meta)
    bf = BoundaryFinder()
    chunks = bf.split_with_plan(text, plan, embed_sentence=default_embed_sentence if use_semantic else None)
    parents, mapping = ParentChild().pack([c["text"] for c in chunks], parent_max_tokens=parent_max_tokens)
    payload = {"plan": plan.__dict__, "chunks": chunks, "parent_count": len(parents), "mapping": mapping}
    return payload

# ------------------------------ CLI & Notebook-safe main ------------------------------

def main(argv: Optional[List[str]] = None):
    import argparse
    p = argparse.ArgumentParser(description="Tested RAG chunking runner (robust NLTK fallback).")
    p.add_argument("--file", type=str, help="Path to UTF-8 text file", required=False)
    p.add_argument("--doc-type", type=str, default="markdown", help="markdown|html|pdf|code|table|transcript|unknown")
    p.add_argument("--dense", action="store_true", help="Hint that section is dense prose")
    p.add_argument("--use-semantic", action="store_true", help="Enable semantic topic segmentation")
    p.add_argument("--parent-max", type=int, default=1100, help="Parent chunk token budget")
    p.add_argument("--out", type=str, default="chunks.json", help="Output JSON path")
    args = p.parse_args(argv)

    if args.file and len(args.file.strip()) > 0:
        with open(args.file, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        text = "# Intro\nThis is a sample document. It has headings and sentences.\n## Details\nMore text...\n"
        print("[info] --file not provided; using built-in demo text.")

    payload = run_pipeline(
        text=text,
        doc_type=args.doc_type,
        density_hint="dense" if args.dense else "mixed",
        use_semantic=args.use_semantic,
        parent_max_tokens=args.parent_max
    )

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[ok] chunks: {len(payload['chunks'])} | parents: {payload['parent_count']} | saved -> {args.out}")

if __name__ == "__main__":
    if "ipykernel" in sys.modules:
        main([])
    else:
        main()
