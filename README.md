# RAG Chunking Pipeline (Agentic + Rule-Based)

Compact, production-ready **chunking** for Retrieval-Augmented Generation (RAG).  
Blends **structure-aware**, **semantic**, and **agentic** planning with **parent–child** packing and light evaluation helpers.


---

## Features

- **Agentic/heuristic planner** chooses strategy by content (code / table / markdown / dense prose)
- **Chunkers:** sentence-bounded, structure-aware (Markdown headings), semantic topic segmentation, code symbol, table row groups
- **Parent–Child packing:** multi-granularity for precision + context continuity
- **Metadata/Eval helpers:** keywords + synopsis per chunk, quick grounding/helpfulness/context-precision metrics

---

## 1) Setup

Activate your virtual environment:

```powershell
# From C:\LLM_Project
.\.venv\Scripts\Activate.ps1


## (Optional) install helpers:

pip install -U tiktoken nltk
# If you want NLTK’s sentence splitter, fetch data once:
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"


## 2) Run (CLI)
python .\agentic_chunking_pack.py --file ".\your_doc.txt" --doc-type markdown --use-semantic --out ".\chunks.json"

## PowerShell multi-line (use the backtick ` for line breaks)

python .\agentic_chunking_pack.py `
  --file ".\your_doc.txt" `
  --doc-type markdown `
  --use-semantic `
  --out ".\chunks.json"

macOS/Linux

python agentic_chunking_pack.py --file your_doc.txt --doc-type markdown --use-semantic --out chunks.json

Tip: in notebooks/Colab, import and call the library API (below) instead of running the script.

```


## 3) Use as a Library (recommended in notebooks)

from agentic_chunking_pack import (
    AgenticPlanner, BoundaryFinder, ParentChild,
    MetaAnnotator, default_embed_sentence, RAGEvaluator
)

text = """# Intro
This is a sample document. It has headings and sentences.
## Details
More text..."""

# 1) Plan → 2) Split → 3) Parent–Child
plan = AgenticPlanner().plan_section(text, {"doc_type_hint":"markdown","density_hint":"mixed"})
chunks = BoundaryFinder().split_with_plan(text, plan, embed_sentence=default_embed_sentence)
parents, mapping = ParentChild().pack([c["text"] for c in chunks], parent_max_tokens=1100)

# 4) Enrich metadata (optional)
annot = MetaAnnotator()
enriched = [annot.annotate({"title":"My Doc","version":"v1"}, c["text"]) for c in chunks]

# 5) Evaluate a sample QA (optional)
metrics = RAGEvaluator().evaluate(
    "What is the policy?", "The policy states ...",
    [c["text"] for c in chunks]
)

print(plan)
print(f"{len(chunks)} child chunks → {len(parents)} parents")
print("Sample meta:", enriched[0])
print("Eval:", metrics)


## 4) Output Format (chunks.json)
A successful CLI run writes a file like:

json
{
  "plan": {
    "methods": ["header_based", "sentence_token"],
    "child_max_tokens": 350,
    "overlap_tokens": 60,
    "rules": ["keep_figure_caption_together"],
    "notes": "Structured prose"
  },
  "chunks": [
    {
      "text": "…chunk text…",
      "start_char": 0,
      "end_char": 342,
      "est_tokens": 146,
      "method": "header_based"
    }
  ],
  "parent_count": 1,
  "mapping": [0, 0, 0]
}

## 5) Practical Presets

General prose: child 350 tok, overlap 60, parent 1100

Dense policy docs: enable --use-semantic (topic change-points)

Code: auto switches to code-symbol splits (~180 tok, 25 overlap)

Tables: row grouping with header repeat

Tuning: try a small grid {200, 350, 600} × {0, 10%, 20%} and keep the smallest that hits your Recall@k target; add a cross-encoder re-ranker if needed

## 6) Troubleshooting

PowerShell caret (^) errors
^ is for CMD. In PowerShell use backticks ` for line breaks.

NLTK punkt_tab not found
Run once:

python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"


(The module also has a regex fallback if NLTK isn’t available.)

No tiktoken installed
Falls back to a char-based token estimate. For better accuracy:

pip install tiktoken

## License
MIT — use and adapt freely.


**Optional**: want a `.gitignore` too? Paste this into `.gitignore` at repo root:

```gitignore
# Python
__pycache__/
*.pyc
*.pyo
*.pyd
.venv/
.env
.env.*

# IDE
.vscode/
.idea/

# Outputs
*.json
*.log
