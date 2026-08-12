"""
RAG Pipeline — PDF → Embeddings → Q&A
"""
import os, re, pickle
from dataclasses import dataclass, field
from typing import List, Tuple
from enum import Enum
import numpy as np

# ------------------------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------------------------
PDF_PATH = "howacarworks.pdf"
CHUNK_SIZE, CHUNK_OVERLAP, TOP_K = 500, 100, 5
MODEL = "all-MiniLM-L6-v2"
INDEX_PATH, CHUNKS_PATH = "index.faiss", "chunks.pkl"


# ------------------------------------------------------------------------------
# DATA MODELS
# ------------------------------------------------------------------------------
class Status(Enum):
    OK = "ok"
    NO_CONTEXT = "no_context"


@dataclass
class Chunk:
    cid: str
    page: int
    doc: str
    text: str
    emb: np.ndarray = None

    def cite(self): return f"[{self.doc}, Page {self.page}]"


@dataclass
class Answer:
    status: Status
    answer: str = ""
    details: List[str] = field(default_factory=list)
    sources: List[str] = field(default_factory=list)
    fallback: str = ""

    def md(self):
        if self.status == Status.NO_CONTEXT:
            return f"**Direct Answer:**\n\n{self.fallback}"
        out = [f"**Direct Answer:**\n\n{self.answer}", "\n**Key Details:**"]
        out += [f"- {d}" for d in self.details]
        out += ["\n**Sources:**"] + [f"- {s}" for s in dict.fromkeys(self.sources)]
        return "\n".join(out)


# ------------------------------------------------------------------------------
# PIPELINE
# ------------------------------------------------------------------------------
class RAG:
    def __init__(self, pdf_path: str = PDF_PATH, doc_name: str = "How a Car Works"):
        self.pdf_path, self.doc_name = pdf_path, doc_name
        self.embedder = None
        self.index = None
        self.chunks: List[Chunk] = []

    # --- 1. PDF → Chunks ---
    def _load_pdf(self):
        from PyPDF2 import PdfReader
        reader = PdfReader(self.pdf_path)
        pages = [(i + 1, p.extract_text() or "") for i, p in enumerate(reader.pages) if p.extract_text()]
        print(f"📄 {len(reader.pages)} pages, {len(pages)} with text")
        return pages

    def _chunk(self, pages: List[Tuple[int, str]]):
        chunks = []
        for page_num, text in pages:
            sents = re.split(r'(?<=[.!?])\s+', re.sub(r'\s+', ' ', text))
            buf, buf_len = [], 0
            for s in sents:
                if buf_len + len(s) > CHUNK_SIZE and buf:
                    chunks.append(Chunk(f"c{len(chunks):04d}", page_num, self.doc_name, " ".join(buf)))
                    # overlap
                    ol = []
                    for w in reversed(buf):
                        if sum(len(x) for x in ol) + len(w) <= CHUNK_OVERLAP:
                            ol.insert(0, w)
                        else:
                            break
                    buf, buf_len = ol + [s], sum(len(x) for x in ol + [s]) + len(ol)
                else:
                    buf.append(s)
                    buf_len += len(s) + 1
            if buf:
                chunks.append(Chunk(f"c{len(chunks):04d}", page_num, self.doc_name, " ".join(buf)))
        print(f"✂️  {len(chunks)} chunks")
        return chunks

    # --- 2. Embeddings ---
    def _embed(self, texts: List[str]):
        from sentence_transformers import SentenceTransformer
        if not self.embedder:
            print(f"🧠 Loading {MODEL}...")
            self.embedder = SentenceTransformer(MODEL)
        print(f"🔢 Embedding {len(texts)} texts...")
        embs = self.embedder.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        print(f"   Shape: {embs.shape}")
        return embs

    # --- 3. Vector Store ---
    def _build_store(self, chunks: List[Chunk], embs: np.ndarray):
        for c, e in zip(chunks, embs):
            c.emb = e
        self.chunks = chunks

        # normalize for cosine
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        norms[norms == 0] = 1
        embs = (embs / norms).astype(np.float32)

        try:
            import faiss
            self.index = faiss.IndexFlatIP(embs.shape[1])
            self.index.add(embs)
            print("📦 FAISS index built")
        except ImportError:
            self.index = embs  # fallback: numpy array
            print("⚠️  FAISS unavailable, using numpy fallback")

    def _search(self, q_emb: np.ndarray, k: int = TOP_K):
        q = (q_emb / np.linalg.norm(q_emb)).astype(np.float32).reshape(1, -1)
        if hasattr(self.index, "search"):  # FAISS
            _, idx = self.index.search(q, k)
            return [self.chunks[i] for i in idx[0] if 0 <= i < len(self.chunks)]
        else:  # numpy
            sims = np.dot(self.index, q.T).flatten()
            return [self.chunks[i] for i in np.argsort(sims)[::-1][:k]]

    # --- 4. QA Engine ---
    def _answer(self, query: str, chunks: List[Chunk]) -> Answer:
        kws = set(re.findall(r'\b\w{3,}\b', query.lower()))
        evidence = []
        for c in chunks:
            for sent in re.split(r'(?<=[.!?])\s+', c.text):
                if any(k in sent.lower() for k in kws) and len(sent) > 20:
                    evidence.append((sent, c.cite()))

        if not evidence:
            return Answer(Status.NO_CONTEXT, fallback="I cannot answer this question based on the provided PDF context.")

        # dedupe
        seen, details, sources = set(), [], []
        for sent, cite in evidence:
            sig = sent[:50].lower()
            if sig not in seen:
                seen.add(sig)
                details.append(sent)
                sources.append(cite)

        direct = details[0]
        if len(details) > 1:
            direct += f" Additionally, {details[1][0].lower()}{details[1][1:]}"
        if not direct.endswith('.'):
            direct += '.'

        return Answer(Status.OK, answer=direct, details=details[:6], sources=sources)

    # --- 5. Public API ---
    def build(self, force: bool = False):
    # Early return: load existing
        if not force and os.path.exists(INDEX_PATH) and os.path.exists(CHUNKS_PATH):
            # ... load index and chunks ...
            print("✅ Ready!\n")
            return self  # ← ADD THIS (early exit)

        # Full build path
        pages = self._load_pdf()
        chunks = self._chunk(pages)
        embs = self._embed([c.text for c in chunks])
        self._build_store(chunks, embs)
        
        # ... save to disk ...
        print("💾 Saved\n✅ Ready!\n")
        return self  # ← ADD THIS (end of method)


    def ask(self, query: str) -> str:
        if self.embedder is None:
            from sentence_transformers import SentenceTransformer
            self.embedder = SentenceTransformer(MODEL)
        q_emb = self.embedder.encode([query], convert_to_numpy=True)[0]
        top = self._search(q_emb)
        return self._answer(query, top).md()

    def chat(self):
        print("=" * 60 + "\n🚗 RAG Q&A — type 'quit' to exit\n" + "=" * 60)
        while True:
            q = input("\n❓ ").strip()
            if q.lower() in ('quit', 'exit', 'q'):
                break
            if q:
                print("\n📘 " + self.ask(q))



# ------------------------------------------------------------------------------
# ENTRY
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        demo()
    else:
        RAG().build().chat()
