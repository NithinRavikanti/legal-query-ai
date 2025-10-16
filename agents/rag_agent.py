from typing import List, Dict, Any
import uuid
import os
import json
import math
from fastembed import TextEmbedding

class RAGAgent:
    def __init__(self, db_dir: str, embedding_model: str = "BAAI/bge-small-en-v1.5"):
        self.db_dir = db_dir
        os.makedirs(self.db_dir, exist_ok=True)
        self.index_path = os.path.join(self.db_dir, "index.jsonl")
        self.embedding_model_name = embedding_model or "BAAI/bge-small-en-v1.5"
        self.embedder = TextEmbedding(self.embedding_model_name)

    def _embed(self, texts: List[str]) -> List[List[float]]:
        out = []
        for emb in self.embedder.embed(texts):
            try:
                out.append(emb.tolist())
            except AttributeError:
                out.append(list(emb))
        return out

    def _chunk(self, text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
        chunks = []
        start = 0
        n = len(text)
        while start < n:
            end = min(start + chunk_size, n)
            chunk = text[start:end]
            chunks.append(chunk)
            if end == n:
                break
            start = max(0, end - overlap)
        return chunks

    def _append_index(self, records: List[Dict[str, Any]]):
        with open(self.index_path, "a", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _load_index(self) -> List[Dict[str, Any]]:
        if not os.path.exists(self.index_path):
            return []
            
        # Create a backup of the index file
        backup_path = f"{self.index_path}.bak"
        try:
            import shutil
            shutil.copy2(self.index_path, backup_path)
            print(f"Created backup of index file at: {backup_path}")
        except Exception as e:
            print(f"Warning: Could not create backup of index file: {e}")
            
        out = []
        corrupted_lines = 0
        
        with open(self.index_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                    
                try:
                    # Try to parse the line as JSON
                    data = json.loads(line)
                    # Validate required fields
                    if all(key in data for key in ["id", "content", "metadata", "embedding"]):
                        out.append(data)
                    else:
                        print(f"Warning: Incomplete record at line {i}, skipping")
                        corrupted_lines += 1
                except json.JSONDecodeError as e:
                    print(f"Warning: Malformed JSON at line {i}: {e}")
                    corrupted_lines += 1
                    continue
                except Exception as e:
                    print(f"Warning: Error processing line {i}: {e}")
                    corrupted_lines += 1
                    continue
                    
        if corrupted_lines > 0:
            print(f"Warning: Found {corrupted_lines} corrupted/malformed records in the index")
            
        return out

    @staticmethod
    def _cosine(a: List[float], b: List[float]) -> float:
        dot = sum(x*y for x, y in zip(a, b))
        na = math.sqrt(sum(x*x for x in a))
        nb = math.sqrt(sum(y*y for y in b))
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)

    def ingest_document(self, title: str, content: str, metadata: Dict[str, Any] | None = None) -> Dict[str, Any]:
        doc_id = str(uuid.uuid4())
        chunks = self._chunk(content)
        embeddings = self._embed(chunks)
        records = []
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            rec = {
                "id": f"{doc_id}_{i}",
                "content": chunk,
                "metadata": {"title": title, "doc_id": doc_id, **(metadata or {})},
                "embedding": emb,
            }
            records.append(rec)
        self._append_index(records)
        return {"doc_id": doc_id, "chunks": len(chunks)}

    def query(self, query_text: str, k: int = 5) -> List[Dict[str, Any]]:
        q_emb = self._embed([query_text])[0]
        index = self._load_index()
        scored = []
        for rec in index:
            sim = self._cosine(q_emb, rec["embedding"])
            scored.append((sim, rec))
        scored.sort(key=lambda x: x[0], reverse=True)
        top = [ {"id": r["id"], "content": r["content"], "metadata": r["metadata"], "distance": 1 - s} for s, r in scored[:k] ]
        return top
