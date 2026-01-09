import ollama
import chromadb
from chromadb.config import Settings
import fitz  # PyMuPDF
import os
import time
import string
import re
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

# ==========================================
# --- 1. SYSTEM CONFIGURATION (Column A) ---
# ==========================================
LANGUAGE_MODEL = 'phi3'
EMBEDDING_MODEL = 'mxbai-embed-large'

# RERANKER: "AI Angle": Filters hallucinations.
RERANK_MODEL = 'cross-encoder/ms-marco-MiniLM-L-6-v2'

SOURCE_DIR = "requirements_docs"  # Place ISO standards/Spec
CHROMA_DB_PATH = "./chroma_requirements_db"
COLLECTION_NAME = "requirements_kb"

# Performance Metrics Storage
metrics = {"retrieval_time": 0, "inference_time": 0, "token_count": 0}

# Global Components
GLOBALS = {
    "bm25": None,
    "bm25_corpus": [],
    "bm25_ids": [],
    "cross_encoder": None
}


# ==========================================
# --- 2. INGESTION & OPTIMIZED CHUNKING ---
# ==========================================

def split_text_into_chunks(text, chunk_size=800, chunk_overlap=150):
    """
    Optimized for Requirements: Smaller chunks (800 chars) to isolate
    specific "shall" statements and Requirement IDs (e.g., [REQ-1.2]).
    """
    if len(text) <= chunk_size: return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end >= len(text):
            chunks.append(text[start:])
            break
        chunk = text[start:end]
        # Smart break on spaces to avoid cutting words
        last_space = -1
        for i in range(len(chunk) - 1, -1, -1):
            if chunk[i].isspace():
                last_space = i
                break
        actual_end = start + last_space if last_space != -1 else end
        chunks.append(text[start:actual_end])
        start += (actual_end - start) - chunk_overlap
        if start < 0: start = actual_end
    return chunks


def run_ingestion(collection):
    if not os.path.exists(SOURCE_DIR):
        os.makedirs(SOURCE_DIR)
        print(f"[System] Created {SOURCE_DIR}. Please add ISO/Req PDFs there.")
        return False

    pdf_files = [f for f in os.listdir(SOURCE_DIR) if f.endswith(".pdf")]
    if not pdf_files:
        print(f"[System] No documents found in {SOURCE_DIR}.")
        return False

    print(f"\n[Ingestion] Scanning {len(pdf_files)} documents...")

    for pdf_file in pdf_files:
        path = os.path.join(SOURCE_DIR, pdf_file)
        doc_id_prefix = os.path.basename(pdf_file)

        # Check if already processed to save compute
        existing = collection.get(where={"source": doc_id_prefix})
        if len(existing['ids']) > 0:
            continue

        print(f"  -> Processing {pdf_file} (Parsing & Embedding)...")
        doc = fitz.open(path)
        text = "".join(page.get_text() for page in doc)
        chunks = split_text_into_chunks(text)

        # Batch embedding for speed
        for i, chunk in enumerate(chunks):
            resp = ollama.embed(model=EMBEDDING_MODEL, input=chunk)
            collection.add(
                ids=[f"{doc_id_prefix}-{i}"],
                embeddings=[resp['embeddings'][0]],
                documents=[chunk],
                metadatas=[{"source": doc_id_prefix}]
            )

    return True


# ==========================================
# --- 3. HYBRID RETRIEVAL (Column B) ---
# ==========================================

def initialize_search_components(collection):
    print("[System] Loading Search Indices (RAM Optimization)...")
    data = collection.get()
    GLOBALS["bm25_corpus"] = data['documents']
    GLOBALS["bm25_ids"] = data['ids']

    # Sparse Index (BM25) for specific identifiers (e.g., "ISO-26262")
    if GLOBALS["bm25_corpus"]:
        tokenized_corpus = [
            doc.lower().translate(str.maketrans('', '', string.punctuation)).split()
            for doc in GLOBALS["bm25_corpus"]
        ]
        GLOBALS["bm25"] = BM25Okapi(tokenized_corpus)

    # Cross Encoder for Reranking
    print(f"[System] Loading Cross-Encoder ({RERANK_MODEL})...")
    GLOBALS["cross_encoder"] = CrossEncoder(RERANK_MODEL)


def search_vector(query, collection, top_k=20):
    # Safe Guard: Handle empty/whitespace queries
    if not query.strip(): return []

    try:
        response = ollama.embed(model=EMBEDDING_MODEL, input=query)
        # Fix for IndexError: Ensure embedding exists
        if not response.get('embeddings') or len(response['embeddings']) == 0:
            return []

        results = collection.query(query_embeddings=[response['embeddings'][0]], n_results=top_k)
        if not results['documents']: return []

        hits = []
        for i in range(len(results['ids'][0])):
            hits.append({'id': results['ids'][0][i], 'content': results['documents'][0][i]})
        return hits
    except Exception as e:
        print(f"[Error] Vector search failed: {e}")
        return []


def search_keyword(query, top_k=20):
    if not GLOBALS["bm25"]: return []
    tokenized_query = query.lower().translate(str.maketrans('', '', string.punctuation)).split()
    scores = GLOBALS["bm25"].get_scores(tokenized_query)
    top_n = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [{'id': GLOBALS["bm25_ids"][i], 'content': GLOBALS["bm25_corpus"][i]} for i in top_n]


def reciprocal_rank_fusion(vector_res, keyword_res, k=60):
    """Fuses Dense (Semantic) and Sparse (Keyword) results."""
    scores = {}
    content_map = {}

    for rank, doc in enumerate(vector_res):
        if doc['id'] not in scores: scores[doc['id']] = 0
        scores[doc['id']] += 1 / (k + rank)
        content_map[doc['id']] = doc['content']

    for rank, doc in enumerate(keyword_res):
        if doc['id'] not in scores: scores[doc['id']] = 0
        scores[doc['id']] += 1 / (k + rank)
        content_map[doc['id']] = doc['content']

    sorted_ids = sorted(scores, key=scores.get, reverse=True)
    return [{'content': content_map[did], 'id': did} for did in sorted_ids]


# ==========================================
# --- 4. PIPELINE ORCHESTRATION ---
# ==========================================

def pipeline_retrieve(query, collection):
    start_time = time.time()

    # 1. Hybrid Search (Parallel simulation)
    vec_results = search_vector(query, collection, top_k=20)
    kw_results = search_keyword(query, top_k=20)

    # 2. Fusion
    candidates = reciprocal_rank_fusion(vec_results, kw_results)
    candidates = candidates[:20]  # Keep top 20 for reranking

    # 3. Re-Ranking (Cross-Encoder)
    if candidates:
        pairs = [(query, doc['content']) for doc in candidates]
        scores = GLOBALS["cross_encoder"].predict(pairs)
        for i, doc in enumerate(candidates):
            doc['score'] = scores[i]

        # Sort by Cross-Encoder score (most accurate)
        final_docs = sorted(candidates, key=lambda x: x['score'], reverse=True)[:5]
    else:
        final_docs = []

    metrics["retrieval_time"] = time.time() - start_time
    return [d['content'] for d in final_docs]


def generate_answer(query, context):
    start_time = time.time()

    prompt = f"""You are a Systems Engineering Assistant. 
    Analyze the following Requirements/Standards context to answer the user's question.

    Constraints:
    1. Cite specific Requirement IDs or Section numbers if available in context.
    2. If the context is missing specific details, state "Insufficient requirements data."
    3. Be precise and technical.

    Context:
    {context}

    Question: {query}
    """

    stream = ollama.chat(
        model=LANGUAGE_MODEL,
        messages=[{'role': 'user', 'content': prompt}],
        stream=True
    )

    full_resp = ""
    print("\n[Assistant]: ", end="", flush=True)
    for chunk in stream:
        content = chunk['message']['content']
        print(content, end='', flush=True)
        full_resp += content

    metrics["inference_time"] = time.time() - start_time
    # Approx token count (rough heuristic: 4 chars = 1 token)
    metrics["token_count"] = len(full_resp) / 4


# ==========================================
# --- 5. MAIN INTERFACE ---
# ==========================================

def main():
    # Setup
    print("--- Privacy-Preserving On-Device RAG for Requirements ---")
    print(f"[Config] Model: {LANGUAGE_MODEL} | Quantization: 4-bit (Implicit)")

    client = chromadb.PersistentClient(path=CHROMA_DB_PATH, settings=Settings(anonymized_telemetry=False))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    if not run_ingestion(collection):
        # Even if ingestion didn't run (files exist), we need to load indices
        pass

    initialize_search_components(collection)

    print("\n[Ready] System Online. Secure. Offline.\n")

    while True:
        query = input("\n[Engineer]: ")
        if query.lower() in ["exit", "quit"]: break

        # 1. Retrieval Phase
        print("  ...Analyzing requirements (Hybrid Search + Cross-Encoder)...")
        context_docs = pipeline_retrieve(query, collection)

        if not context_docs:
            print("[System] No relevant requirements found in database.")
            continue

        formatted_context = "\n---\n".join(context_docs)

        # 2. Generation Phase
        generate_answer(query, formatted_context)

        # 3. Performance Stats (Column A)
        print("\n\n" + "-" * 30)
        print(f"[Telemetry] Retrieval: {metrics['retrieval_time']:.2f}s | "
              f"Inference: {metrics['inference_time']:.2f}s | "
              f"Speed: ~{metrics['token_count'] / metrics['inference_time']:.1f} tokens/sec")
        print("-" * 30)


if __name__ == "__main__":
    main()