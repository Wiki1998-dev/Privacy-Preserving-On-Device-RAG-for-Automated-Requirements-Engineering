***

## Project Overview

This project demonstrates a fully offline Retrieval-Augmented Generation (RAG) system designed specifically for Systems Engineering. Its primary goal is to allow engineers to query sensitive technical documentation—such as ISO standards, hardware specifications, and proprietary requirement lists—without any data leaving the local machine.

The system addresses two specific constraints common in enterprise environments:
1.  **Data Privacy:** No API keys are used (e.g., OpenAI, Anthropic). All processing occurs on localhost.
2.  **Hardware Constraints:** The system is optimized to run on consumer-grade hardware (standard CPUs or laptops with limited RAM) using quantized Small Language Models (SLMs).

## The Methodology

The core philosophy behind this implementation is that effective Retrieval-Augmented Generation requires more than just vector search. Technical documents contain specific identifiers (e.g., "SYS-REQ-101") that semantic vectors often miss, as well as complex logic that requires high-precision context.

To solve this, the script implements a "Column A / Column B" architecture:

*   **Column A (Systems Optimization):** Focuses on running efficiently on the edge. We utilize 4-bit quantized models and optimized chunking strategies to minimize RAM usage and inference latency.
*   **Column B (Advanced Retrieval):** Implements a sophisticated retrieval pipeline that fuses keyword searching with semantic searching, followed by a re-ranking step to filter hallucinations.

## detailed Program Flow

When the script runs, it executes a sequential pipeline designed to maximize accuracy while minimizing computational cost.

### 1. Ingestion and Intelligent Chunking
The system scans the `requirements_docs` directory for PDF files. Instead of arbitrarily splitting text, the chunking algorithm is tuned for technical specifications:
*   **Window Size:** Text is split into 800-character segments. This size is chosen to capture full requirement definitions without capturing too much unrelated noise.
*   **Word Boundary Detection:** The splitter looks backwards for spaces to ensure that technical acronyms or compound words are not severed between chunks.
*   **Deduplication:** The system checks the database before embedding. If a document has already been processed, it is skipped to save startup time.

### 2. The Hybrid Search Strategy
When a user asks a question, the system does not rely on a single search method. It runs two parallel processes:
*   **Vector Search (Semantic):** Uses the `mxbai-embed-large` model to understand the *meaning* of the query (e.g., mapping "computer failure" to "ECU Safe State").
*   **BM25 Search (Keyword):** Uses a sparse index to find exact matches. This is critical for engineering queries where exact ID numbers (like "ISO-26262") matter more than semantic meaning.

### 3. Reciprocal Rank Fusion (RRF)
The system receives two lists of results: one from the Vector search and one from BM25. These lists have different scoring metrics (distance vs. frequency). To combine them fairly, we use Reciprocal Rank Fusion. This algorithm ignores the raw scores and looks at the *rank* of the documents. If a document appears near the top of both lists, it is boosted significantly.

### 4. Cross-Encoder Re-Ranking
After fusion, we have a list of roughly 20 potential candidates. However, vector search can sometimes return "false positives" that look mathematically similar but are contextually wrong.
*   We pass these candidates to a **Cross-Encoder** (`ms-marco-MiniLM-L-6-v2`).
*   Unlike the fast vector search, this model reads the specific question and the specific document snippet together and assigns a high-fidelity relevance score.
*   We keep only the top 5 highest-scored chunks to send to the LLM.

### 5. Quantized Inference
Finally, the curated context is formatted and sent to a local Large Language Model (specifically `Phi-3` or `Qwen2`, depending on configuration). The model is prompted to act as a Systems Engineering Assistant, citing specific IDs where possible. The response is streamed to the console to reduce perceived latency.

## Telemetry and Performance

The script includes a telemetry block that runs after every query. In a research or production context, this allows us to measure:
*   **Retrieval Latency:** The cost of the Hybrid + Rerank pipeline.
*   **Inference Latency:** The speed of the local CPU generation.
*   **Tokens Per Second:** A metric to validate if the hardware is sufficient for real-time usage.

## Technical Stack

*   **Inference Engine:** Ollama (running Phi-3 / Qwen2 / Llama3)
*   **Vector Database:** ChromaDB (Local persistence)
*   **PDF Processing:** PyMuPDF (Fitz)
*   **Keyword Search:** Rank_BM25
*   **Re-Ranking:** Sentence-Transformers (HuggingFace)

## Installation and Usage

### Prerequisites
You must have Ollama service running on your machine.

1.  **Install Python Dependencies:**
    ```bash
    pip install ollama chromadb pymupdf rank_bm25 sentence-transformers
    ```

2.  **Pull Local Models:**
    You need to pull the embedding model, the generator model, and the reranker is handled automatically by the script.
    ```bash
    ollama pull phi3
    ollama pull mxbai-embed-large
    ```

3.  **Prepare Documents:**
    Place your PDF files in a folder named `requirements_docs` in the same directory as the script.

4.  **Run:**
    ```bash
    python requirements_rag.py
    ```
