*This project has been created as part of the 42 curriculum by hiouzddo.*

# RAG Against the Machine

## Description

RAG Against the Machine is a Retrieval-Augmented Generation (RAG) system designed to answer questions about the vLLM source code and documentation.

The project indexes the supplied vLLM repository, retrieves relevant source-code and documentation chunks using BM25, and uses a local language model (`Qwen/Qwen3-0.6B`) to generate answers grounded in the retrieved context.

The system preserves exact file paths and character offsets so retrieval results can be validated against reference source locations.

## System Architecture

The implementation follows an object-oriented architecture with separate components for indexing, retrieval, context construction, and answer generation.

**Indexing:**

`FileLoader → Python/Markdown Chunkers → Indexer → chunks.json`

**Retrieval:**

`Question → BM25Retriever → SearchService → Retrieved Sources`

**Answer generation:**

`Retrieved Sources → ContextBuilder → AnswerService → QwenGenerator → Answer`

Pydantic models validate the structured data exchanged between pipeline components.

The default retrieval pipeline uses BM25 without hybrid fusion or cross-encoder reranking.

## Chunking Strategy

Python files are processed using the `ast` module to identify natural boundaries such as functions and classes.

Markdown and text files are split using text boundaries, with a fallback for oversized sections.

Chunks preserve their original file paths and character indices. The configured maximum chunk size is 2,000 characters.

The latest indexing run produced 38,045 chunks.

## Retrieval Method

The active retrieval method is BM25, implemented using `rank-bm25`.

The retriever uses:

- `k1 = 1.5`
- `b = 0.5`
- Tokenization that preserves complete code identifiers and splits snake_case components
- CamelCase normalization
- Up to 250 characters of preceding context for adjacent Markdown chunks during indexing

The additional Markdown context is used only to construct the searchable representation. Retrieved chunks retain their original text and source coordinates.

A cross-encoder reranker and alternative lexical retrieval approaches were explored experimentally, but they are not enabled in the default pipeline.

## Answer Generation

Answer generation uses `Qwen/Qwen3-0.6B` through Hugging Face Transformers.

The model is loaded lazily, so retrieval-only commands do not require loading the language model.

The generator:

- Uses retrieved context to answer questions
- Requests short factual responses
- Instructs the model not to invent unsupported information
- Handles empty questions and empty context
- Uses deterministic generation (`do_sample=False`)
- Limits generation to 384 new tokens

## Instructions

### Installation

Install dependencies:

```bash
make install
```

The project requires Python 3.10 or later and uses `uv` for dependency management.

### Indexing

Ensure the supplied vLLM repository is available at:

`data/raw/vllm-0.10.1/`

Build the index:

```bash
uv run python -m src index --max_chunk_size 2000
```

The generated index is saved to:

`data/processed/chunks.json`

The index is generated locally and is not required to be committed to Git.

### Search a question

```bash
uv run python -m src search "How does paged attention work?" --k 5
```

### Search a dataset

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10
```

### Generate an answer

```bash
uv run python -m src answer "How does paged attention work?" --k 5
```

### Code quality checks

```bash
make lint
```

## Performance Analysis

The following results were obtained using the official retrieval examination on the supplied vLLM corpus.

| Metric | Measured result | Requirement | Status |
|---|---|---|---|
| Indexing time | 6 seconds | ≤300 seconds | PASS |
| Retrieval throughput (200 questions) | 20 seconds | ≤90 seconds | PASS |
| Documentation Recall@5 | 80% | ≥80% | PASS |
| Code Recall@5 | 60% | ≥50% | PASS |

**Official retrieval examination: 4/4 PASS**

The edge-case examination also passed all four checks, covering empty queries, gibberish queries, `k=0`, and nonexistent dataset paths without uncaught tracebacks.

Three answer-generation examples were reviewed as satisfactory under the examination's stated criteria.

## Design Decisions

**BM25 instead of hybrid retrieval:** BM25 provided sufficient retrieval quality while remaining fast enough for the throughput requirements.

**Contextual Markdown indexing:** Including a small amount of preceding context helps connect information distributed across adjacent Markdown chunks without modifying the returned source ranges.

**Exact source offsets:** Source locations remain traceable and compatible with evaluation.

**Lazy model loading:** The language model is initialized only when generation is required.

**Object-oriented design:** Retrieval, indexing, context construction, and generation are implemented as separate components with defined responsibilities.

## Challenges Faced

Key challenges included:

- Preserving exact source positions during chunking
- Improving retrieval of code identifiers from natural-language questions
- Balancing documentation recall against code recall
- Keeping retrieval fast enough for the examination
- Preventing unsupported answer generation
- Maintaining a reproducible indexing workflow

## Resources

References used during development include:

- Python documentation — `ast` module
- BM25 and `rank-bm25` documentation
- Pydantic documentation
- Hugging Face Transformers documentation
- Qwen model documentation
- vLLM source code and documentation

### AI Usage

AI tools were used to support learning, architecture discussions, debugging, algorithm explanations, testing strategies, and code review.

The implementation, design decisions, and examination results should be understood and verified by the student before evaluation.