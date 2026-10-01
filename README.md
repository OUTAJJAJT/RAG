*This project has been created as part of the 42 curriculum by hiouzddo.*

# RAG against the machine

## Description
This project implements a Retrieval-Augmented Generation pipeline over the supplied vLLM repository. It indexes source files, retrieves relevant source spans with TF-IDF, augments a prompt with those spans, and generates grounded answers with `Qwen/Qwen3-0.6B`.

## System architecture
The project follows an object-oriented Retrieval-Augmented Generation pipeline:

FileLoader -> Python/Markdown Chunkers -> Indexer -> TF-IDF + BM25 -> RRF Hybrid Retriever -> SearchService -> ContextBuilder -> NeighborExpander -> QwenGenerator

Source files are loaded and split using language-specific chunkers. The resulting chunks are persisted under data/processed/.

Retrieval combines two lexical approaches:

TF-IDF retrieval based on vector-space similarity.

BM25 retrieval based on probabilistic lexical relevance.

The rankings produced by both retrievers are combined using Reciprocal Rank Fusion (RRF). The highest-ranked source locations are then passed to the context-building stage.

For answer generation, the retrieved chunks can be expanded with neighboring chunks to provide additional local context while respecting a bounded context size. The resulting context is provided to Qwen/Qwen3-0.6B.

Pydantic models validate the JSON exchanged between retrieval, evaluation, and generation stages. Service classes and abstract interfaces are used throughout the implementation to maintain an object-oriented design.

## Chunking strategy
Python files are parsed with `ast` so top-level functions and classes form natural boundaries. Oversized nodes are split to guarantee a maximum source length of 2000 characters. Markdown/text files prefer paragraph boundaries and fall back to the configured maximum size.

## Retrieval method
The retrieval system uses a hybrid lexical approach combining TF-IDF and BM25.

The TF-IDF retriever indexes corpus text using unigram and bigram features and ranks chunks using cosine similarity. It also incorporates source-path information to improve retrieval for repository-specific terminology.

The BM25 retriever provides a complementary lexical ranking based on term frequency and document-length normalization.

The two ranked result sets are combined using Reciprocal Rank Fusion (RRF). This improves retrieval robustness without requiring a large semantic embedding model.

Search results contain the exact corpus file path together with the first and last character indices of each retrieved chunk. This allows retrieval results to be directly compared with the reference source locations during evaluation.

A cross-encoder reranker was also tested experimentally. Although it slightly improved recall, it significantly increased retrieval time, so it is not enabled in the default mandatory pipeline.

## Instructions
Install dependencies:

```bash
make install
```

Place the supplied vLLM corpus under `data/raw/vllm-0.10.1/`, then build the index:

```bash
uv run python -m src index --max_chunk_size 2000
```

Search one question:

```bash
uv run python -m src search "How does paged attention work?" --k 5
```

Search a dataset:

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 5 \
  --save_directory data/output/search_results/UnansweredQuestions
```

Answer one question:

```bash
uv run python -m src answer "How does paged attention work?" --k 5
```

Generate dataset answers:

```bash
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

Evaluate locally:

```bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/AnsweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

## Performance analysis
The final mandatory retrieval pipeline uses hybrid TF-IDF and BM25 retrieval with Reciprocal Rank Fusion and no cross-encoder reranking.

Measured results on the supplied public vLLM datasets:

Metric	Measured result	Requirement
Full corpus indexing	6.718 seconds	<= 300 seconds
Retrieval of 200 questions	25.014 seconds	<= 90 seconds
Documentation Recall@5	81.00%	>= 80%
Code Recall@5	65.66%	>= 50%
The corpus produced 38,072 indexed chunks with a configured maximum chunk size of 2000 characters.

The cross-encoder reranker was intentionally excluded from the default pipeline after benchmarking showed that its small recall improvement did not justify its substantial retrieval-time cost. Hybrid lexical retrieval alone satisfied both recall thresholds while remaining comfortably within the required throughput limit.

## Design decisions
The index stores exact source text and character offsets so retrieved locations remain directly comparable with the evaluator. Generation is lazy-loaded so retrieval commands do not pay the cost of loading the language model. The context builder resolves retrieved locations back to indexed text and limits prompt size.

## Challenges faced
Important challenges include preserving exact character ranges while using syntax-aware chunking, keeping every source under 2000 characters, matching code-oriented vocabulary with natural-language questions, and grounding a small language model in limited retrieved context.

## Resources
Useful references include Python `ast`, scikit-learn TF-IDF/cosine-similarity documentation, Pydantic documentation, Hugging Face Transformers documentation, and the Qwen model documentation.

AI was used as a learning and review aid for architecture discussion, debugging, explanations of TF-IDF/RAG concepts, and code review. The implementation should be understood and tested by the student before evaluation.
