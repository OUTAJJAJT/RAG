*This project has been created as part of the 42 curriculum by hiouzddo.*

# RAG against the machine

## Description
This project implements a Retrieval-Augmented Generation pipeline over the supplied vLLM repository. It indexes source files, retrieves relevant source spans with TF-IDF, augments a prompt with those spans, and generates grounded answers with `Qwen/Qwen3-0.6B`.

## System architecture
`FileLoader -> Python/Markdown Chunkers -> Indexer -> TF-IDF Retriever -> SearchService -> ContextBuilder -> QwenGenerator`.

Pydantic models validate the JSON exchanged between retrieval, evaluation, and generation stages. The implementation uses service classes and abstract interfaces to keep the project object-oriented.

## Chunking strategy
Python files are parsed with `ast` so top-level functions and classes form natural boundaries. Oversized nodes are split to guarantee a maximum source length of 2000 characters. Markdown/text files prefer paragraph boundaries and fall back to the configured maximum size.

## Retrieval method
The lexical index uses TF-IDF with unigram and bigram features. Queries are transformed with the fitted vocabulary and ranked by cosine similarity. Search results expose exact corpus paths and character spans.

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
  --k 10 \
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
Measure indexing time, retrieval throughput, and recall on the provided datasets. The project target is indexing within five minutes, retrieval of 200 questions within 90 seconds, recall@5 of at least 80% for documentation questions and 50% for code questions. Record measured results here after running the official datasets.

## Design decisions
The index stores exact source text and character offsets so retrieved locations remain directly comparable with the evaluator. Generation is lazy-loaded so retrieval commands do not pay the cost of loading the language model. The context builder resolves retrieved locations back to indexed text and limits prompt size.

## Challenges faced
Important challenges include preserving exact character ranges while using syntax-aware chunking, keeping every source under 2000 characters, matching code-oriented vocabulary with natural-language questions, and grounding a small language model in limited retrieved context.

## Resources
Useful references include Python `ast`, scikit-learn TF-IDF/cosine-similarity documentation, Pydantic documentation, Hugging Face Transformers documentation, and the Qwen model documentation.

AI was used as a learning and review aid for architecture discussion, debugging, explanations of TF-IDF/RAG concepts, and code review. The implementation should be understood and tested by the student before evaluation.
