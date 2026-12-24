# RAG-Receitas

Ask a cooking question, get an answer that cites the recipe and the page it came from. RAG
(retrieval-augmented generation) over the 111 recipes in **Alimentos Regionais Brasileiros**, a
486-page cookbook of Brazilian regional food published by the Ministry of Health (*receitas* is
Portuguese for *recipes*).

- **Search runs locally and costs nothing.** CPU embeddings with [fastembed](https://github.com/qdrant/fastembed) (ONNX): no GPU, no account, no vector database.
- **Only the final answer calls an API** (Claude), with citations enabled so claims can be checked against the book.
- **Design choices are measured.** Three retrieval methods and five chunking strategies, compared on the same 46 questions.

```text
$ python -m rag_receitas buscar "o que faço com mandioca?"     # "what can I make with cassava?"
1. Pão de macaxeira  (Região Nordeste, p. 190)
2. Doce de pinha com mandioca  (Região Sudeste, p. 302)
3. Monjica de pintado  (Região Centro-Oeste, p. 258)
4. Bolo de mandioca  (Região Centro-Oeste, p. 260)
5. Purê de maracujá  (Região Centro-Oeste, p. 231)
```

(*Macaxeira* and *aipim* are regional names for *mandioca*, cassava.)

The data, the questions and the code comments are in Portuguese, because the source book is. There
is also a [study guide (PDF, in Portuguese)](docs/guia-de-estudo.pdf) that explains every step of
the project from scratch.

## How it works

```mermaid
flowchart LR
    PDF[Cookbook PDF<br/>486 pages] -->|extrair.py<br/>PyMuPDF, layout| J[receitas.jsonl<br/>111 recipes]
    J -->|embeddinggemma-300m<br/>local, CPU| V[indice.npz<br/>768-d vectors]
    J --> B[BM25<br/>keywords]
    P([question]) --> V & B
    V -->|ranking| R{RRF<br/>fusion}
    B -->|ranking| R
    R -->|top 5| C[Claude<br/>search_result blocks]
    C --> A([answer with citations<br/>recipe + page])
```

1. **Extraction** (`rag_receitas/extrair.py`). Each recipe spans two pages: a title page, then a
   page with the ingredient table and the method. The parser uses the position of each line to
   rebuild the columns (ingredient, weight, household measure), joins wrapped steps and drops
   footnotes by font size. Titles come from an appendix, because the decorative font on the title
   pages has no character map and extracts as garbage.
2. **Index** (`rag_receitas/busca.py`). One recipe is one chunk. Vectors live in a numpy matrix:
   with 111 documents, exact search is one matrix multiplication.
3. **Search.** Vector (cosine similarity), BM25 (accents and simple plurals normalized) and hybrid,
   which merges both rankings with
   [Reciprocal Rank Fusion](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf).
4. **Answer** (`rag_receitas/resposta.py`). The top 5 recipes go to Claude as
   [`search_result`](https://platform.claude.com/docs/en/build-with-claude/search-results) blocks
   with citations enabled. Citations are rendered as `[n]` markers that link to the PDF page.

## Retrieval evaluation

46 questions in `data/perguntas.jsonl`, each labeled with the correct recipe. **Direct** questions
reuse words from the recipe. **Paraphrases** describe it in other words, such as "beef stew with
cactus" for a dish the book calls *palma*.

| Method | All (n=46)<br>recall@5 / MRR | Direct (n=20)<br>recall@5 / MRR | Paraphrases (n=26)<br>recall@5 / MRR |
|---|---|---|---|
| Vector (embeddings) | 0.98 / 0.92 | 1.00 / 1.00 | 0.96 / 0.85 |
| BM25 (keywords) | 0.93 / 0.82 | 1.00 / 1.00 | 0.88 / 0.68 |
| Hybrid (RRF) | 0.98 / 0.90 | 1.00 / 1.00 | 0.96 / 0.83 |

*recall@5: share of the correct recipes found in the top 5. MRR: mean of 1/rank of the first
correct one (1.00 = always first).*

- **Every method handles direct questions.** Paraphrases separate them: BM25 cannot know that
  *aipim* and *macaxeira* are the same root.
- **Hybrid did not beat plain vector search here.** It ranked the right recipe higher on 2
  questions, lower on 3, and tied on 41. It stays the default as a hedge for proper names and rare
  terms, which this test set does not prove.
- **The one remaining miss is a knowledge gap.** "The Paraíba version of *baião de dois*" is
  Rubacão, but the recipe text never says so.

**Limits.** The test set is small, so one question can move the second decimal. The questions were
written by an AI assistant with the recipe list in view, which makes them easier than real ones.
Only retrieval is measured; answer quality is not evaluated yet.

Reproduce with `python -m rag_receitas avaliar --detalhe`, which also lists every miss.

## Chunking experiment

Does splitting the recipes help? Same questions, five strategies. When a recipe becomes several
chunks, its best chunk counts.

| Chunking | Chunks | Vector<br>recall@5 / MRR | BM25<br>recall@5 / MRR | Hybrid<br>recall@5 / MRR |
|---|---|---|---|---|
| **Whole recipe (used here)** | 111 | 0.98 / 0.92 | 0.93 / 0.82 | 0.98 / 0.90 |
| By section, no title | 338 | 0.89 / 0.82 | 0.79 / 0.70 | 0.83 / 0.79 |
| By section, title in every chunk | 449 | 0.96 / 0.88 | 0.91 / 0.82 | 0.98 / 0.87 |
| 300 characters, no title | 506 | 0.96 / 0.88 | 0.91 / 0.85 | 0.96 / 0.89 |
| 300 characters, title in every chunk | 506 | 0.95 / 0.90 | 0.91 / 0.83 | 0.98 / 0.91 |

Splitting by section without the title hurts most, because a bare "method" block no longer says
which dish it belongs to. Whole recipes match the best alternative within noise and are the simplest
option. The longest recipe is 775 tokens, well under the embedding model's 2,048-token limit.

Reproduce with `python -m experimentos.cortes` (about 3 minutes on CPU, no API calls).

## Getting started

Requires Python 3.12+.

```bash
python -m venv .venv
.venv/Scripts/activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python -m rag_receitas buscar "pão feito com aipim" -m bm25   # search: works right away, no model, no key
python -m rag_receitas indexar                                # index: downloads the model once (1.2 GB)
python -m rag_receitas buscar "o que faço com mandioca?"      # hybrid search
python -m rag_receitas avaliar                                # evaluate: the first table above
pytest                                                        # no network, no key
```

The extracted recipes are already in `data/receitas.jsonl`. To rebuild them from the PDF (31 MB,
downloaded automatically), run `python -m rag_receitas extrair`.

Cited answers need Claude credentials:

```bash
ant auth login                    # or set ANTHROPIC_API_KEY
python -m rag_receitas perguntar "o que faço com mandioca?"   # ask
```

> **Status:** the answer step is written and covered by tests with a mocked response, but it has not
> been run against the live API yet.

The default model is `claude-opus-5-5` at `low` effort; override with `RAG_MODELO` and
`RAG_ESFORCO`. Requests set `fallbacks: "default"`, so if the model declines a question for safety
reasons, the API can retry it on another model within the same call.

**Footprint:** BM25 alone uses about 30 MB of RAM. With embeddings the process peaks at about 860 MB
and settles near 580 MB. The first search takes about 2 s to load the model, later ones about 20 ms.

## Known issues in the source book

The parser does not silently fix the book:

- **Bolo de jenipapo (p. 225):** the printed method belongs to a cheese and oregano bread, not to
  the cake in the ingredient list. The recipe carries a warning, and Claude is instructed to pass
  it on.
- The introduction mentions 110 recipes. Appendix D lists 111, and all of them were extracted.
- Typos are kept as printed (for example "150 g g" on p. 419).
- Rocambole de pinhão (p. 389) has no yield.

## Project layout

```text
rag_receitas/
  extrair.py       PDF -> data/receitas.jsonl
  busca.py         embeddings, BM25, RRF
  resposta.py      Claude call with search_result blocks and citations
  avaliar.py       recall@5 and MRR per method
  __main__.py      command line
experimentos/
  cortes.py        chunking experiment
data/
  receitas.jsonl   111 recipes (indexable text + structured fields)
  perguntas.jsonl  test questions with expected recipes
docs/              study guide (PDF, its HTML source and build script)
tests/             offline tests
```

Built with [Claude Code](https://claude.com/claude-code).

## Licenses

- **Code:** MIT (see `LICENSE`).
- **Data and study guide** (`data/receitas.jsonl`, `docs/guia-de-estudo.*` and anything derived from
  the recipes): adapted from *Alimentos Regionais Brasileiros*, 2nd ed., Ministério da Saúde, 2015
  ([PDF](https://bvsms.saude.gov.br/bvs/publicacoes/alimentos_regionais_brasileiros_2ed.pdf)),
  under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Attribution required,
  **no commercial use**, share alike.
- **Embedding model:** [google/embeddinggemma-300m](https://huggingface.co/google/embeddinggemma-300m),
  downloaded when you build the index and not included in this repository, under the Gemma terms of
  use.
