"""Busca nas receitas: vetorial (embeddings locais), BM25 (palavras) e híbrida (as duas juntas).

Os embeddings rodam na sua máquina com fastembed (ONNX, sem GPU, sem conta, sem custo).
Com 111 receitas, uma matriz numpy resolve a busca vetorial: não precisa de banco vetorial.

Uso:
    python -m rag_receitas indexar
    python -m rag_receitas buscar "o que faço com mandioca?"
"""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi

from . import INDICE, RECEITAS

MODELO_EMBEDDING = "google/embeddinggemma-300m"
METODOS = ("vetorial", "bm25", "hibrida")

def sem_acento(texto: str) -> str:
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()


# Palavras que aparecem em quase toda pergunta e não ajudam a achar receita.
PARADAS = {sem_acento(p) for p in """
a o e as os um uma uns umas de da do das dos em no na nos nas ao aos à às com sem para pra por
que se ou mais menos como qual quais quero queria fazer faço fazê posso tenho tem algo alguma
algum me eu você voce receita receitas prato pratos tipo bem muito pouco sobre isso esse essa
""".split()}


def tokens(texto: str) -> list[str]:
    """Minúsculas, sem acento, sem palavras vazias e com um plural simples cortado."""
    palavras = re.findall(r"[a-z0-9]+", sem_acento(texto.lower()))
    return [p[:-1] if len(p) > 4 and p.endswith("s") else p
            for p in palavras if p not in PARADAS]


def carregar_receitas() -> list[dict]:
    with open(RECEITAS, encoding="utf-8") as f:
        return [json.loads(linha) for linha in f]


@lru_cache(maxsize=1)
def modelo_embedding():
    from fastembed import TextEmbedding  # import tardio: BM25 funciona sem baixar o modelo

    return TextEmbedding(MODELO_EMBEDDING)


def normalizar(m: np.ndarray) -> np.ndarray:
    return m / np.linalg.norm(m, axis=-1, keepdims=True)


# O embeddinggemma foi treinado com estes prefixos; o fastembed não os coloca sozinho.
def prefixo_documento(receita: dict) -> str:
    return f"title: {receita['titulo']} | text: {receita['texto']}"


def prefixo_pergunta(pergunta: str) -> str:
    return f"task: search result | query: {pergunta}"


def indexar(receitas: list[dict] | None = None) -> None:
    receitas = receitas or carregar_receitas()
    textos = [prefixo_documento(r) for r in receitas]
    vetores = normalizar(np.array(list(modelo_embedding().embed(textos)), dtype=np.float32))
    np.savez(INDICE, ids=np.array([r["id"] for r in receitas]), vetores=vetores,
             modelo=np.array(MODELO_EMBEDDING))
    print(f"{len(receitas)} receitas indexadas em {INDICE} ({vetores.shape[1]} dimensões)")


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion: cada ranking dá 1/(k + posição) pontos a quem aparece nele."""
    pontos: dict[int, float] = {}
    for ranking in rankings:
        for posicao, i in enumerate(ranking, start=1):
            pontos[i] = pontos.get(i, 0.0) + 1 / (k + posicao)
    return sorted(pontos, key=pontos.get, reverse=True)


def com_nota(notas: np.ndarray) -> list[int]:
    """Ranking só de quem tem nota maior que zero. Sem isso, as receitas que o BM25 não achou
    entrariam na fusão pela ordem do arquivo, que não quer dizer nada."""
    return [i for i in np.argsort(-notas, kind="stable").tolist() if notas[i] > 0]


class Buscador:
    def __init__(self, receitas: list[dict] | None = None):
        self.receitas = receitas or carregar_receitas()
        self.bm25 = BM25Okapi([tokens(r["texto"]) for r in self.receitas])
        self._vetores: np.ndarray | None = None

    @property
    def vetores(self) -> np.ndarray:
        if self._vetores is None:
            if not INDICE.exists():
                raise SystemExit("Índice não encontrado. Rode antes: python -m rag_receitas indexar")
            dados = np.load(INDICE)
            ids = [r["id"] for r in self.receitas]
            if str(dados["modelo"]) != MODELO_EMBEDDING or list(dados["ids"]) != ids:
                raise SystemExit("O índice está desatualizado. Rode: python -m rag_receitas indexar")
            self._vetores = dados["vetores"]
        return self._vetores

    def ranking_vetorial(self, pergunta: str) -> list[int]:
        q = normalizar(np.array(next(iter(modelo_embedding().embed([prefixo_pergunta(pergunta)]))),
                                dtype=np.float32))
        return np.argsort(-(self.vetores @ q)).tolist()

    def ranking_bm25(self, pergunta: str) -> list[int]:
        return com_nota(self.bm25.get_scores(tokens(pergunta)))

    def ranking_hibrido(self, pergunta: str) -> list[int]:
        return rrf([self.ranking_vetorial(pergunta), self.ranking_bm25(pergunta)])

    def ranking(self, pergunta: str, metodo: str = "hibrida") -> list[int]:
        return {"vetorial": self.ranking_vetorial, "bm25": self.ranking_bm25,
                "hibrida": self.ranking_hibrido}[metodo](pergunta)

    def buscar(self, pergunta: str, metodo: str = "hibrida", k: int = 5) -> list[dict]:
        return [self.receitas[i] for i in self.ranking(pergunta, metodo)[:k]]
