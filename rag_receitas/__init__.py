"""RAG-Receitas: RAG enxuto sobre as receitas do livro "Alimentos Regionais Brasileiros"."""

from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DADOS = RAIZ / "data"
RECEITAS = DADOS / "receitas.jsonl"
INDICE = DADOS / "indice.npz"
