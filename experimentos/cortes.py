"""Experimento: o jeito de cortar as receitas (chunking) muda a qualidade da busca?

Compara cinco cortes com as mesmas 46 perguntas da avaliação. Quando uma receita vira vários
pedaços, ela vale a nota do seu melhor pedaço. Não usa API.

Uso: python -m experimentos.cortes
"""

import sys

import numpy as np
from rank_bm25 import BM25Okapi

from rag_receitas.avaliar import carregar_perguntas, medir
from rag_receitas.busca import carregar_receitas, com_nota, modelo_embedding, normalizar, prefixo_pergunta, rrf, tokens


def secoes(r):
    return [p for p in r["texto"].split("\n\n") if p.strip()]


def janelas(r, tamanho=300, sobra=60):
    t = r["texto"]
    return [t[i:i + tamanho] for i in range(0, max(1, len(t) - sobra), tamanho - sobra)]


CORTES = {
    "receita inteira": lambda r: [(r["titulo"], r["texto"])],
    "por seção, sem título": lambda r: [("none", s) for s in secoes(r)[1:]],
    "por seção, com título": lambda r: [(r["titulo"], s) for s in secoes(r)],
    "300 caracteres, sem título": lambda r: [("none", j) for j in janelas(r)],
    "300 caracteres, com título": lambda r: [(r["titulo"], j) for j in janelas(r)],
}


def por_receita(notas, donos, n):
    melhor = np.full(n, -np.inf)
    np.maximum.at(melhor, donos, notas)
    return melhor


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    receitas, perguntas = carregar_receitas(), carregar_perguntas()
    ids, n = [r["id"] for r in receitas], len(receitas)
    modelo = modelo_embedding()
    q = normalizar(np.array(list(modelo.embed([prefixo_pergunta(p["pergunta"]) for p in perguntas])), dtype=np.float32))
    print("| Corte | Pedaços | Tamanho mediano | Vetorial recall@5 / MRR | BM25 | Híbrida |\n|---|---|---|---|---|---|")
    for nome, cortar in CORTES.items():
        pedacos = [(i, titulo, texto) for i, r in enumerate(receitas) for titulo, texto in cortar(r)]
        donos = np.array([i for i, *_ in pedacos])
        v = normalizar(np.array(list(modelo.embed([f"title: {t} | text: {x}" for _, t, x in pedacos])), dtype=np.float32))
        bm = BM25Okapi([tokens(x if t == "none" or t in x else f"{t} {x}") for _, t, x in pedacos])
        placar = {"v": [], "b": [], "h": []}
        for p, vetor in zip(perguntas, q):
            rv = np.argsort(-por_receita(v @ vetor, donos, n), kind="stable").tolist()
            rb = com_nota(por_receita(bm.get_scores(tokens(p["pergunta"])), donos, n))
            for chave, r in (("v", rv), ("b", rb), ("h", rrf([rv, rb]))):
                placar[chave].append(medir([ids[i] for i in r], p["esperadas"]))
        c = {k: "{:.2f} / {:.2f}".format(*np.mean(x, axis=0)) for k, x in placar.items()}
        print(f"| {nome} | {len(pedacos)} | {int(np.median([len(x) for *_, x in pedacos]))} | {c['v']} | {c['b']} | {c['h']} |")


if __name__ == "__main__":
    main()
