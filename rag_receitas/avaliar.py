"""Avaliação da busca: qual método acha a receita certa para cada pergunta de teste.

As perguntas ficam em data/perguntas.jsonl, cada uma com a(s) receita(s) esperada(s):
- "direta": usa as palavras da própria receita ("galinhada com pequi").
- "parafrase": descreve sem as palavras dela ("pão feito com aipim" -> Pão de macaxeira).

Métricas, sem chamar API nenhuma:
- recall@5: fração das receitas esperadas que aparecem entre as 5 primeiras.
- MRR: média de 1/posição da primeira receita esperada (1 = sempre em primeiro).
"""

from __future__ import annotations

import json

from . import DADOS
from .busca import METODOS, Buscador

PERGUNTAS = DADOS / "perguntas.jsonl"
K = 5


def carregar_perguntas() -> list[dict]:
    with open(PERGUNTAS, encoding="utf-8") as f:
        return [json.loads(linha) for linha in f if linha.strip()]


def medir(ids_ranqueados: list[str], esperadas: list[str]) -> tuple[float, float]:
    topo = ids_ranqueados[:K]
    recall = sum(e in topo for e in esperadas) / len(esperadas)
    posicao = next((i for i, r in enumerate(ids_ranqueados, 1) if r in esperadas), None)
    return recall, (1 / posicao if posicao else 0.0)


def avaliar(buscador: Buscador, perguntas: list[dict]) -> dict:
    """{metodo: {grupo: (recall, mrr, n)}} e a lista de erros por método."""
    ids = [r["id"] for r in buscador.receitas]
    resultado, erros = {}, {m: [] for m in METODOS}
    for metodo in METODOS:
        por_grupo: dict[str, list[tuple[float, float]]] = {}
        for p in perguntas:
            ranking = [ids[i] for i in buscador.ranking(p["pergunta"], metodo)]
            recall, rr = medir(ranking, p["esperadas"])
            for grupo in (p["tipo"], "todas"):
                por_grupo.setdefault(grupo, []).append((recall, rr))
            if recall < 1:
                erros[metodo].append((p["pergunta"], p["esperadas"], ranking[:K]))
        resultado[metodo] = {g: (sum(r for r, _ in v) / len(v), sum(m for _, m in v) / len(v), len(v))
                             for g, v in por_grupo.items()}
    return {"metricas": resultado, "erros": erros}


def tabela(metricas: dict) -> str:
    grupos = [("todas", "Todas"), ("direta", "Diretas"), ("parafrase", "Paráfrases")]
    n = {g: metricas[METODOS[0]][g][2] for g, _ in grupos}
    cab = "| Método | " + " | ".join(f"{nome} (n={n[g]}) recall@{K} / MRR" for g, nome in grupos) + " |"
    linhas = [cab, "|---|" + "---|" * len(grupos)]
    nomes = {"vetorial": "Vetorial (embeddings)", "bm25": "BM25 (palavras)", "hibrida": "Híbrida (RRF)"}
    for metodo in METODOS:
        celulas = [f"{metricas[metodo][g][0]:.2f} / {metricas[metodo][g][1]:.2f}" for g, _ in grupos]
        linhas.append(f"| {nomes[metodo]} | " + " | ".join(celulas) + " |")
    return "\n".join(linhas)


def main(detalhe: bool = False) -> None:
    saida = avaliar(Buscador(), carregar_perguntas())
    print(tabela(saida["metricas"]))
    if detalhe:
        for metodo, erros in saida["erros"].items():
            print(f"\n## Erros: {metodo} ({len(erros)})")
            for pergunta, esperadas, topo in erros:
                print(f"- {pergunta!r}: esperava {esperadas}, veio {topo}")
