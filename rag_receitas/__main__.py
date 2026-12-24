"""Linha de comando do RAG-Receitas.

    python -m rag_receitas extrair                      # PDF -> data/receitas.jsonl
    python -m rag_receitas indexar                      # embeddings -> data/indice.npz
    python -m rag_receitas buscar "pergunta"            # só a busca, sem chave de API
    python -m rag_receitas perguntar "pergunta"         # busca + resposta do Claude com citação
    python -m rag_receitas avaliar                      # eval da busca (sem chave de API)
"""

import argparse
import sys

from .busca import METODOS


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # acentos no terminal do Windows

    p = argparse.ArgumentParser(prog="rag_receitas", description="RAG de receitas regionais brasileiras")
    sub = p.add_subparsers(dest="comando", required=True)
    sub.add_parser("extrair", help="extrai as receitas do PDF")
    sub.add_parser("indexar", help="gera os embeddings das receitas")
    for nome in ("buscar", "perguntar"):
        s = sub.add_parser(nome)
        s.add_argument("pergunta")
        s.add_argument("-k", type=int, default=5, help="quantas receitas buscar (padrão 5)")
        s.add_argument("-m", "--metodo", choices=METODOS, default="hibrida")
    a = sub.add_parser("avaliar", help="mede a busca com as perguntas de teste")
    a.add_argument("--detalhe", action="store_true", help="mostra cada pergunta que errou")
    args = p.parse_args()

    if args.comando == "extrair":
        from .extrair import main as extrair
        extrair()
    elif args.comando == "indexar":
        from .busca import indexar
        indexar()
    elif args.comando == "buscar":
        from .busca import Buscador
        for n, r in enumerate(Buscador().buscar(args.pergunta, args.metodo, args.k), 1):
            print(f"{n}. {r['titulo']}  (Região {r['regiao']}, p. {r['pagina']})")
    elif args.comando == "perguntar":
        from .busca import Buscador
        from .resposta import responder
        receitas = Buscador().buscar(args.pergunta, args.metodo, args.k)
        print(responder(args.pergunta, receitas))
    elif args.comando == "avaliar":
        from .avaliar import main as avaliar
        avaliar(args.detalhe)


if __name__ == "__main__":
    main()
