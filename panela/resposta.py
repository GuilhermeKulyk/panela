"""Resposta do Claude com citação das receitas encontradas pela busca.

Cada receita vai para o modelo como um bloco `search_result`, com citações ligadas.
Cada parte da receita (cabeçalho, ingredientes, modo de preparo, rendimento) é um bloco
de texto, que é a menor unidade que o Claude cita. A resposta volta com trechos ligados
à receita e à página do livro de onde saíram.

Configuração por variável de ambiente:
    PANELA_MODELO   modelo do Claude (padrão: claude-opus-5-5)
    PANELA_ESFORCO  low | medium | high (padrão: low; pergunta de receita não precisa de mais)

Credencial: o cliente lê ANTHROPIC_API_KEY ou o login feito com `ant auth login`.
"""

from __future__ import annotations

import os

from .extrair import URL_LIVRO

MODELO = os.environ.get("PANELA_MODELO", "claude-opus-5-5")
ESFORCO = os.environ.get("PANELA_ESFORCO", "low")

SISTEMA = """Você é o Panela, um assistente de culinária que responde só com base nas receitas \
do livro "Alimentos Regionais Brasileiros" (Ministério da Saúde, 2ª edição) que vêm junto da pergunta.

- Use apenas as receitas fornecidas. Se nenhuma servir, diga isso com franqueza e não invente receita.
- Responda em português do Brasil, direto e curto: um parágrafo de abertura e, se ajudar, uma lista.
- Quando citar quantidades ou passos, copie do texto da receita, sem arredondar.
- Se uma receita traz um aviso de erro da fonte, repasse o aviso ao usuário."""


def blocos_da_receita(receita: dict) -> dict:
    partes = [p for p in receita["texto"].split("\n\n") if p.strip()]
    return {
        "type": "search_result",
        "source": f"{URL_LIVRO}#page={receita['pagina']}",
        "title": f"{receita['titulo']} (Região {receita['regiao']}, p. {receita['pagina']})",
        "content": [{"type": "text", "text": p} for p in partes],
        "citations": {"enabled": True},
    }


def montar_pedido(pergunta: str, receitas: list[dict]) -> dict:
    """Parâmetros da chamada, separados para poder testar sem gastar API."""
    return {
        "model": MODELO,
        "max_tokens": 4000,
        "system": SISTEMA,
        "output_config": {"effort": ESFORCO},
        # Se o modelo recusar por política, a API tenta outro modelo na mesma chamada.
        "betas": ["server-side-fallback-2026-07-01"],
        "fallbacks": "default",
        "messages": [{
            "role": "user",
            "content": [*(blocos_da_receita(r) for r in receitas),
                        {"type": "text", "text": pergunta}],
        }],
    }


def formatar(resposta, receitas: list[dict]) -> str:
    """Texto da resposta com marcadores [n] e a lista de fontes no fim."""
    if resposta.stop_reason == "refusal":
        return "O modelo recusou esta pergunta."

    corpo, fontes = [], {}  # fontes: índice da receita -> número da nota
    for bloco in resposta.content:
        if bloco.type != "text":
            continue
        corpo.append(bloco.text)
        marcas = set()
        for c in bloco.citations or []:
            if c.type != "search_result_location":
                continue
            marcas.add(fontes.setdefault(c.search_result_index, len(fontes) + 1))
        if marcas:
            corpo.append("".join(f"[{n}]" for n in sorted(marcas)))

    texto = "".join(corpo).strip()
    if resposta.stop_reason == "max_tokens":
        texto += "\n\n(resposta cortada no limite de tokens)"
    if fontes:
        linhas = []
        for indice, numero in fontes.items():
            r = receitas[indice]
            linhas.append(f"[{numero}] {r['titulo']} (Região {r['regiao']}, p. {r['pagina']}) "
                          f"{URL_LIVRO}#page={r['pagina']}")
        texto += "\n\nFontes:\n" + "\n".join(linhas)
    return texto


def responder(pergunta: str, receitas: list[dict]) -> str:
    import anthropic

    cliente = anthropic.Anthropic()
    try:
        resposta = cliente.beta.messages.create(**montar_pedido(pergunta, receitas))
    except (anthropic.AuthenticationError, TypeError) as e:
        # TypeError: o SDK não achou credencial nenhuma e nem chegou a chamar a API.
        if isinstance(e, TypeError) and "authentication method" not in str(e):
            raise
        raise SystemExit("Sem credencial do Claude. Rode `ant auth login` ou defina "
                         "ANTHROPIC_API_KEY. A busca funciona sem isso: python -m panela buscar")
    except anthropic.APIStatusError as e:
        raise SystemExit(f"Erro da API ({e.status_code}): {e.message}")
    uso = resposta.usage
    return (formatar(resposta, receitas) +
            f"\n\n({resposta.model}, {uso.input_tokens} tokens de entrada, "
            f"{uso.output_tokens} de saída)")
