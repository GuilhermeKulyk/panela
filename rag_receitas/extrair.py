"""Extrai as receitas do livro "Alimentos Regionais Brasileiros" (Ministério da Saúde, 2015).

O livro é distribuído sob CC BY-NC-SA 4.0. Cada receita ocupa duas páginas:
a da esquerda tem o título e a foto; a da direita tem a tabela de ingredientes,
a informação nutricional e o modo de preparo. A saída é data/receitas.jsonl,
uma receita por linha.

Uso: python -m rag_receitas extrair
"""

from __future__ import annotations

import json
import re
import unicodedata
import urllib.request
from dataclasses import dataclass

import pymupdf as fitz

from . import DADOS, RECEITAS

URL_LIVRO = "https://bvsms.saude.gov.br/bvs/publicacoes/alimentos_regionais_brasileiros_2ed.pdf"
PDF = DADOS / "bruto" / "alimentos_regionais_brasileiros_2ed.pdf"

# Seções do sumário: (primeira página impressa, região, categoria). A categoria é a do
# alimento regional que a receita usa. A página impressa é a página do PDF menos 1.
SECOES = [
    (17, "Norte", None), (19, "Norte", "Frutas"), (75, "Norte", "Hortaliças"),
    (85, "Norte", "Leguminosas"), (86, "Norte", "Tubérculos, raízes e cereais"),
    (91, "Norte", "Farinhas e preparações"), (99, "Norte", "Ervas, condimentos e temperos"),
    (105, "Nordeste", None), (107, "Nordeste", "Frutas"), (152, "Nordeste", "Hortaliças"),
    (171, "Nordeste", "Leguminosas"), (182, "Nordeste", "Tubérculos, raízes e cereais"),
    (192, "Nordeste", "Farinhas derivadas da mandioca"),
    (193, "Nordeste", "Ervas, condimentos e temperos"),
    (199, "Centro-Oeste", None), (201, "Centro-Oeste", "Frutas"),
    (244, "Centro-Oeste", "Hortaliças"), (256, "Centro-Oeste", "Tubérculos, raízes e cereais"),
    (264, "Centro-Oeste", "Ervas, condimentos e temperos"),
    (273, "Sudeste", None), (275, "Sudeste", "Frutas"), (306, "Sudeste", "Hortaliças"),
    (348, "Sudeste", "Leguminosas"), (354, "Sudeste", "Tubérculos, raízes e cereais"),
    (360, "Sudeste", "Ervas, condimentos e temperos"),
    (363, "Sul", None), (365, "Sul", "Frutas"), (396, "Sul", "Hortaliças"),
    (417, "Sul", "Leguminosas"), (420, "Sul", "Tubérculos, raízes e cereais"),
    (428, "Sul", "Ervas, condimentos e temperos"),
    (437, None, None),
]

# Erros do próprio livro, conferidos à mão. O aviso entra no texto da receita para o
# modelo não repetir o erro como se fosse verdade.
AVISOS = {
    225: "Atenção: no livro, o modo de preparo desta receita não corresponde aos "
         "ingredientes (descreve um pão com queijo e orégano). Erro da fonte original.",
}


@dataclass
class Linha:
    x0: float
    y0: float
    x1: float
    y1: float
    texto: str
    tam_inicial: float  # corpo da fonte do primeiro trecho (nota de rodapé começa com ~5 pt)

    @property
    def yc(self) -> float:
        return (self.y0 + self.y1) / 2


def baixar_livro() -> None:
    if PDF.exists():
        return
    PDF.parent.mkdir(parents=True, exist_ok=True)
    print(f"Baixando o livro de {URL_LIVRO} ...")
    urllib.request.urlretrieve(URL_LIVRO, PDF)


def linhas_da_pagina(pagina: fitz.Page) -> list[Linha]:
    """Linhas de texto na ordem do arquivo, com a caixa de cada uma."""
    saida = []
    for bloco in pagina.get_text("dict")["blocks"]:
        for linha in bloco.get("lines", []):
            texto = "".join(s["text"] for s in linha["spans"]).strip()
            if texto:
                saida.append(Linha(*linha["bbox"], texto, linha["spans"][0]["size"]))
    return saida


def achar(linhas: list[Linha], padrao: str) -> Linha | None:
    for linha in linhas:
        if re.match(padrao, linha.texto, re.IGNORECASE):
            return linha
    return None


def secao_da_pagina(pagina_pdf: int) -> tuple[str | None, str | None]:
    impressa = pagina_pdf - 1
    regiao = categoria = None
    for inicio, reg, cat in SECOES:
        if impressa >= inicio:
            regiao, categoria = reg, cat
    return regiao, categoria


def ler_apendice_d(doc: fitz.Document) -> dict[int, str]:
    """Títulos das receitas, lidos do Apêndice D ("Lista de preparações selecionadas").

    Na página de cada receita o título usa uma fonte decorativa sem mapa Unicode,
    e o texto extraído sai embaralhado. O apêndice traz todos os títulos em texto
    normal, cada um seguido da página do PDF onde a receita começa.
    """
    inicio = next(i for i in range(doc.page_count - 1, 0, -1)
                  if "Apêndice D" in doc[i].get_text() and "Lista de preparações" in doc[i].get_text())
    titulos: dict[int, str] = {}
    for i in range(inicio, doc.page_count):
        texto = doc[i].get_text()
        if i > inicio and "Apêndice E" in texto:
            break
        linhas = [l.strip() for l in texto.splitlines() if l.strip()]
        lendo = False  # a lista só começa depois do cabeçalho "Página"
        for atual, seguinte in zip(linhas, linhas[1:]):
            if atual == "Página":
                lendo = True
            elif lendo and not atual.isdigit() and not atual.startswith("Região") \
                    and seguinte.isdigit():
                titulos[int(seguinte)] = atual
    return titulos


def slug(texto: str) -> str:
    sem_acento = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", sem_acento.lower()).strip("-")


def juntar(linhas: list[Linha]) -> str:
    return " ".join(l.texto for l in sorted(linhas, key=lambda l: (round(l.y0), l.x0)))


def ler_tabela(linhas: list[Linha], cab_ing: Linha, cab_peso: Linha, cab_medida: Linha,
               limite_y: float) -> list[dict]:
    """Lê a tabela Ingredientes | Peso bruto | Medida caseira, incluindo Rendimento e Porção.

    Os nomes ficam alinhados à esquerda com o cabeçalho e podem quebrar em duas
    linhas. Cada valor (peso ou medida) vai para o nome mais próximo na vertical.
    """
    fronteira_valor = (cab_peso.x1 + cab_medida.x0) / 2
    direita = cab_medida.x1 + 15
    na_tabela = [l for l in linhas if cab_ing.y1 < l.y0 < limite_y and l.x0 < direita]

    # Nome é o que fica à esquerda da coluna de peso. Texto justificado pode partir o nome
    # em pedaços na mesma linha ("Vinagre", "de", "vinho"), por isso não basta olhar a margem.
    na_coluna_nome = [l for l in na_tabela if l.x0 < cab_peso.x0 - 8]
    nomes = sorted(na_coluna_nome, key=lambda l: (l.y0, l.x0))
    valores = [l for l in na_tabela if l.x0 >= cab_peso.x0 - 8]

    # Agrupa nomes quebrados em mais de uma linha (entrelinha ~10 pt; entre itens ~15 pt).
    grupos: list[list[Linha]] = []
    for linha in nomes:
        if grupos and linha.y0 - grupos[-1][-1].y0 < 12:
            grupos[-1].append(linha)
        else:
            grupos.append([linha])

    itens = [{"nome": juntar(g), "y": sum(l.yc for l in g) / len(g), "peso": [], "medida": []}
             for g in grupos]
    for valor in valores:
        if not itens:
            break
        alvo = min(itens, key=lambda it: abs(it["y"] - valor.yc))
        coluna = "peso" if (valor.x0 + valor.x1) / 2 < fronteira_valor else "medida"
        alvo[coluna].append(valor)

    return [{"nome": it["nome"], "peso": juntar(it["peso"]), "medida": juntar(it["medida"])}
            for it in itens]


def ler_passos(linhas: list[Linha], cab_modo: Linha) -> tuple[list[str], str]:
    """Junta o texto abaixo de MODO DE PREPARO e separa em passos 1., 2., 3. ..."""
    rodape = 670  # o número da página fica perto de y = 690
    texto = " ".join(l.texto for l in linhas
                     if cab_modo.y1 < l.y0 < rodape and l.tam_inicial >= 7)  # sem notas de rodapé
    texto = re.sub(r"\s+", " ", texto).strip()

    dica = ""
    m = re.search(r"\b(Dicas?|Observaç(?:ão|ões)|Obs\.)\s*:", texto)
    if m:
        texto, dica = texto[: m.start()].strip(), texto[m.start():].strip()

    # Aceita "N." só se N for o próximo número da sequência, para não cortar "a 180. graus".
    # A numeração pode recomeçar em 1 numa nova parte ("Recheio: 1. Cozinhar ...").
    rotulo_parte = r"\s*([A-ZÀ-Ú][\wÀ-ú ’'-]{1,30}):$"
    passos, esperado, inicio_atual, prefixo = [], 1, None, ""
    for m in re.finditer(r"(?<!\S)(\d{1,2})\.\s", texto):
        n = int(m.group(1))
        if n != esperado:
            recomeco = (n == 1 and inicio_atual is not None and
                        re.search(rotulo_parte, texto[inicio_atual: m.start()].strip()))
            if not recomeco:
                continue
        if inicio_atual is None:  # texto antes do passo 1, ex.: "Massa:"
            parte = re.search(rotulo_parte, texto[: m.start()].strip())
            prefixo = f"{parte.group(1)}: " if parte else ""
        else:
            anterior = texto[inicio_atual: m.start()].strip()
            parte = re.search(rotulo_parte, anterior) if n == 1 else None
            if parte:  # leva o rótulo da parte para o primeiro passo dela
                anterior = anterior[: parte.start()].strip()
            passos.append(prefixo + anterior)
            prefixo = f"{parte.group(1)}: " if parte else ""
        inicio_atual, esperado = m.end(), n + 1
    if inicio_atual is not None:
        passos.append(prefixo + texto[inicio_atual:].strip())
    elif texto:
        passos.append(texto)
    return passos, dica


def ler_kcal(linhas: list[Linha]) -> str:
    rotulo = achar(linhas, r"valor energ")
    if not rotulo:
        return ""
    for l in linhas:
        if abs(l.yc - rotulo.yc) < 3 and l.x0 > rotulo.x1 and re.search(r"kcal", l.texto, re.I):
            return re.sub(r"\s*kcal", " kcal", l.texto, flags=re.I).strip()
    return ""


def ler_receita(pagina: fitz.Page) -> dict:
    linhas = linhas_da_pagina(pagina)
    cab_ing = achar(linhas, r"^Ingredientes$")
    cab_peso = achar(linhas, r"^Peso bruto")
    cab_medida = achar(linhas, r"^Medida caseira")
    cab_modo = achar(linhas, r"^MODO DE PREPARO")
    cab_tipo = achar(linhas, r"^TIPO DE PREPARA")

    tabela = ler_tabela(linhas, cab_ing, cab_peso, cab_medida, cab_modo.y0)
    especiais = {}
    for item in list(tabela):
        rotulo = re.match(r"^(Rendimento|Porção)\s*:?\s*$", item["nome"], re.I)
        if rotulo:
            especiais[rotulo.group(1).lower()] = " / ".join(
                v for v in (item["peso"], item["medida"]) if v)
            tabela.remove(item)

    tipo = ""
    if cab_tipo:
        # O valor pode quebrar em duas linhas: "DESJEJUM/COLAÇÃO/" + "LANCHE".
        abaixo = sorted((l for l in linhas if cab_tipo.y0 + 5 < l.y0 < cab_tipo.y1 + 35
                         and abs(l.x0 - cab_tipo.x0) < 5 and l.texto.isupper()),
                        key=lambda l: l.y0)
        tipo = re.sub(r"/\s+", "/", " ".join(l.texto for l in abaixo)).capitalize()

    passos, dica = ler_passos(linhas, cab_modo)
    return {
        "tipo": tipo,
        "ingredientes": tabela,
        "modo_de_preparo": passos,
        "dica": dica,
        "rendimento": especiais.get("rendimento", ""),
        "porcao": especiais.get("porção", especiais.get("porcao", "")),
        "kcal_porcao": ler_kcal(linhas),
    }


def eh_secao(nome: str) -> bool:
    """Linha sem quantidade e curta é título de parte da receita, não ingrediente."""
    return len(nome.split()) <= 4 and " para " not in f" {nome} "


def texto_da_receita(r: dict) -> str:
    """Texto corrido da receita: é o que vira embedding e o que o Claude lê."""
    cab = [f"Receita: {r['titulo']}"]
    meta = [f"Região {r['regiao']}" if r["regiao"] else "",
            f"Seção do livro: {r['secao']}" if r["secao"] else "", r["tipo"]]
    cab.append(" | ".join(m for m in meta if m))
    ing = []
    for i in r["ingredientes"]:
        qtd = " / ".join(v for v in (i["peso"], i["medida"]) if v)
        if not qtd and eh_secao(i["nome"]):
            ing.append(f"{i['nome']}:")  # ex.: "Massa:", "Recheio:", "Calda:"
        else:
            ing.append(f"- {i['nome']}" + (f": {qtd}" if qtd else ""))
    passos = [f"{n}. {p}" for n, p in enumerate(r["modo_de_preparo"], 1)]
    rodape = []
    if r["rendimento"]:
        rodape.append(f"Rendimento: {r['rendimento']}.")
    if r["porcao"]:
        rodape.append(f"Porção: {r['porcao']}.")
    if r["kcal_porcao"]:
        rodape.append(f"Valor energético por porção: {r['kcal_porcao']}.")
    partes = ["\n".join(cab), "Ingredientes:\n" + "\n".join(ing),
              "Modo de preparo:\n" + "\n".join(passos)]
    if r.get("aviso"):
        partes.append(r["aviso"])
    if r["dica"]:
        partes.append(r["dica"])
    if rodape:
        partes.append(" ".join(rodape))
    return "\n\n".join(partes)


def extrair() -> list[dict]:
    baixar_livro()
    doc = fitz.open(PDF)
    titulos = ler_apendice_d(doc)
    receitas, vistos = [], set()
    for i in range(1, doc.page_count):
        texto = doc[i].get_text()
        if "Medida caseira" not in texto or not re.search(r"MODO DE PREPARO", texto):
            continue
        if "NOME DA PREPARAÇÃO" in texto:  # página-modelo da ficha técnica
            continue
        pagina_titulo = i  # o título fica na página anterior: índice i-1, ou seja, página i contando de 1
        if pagina_titulo not in titulos:
            raise ValueError(f"Receita da página {pagina_titulo} não está no Apêndice D")
        titulo = titulos.pop(pagina_titulo)
        regiao, secao = secao_da_pagina(pagina_titulo)
        r = {"id": "", "titulo": titulo, "regiao": regiao, "secao": secao,
             "pagina": pagina_titulo, **ler_receita(doc[i])}
        if pagina_titulo in AVISOS:
            r["aviso"] = AVISOS[pagina_titulo]
        base = slug(titulo) or f"receita-{pagina_titulo}"
        r["id"] = base if base not in vistos else f"{base}-{pagina_titulo}"
        vistos.add(r["id"])
        r["texto"] = texto_da_receita(r)
        receitas.append(r)

    if titulos:
        raise ValueError(f"Receitas do Apêndice D que não achei no livro: {titulos}")
    RECEITAS.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in receitas), encoding="utf-8")
    return receitas


def main() -> None:
    receitas = extrair()
    problemas = [r for r in receitas
                 if len(r["ingredientes"]) < 2 or not r["modo_de_preparo"] or not r["titulo"]]
    print(f"{len(receitas)} receitas salvas em {RECEITAS}")
    for r in problemas:
        print(f"  ATENÇÃO p.{r['pagina']} {r['titulo']!r}: "
              f"{len(r['ingredientes'])} ingredientes, {len(r['modo_de_preparo'])} passos")


if __name__ == "__main__":
    main()
