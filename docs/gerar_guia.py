"""Gera docs/guia-de-estudo.pdf a partir do HTML, com as figuras calculadas do índice real.

Precisa do índice (python -m rag_receitas indexar), do Chrome e de internet (fontes).
Outro caminho para o Chrome: variável de ambiente CHROME.

Uso: python docs/gerar_guia.py
"""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pymupdf

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))
from rag_receitas import INDICE  # noqa: E402
from rag_receitas.busca import carregar_receitas  # noqa: E402

CHROME = os.environ.get("CHROME", r"C:\Program Files\Google\Chrome\Application\chrome.exe")
TINTA, CINZA, LINHA, FUNDO = "#191919", "#666666", "#b9b9b4", "#f4f3ef"
AZUL, LARANJA, NEUTRO = "#257de0", "#f47230", "#a9a9a4"
PONTA = ('<defs><marker id="p" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" '
         f'orient="auto"><path d="M0 0 8 4 0 8z" fill="{TINTA}"/></marker></defs>')


def caixa(x, y, l, a, titulo, linhas=(), forte=False):
    cor, texto, apoio = (TINTA, "#fff", "#ddd") if forte else (FUNDO, TINTA, CINZA)
    meio, topo = x + l / 2, y + a / 2 - 7.5 * len(linhas) + 5
    s = f'<rect x="{x}" y="{y}" width="{l}" height="{a}" fill="{cor}"/>'
    s += f'<text x="{meio}" y="{topo}" text-anchor="middle" font-size="14.5" font-weight="700" fill="{texto}">{titulo}</text>'
    for k, t in enumerate(linhas):
        s += f'<text x="{meio}" y="{topo + 17 + 15 * k}" text-anchor="middle" font-size="12" fill="{apoio}">{t}</text>'
    return s


def seta(*pontos):
    caminho = " ".join(f"{x},{y}" for x, y in pontos)
    return f'<polyline points="{caminho}" fill="none" stroke="{TINTA}" stroke-width="1.6" marker-end="url(#p)"/>'


def fluxo():
    s = caixa(0, 25, 140, 70, "Pergunta", ["o que faço com", "mandioca?"]) + seta((142, 60), (176, 60))
    s += caixa(180, 25, 140, 70, "Busca", ["entre 111 receitas"]) + seta((322, 60), (356, 60))
    s += caixa(360, 25, 150, 70, "Pedido", ["pergunta +", "5 receitas"]) + seta((512, 60), (546, 60))
    s += caixa(550, 25, 150, 70, "Resposta", ["com receita e página"], True)
    for x, t in ((250, "Retrieval"), (435, "Augmented"), (625, "Generation")):
        s += f'<text x="{x}" y="15" text-anchor="middle" font-size="12" font-weight="600" fill="{CINZA}">{t}</text>'
    return f'<svg viewBox="0 0 700 100" role="img" aria-label="Pergunta, busca, pedido e resposta">{PONTA}{s}</svg>'


def mapa():
    def rotulo(y, t):
        return f'<text x="0" y="{y}" font-size="13" font-weight="700" fill="{TINTA}">{t}</text>'

    s = rotulo(14, "Preparo: roda uma vez")
    s += caixa(0, 28, 130, 62, "PDF do livro", ["486 páginas"]) + seta((132, 59), (176, 59))
    s += caixa(180, 28, 150, 62, "receitas.jsonl", ["111 receitas"])
    s += seta((332, 48), (416, 48)) + caixa(420, 28, 280, 40, "Vetores (768 números cada)")
    s += seta((332, 74), (375, 74), (375, 98), (416, 98)) + caixa(420, 78, 280, 40, "Índice de palavras (BM25)")
    s += f'<line x1="0" x2="700" y1="142" y2="142" stroke="{LINHA}"/>' + rotulo(168, "Pergunta: roda toda vez")
    s += caixa(0, 206, 100, 50, "Pergunta")
    s += seta((102, 220), (122, 220), (122, 204), (146, 204)) + seta((102, 242), (122, 242), (122, 258), (146, 258))
    s += caixa(150, 184, 150, 40, "Busca vetorial") + caixa(150, 238, 150, 40, "Busca BM25")
    s += seta((302, 204), (324, 204), (324, 224), (346, 224)) + seta((302, 258), (324, 258), (324, 240), (346, 240))
    s += caixa(350, 206, 90, 50, "RRF", ["junta as duas"]) + seta((442, 231), (476, 231))
    s += caixa(480, 206, 80, 50, "Claude", ["5 receitas"]) + seta((562, 231), (586, 231))
    s += caixa(590, 206, 110, 50, "Resposta", ["com citação"], True)
    return f'<svg viewBox="0 0 700 282" role="img" aria-label="Fases de preparo e de pergunta">{PONTA}{s}</svg>'


def mapa_receitas():
    """As 111 receitas em 2D (PCA dos embeddings). Pães e bolos em destaque; o resto em cinza."""
    receitas, v = carregar_receitas(), np.load(INDICE)["vetores"]
    x = v - v.mean(0)
    u, d, _ = np.linalg.svd(x, full_matrices=False)
    p = u[:, :2] * d[:2]
    # O sinal de cada eixo do PCA é arbitrário: fixa doces à esquerda e pães em cima.
    if p[[r["tipo"] == "Sobremesa" for r in receitas], 0].mean() > 0:
        p[:, 0] *= -1
    if p[[r["titulo"].startswith("Pão") for r in receitas], 1].mean() < 0:
        p[:, 1] *= -1

    larg, alt, m = 700, 390, 22
    mn, mx = p.min(0), p.max(0)
    pos = [(m + (a - mn[0]) / (mx[0] - mn[0]) * (larg - 2 * m),
            alt - m - 8 - (b - mn[1]) / (mx[1] - mn[1]) * (alt - 2 * m - 34)) for a, b in p]
    fundo = frente = nomes = ""
    rotulos = {"Pão de macaxeira": (9, 4, "start"), "Pão de batata-doce": (9, 12, "start"), "Bolo de mandioca": (0, -10, "middle"),
               "Feijoada nordestina": (0, -9, "middle"), "Geleia de caqui": (0, 17, "middle"), "Molho de nectarina": (9, 4, "start"),
               "Frango com ora-pro-nóbis": (10, 19, "middle"), "Pizza de rúcula": (9, 4, "start"),
               "Pierogui": (9, 4, "start"), "Salada de maxixe": (0, 17, "middle")}
    for r, (a, b) in zip(receitas, pos):
        t = r["titulo"]
        if t.startswith("Pão"):
            frente += f'<circle cx="{a:.1f}" cy="{b:.1f}" r="5.5" fill="{AZUL}" stroke="#fff" stroke-width="2"/>'
        elif t.startswith("Bolo"):
            frente += f'<rect x="{a - 4.8:.1f}" y="{b - 4.8:.1f}" width="9.6" height="9.6" fill="{LARANJA}" stroke="#fff" stroke-width="2"/>'
        else:
            fundo += f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4" fill="{NEUTRO}" stroke="#fff"/>'
        if t in rotulos:
            dx, dy, lado = rotulos[t]
            nomes += (f'<text x="{a + dx:.1f}" y="{b + dy:.1f}" text-anchor="{lado}" font-size="11.5" fill="{TINTA}" '
                      f'stroke="#fff" stroke-width="3" paint-order="stroke">{t}</text>')
    legenda = (f'<circle cx="{m}" cy="10" r="5" fill="{AZUL}"/><text x="{m + 11}" y="14" font-size="12.5" fill="{TINTA}">Pães</text>'
               f'<rect x="{m + 62}" y="5" width="10" height="10" fill="{LARANJA}"/><text x="{m + 78}" y="14" font-size="12.5" fill="{TINTA}">Bolos</text>'
               f'<circle cx="{m + 138}" cy="10" r="4" fill="{NEUTRO}"/><text x="{m + 148}" y="14" font-size="12.5" fill="{TINTA}">Outras receitas</text>')
    eixo = (f'<text x="{m}" y="{alt}" font-size="12.5" font-weight="700" fill="{CINZA}">← mais doces</text>'
            f'<text x="{larg - m}" y="{alt}" text-anchor="end" font-size="12.5" font-weight="700" fill="{CINZA}">mais salgadas →</text>')
    return (f'<svg viewBox="0 0 {larg} {alt + 6}" role="img" aria-label="Mapa das 111 receitas em duas dimensões">'
            f'{legenda}{fundo}{frente}{nomes}{eixo}</svg>')


def imprimir(html: str, pdf: Path) -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        fonte = Path(tmp) / "guia.html"
        fonte.write_text(html, encoding="utf-8")
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--generate-pdf-document-outline",
                        f"--user-data-dir={tmp}/perfil", "--virtual-time-budget=15000", f"--print-to-pdf={pdf}", fonte.as_uri()],
                       check=True, capture_output=True, timeout=120)


def main() -> None:
    pdf = AQUI / "guia-de-estudo.pdf"
    html = (AQUI / "guia-de-estudo.html").read_text(encoding="utf-8")
    for chave, figura in (("FLUXO", fluxo()), ("MAPA", mapa()), ("PCA", mapa_receitas())):
        html = html.replace("{{" + chave + "}}", figura)

    imprimir(html, pdf)  # 1ª passada: descobre em que página cai cada capítulo
    titulos = dict(re.findall(r'<h2 id="(c\d+)"[^>]*>(.*?)</h2>', html))
    with pymupdf.open(pdf) as doc:
        paginas = {c: next(i + 1 for i in range(1, len(doc)) if doc[i].search_for(t)) for c, t in titulos.items()}
    html = re.sub(r'<span data-pg="(c\d+)"></span>', lambda m: f"<span>{paginas[m[1]]}</span>", html)
    imprimir(html, pdf)

    with pymupdf.open(pdf) as doc:
        print(f"{pdf.name}: {len(doc)} páginas, {pdf.stat().st_size / 1024:.0f} KB; capítulos {paginas}")


if __name__ == "__main__":
    main()
