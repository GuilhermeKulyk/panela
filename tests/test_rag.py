"""Testes que rodam sem chave de API e sem baixar o modelo de embeddings."""

from types import SimpleNamespace

import pytest

from rag_receitas.avaliar import medir
from rag_receitas.busca import Buscador, carregar_receitas, rrf, tokens
from rag_receitas.resposta import formatar, montar_pedido


@pytest.fixture(scope="module")
def receitas():
    return carregar_receitas()


def test_extracao_bate_com_o_apendice_d(receitas):
    assert len(receitas) == 111
    assert len({r["id"] for r in receitas}) == 111
    assert all(r["titulo"] and r["tipo"] and r["modo_de_preparo"] for r in receitas)


def test_tipo_em_duas_linhas_fica_inteiro(receitas):
    assert "Desjejum/colação/lanche" in {r["tipo"] for r in receitas}


def test_numeracao_que_recomeca_em_cada_parte(receitas):
    por_id = {r["id"]: r for r in receitas}
    assert por_id["pudim-de-bacuri"]["modo_de_preparo"][1].startswith("Pudim: ")
    assert any(p.startswith("Recheio: ") for p in por_id["empadao-goiano"]["modo_de_preparo"])


def test_erro_do_livro_vem_com_aviso(receitas):
    jenipapo = next(r for r in receitas if r["id"] == "bolo-de-jenipapo")
    assert "Erro da fonte original" in jenipapo["texto"]


def test_tokens_tira_acento_plural_e_palavra_vazia():
    assert tokens("O que eu faço com mandiocas? Você tem receitas?") == ["mandioca"]


def test_bm25_acha_pelo_nome(receitas):
    assert Buscador(receitas).buscar("galinhada com pequi", "bm25", k=1)[0]["id"] == "galinhada-com-pequi"


def test_bm25_nao_devolve_receita_sem_nenhuma_palavra_em_comum(receitas):
    b = Buscador(receitas)
    assert [receitas[i]["id"] for i in b.ranking_bm25("galinhada com pequi")] == ["galinhada-com-pequi"]
    assert b.ranking_bm25("sushi") == []


def test_rrf_soma_pontos_e_nao_premia_quem_ficou_de_fora():
    assert rrf([[0, 1, 2, 3], [2]]) == [2, 0, 1, 3]


def test_medir():
    assert medir(["a", "b", "c"], ["b"]) == (1.0, 0.5)
    assert medir(["a", "b", "c", "d", "e", "f"], ["f"]) == (0.0, 1 / 6)


def test_pedido_tem_um_search_result_por_receita(receitas):
    pedido = montar_pedido("tem receita com pequi?", receitas[:3])
    conteudo = pedido["messages"][0]["content"]
    assert [b["type"] for b in conteudo] == ["search_result"] * 3 + ["text"]
    assert all(b["citations"] == {"enabled": True} for b in conteudo[:3])
    assert pedido["fallbacks"] == "default"


def test_formatar_numera_citacoes_por_receita(receitas):
    cita = lambda i: SimpleNamespace(type="search_result_location", search_result_index=i)
    resposta = SimpleNamespace(stop_reason="end_turn", content=[
        SimpleNamespace(type="thinking"),
        SimpleNamespace(type="text", text="Use a mandioca", citations=[cita(1)]),
        SimpleNamespace(type="text", text=" ou o pequi", citations=[cita(0), cita(1)]),
        SimpleNamespace(type="text", text=".", citations=None),
    ])
    texto = formatar(resposta, receitas[:2])
    assert texto.startswith("Use a mandioca[1] ou o pequi[1][2].")
    assert f"[1] {receitas[1]['titulo']}" in texto and f"[2] {receitas[0]['titulo']}" in texto
