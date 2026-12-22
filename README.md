# Panela

RAG (busca + resposta com IA) sobre as 111 receitas do livro **Alimentos Regionais Brasileiros**
(Ministério da Saúde, 2ª ed., 2015). Você pergunta "o que faço com mandioca?" e recebe uma resposta
que cita a receita e a página do livro de onde tirou cada informação.

Projeto de portfólio, feito para ser pequeno de ler e barato de rodar:

- **Busca roda local e de graça.** Embeddings na CPU com [fastembed](https://github.com/qdrant/fastembed) (ONNX), sem GPU, sem conta, sem banco vetorial.
- **Só a resposta final usa API** (Claude), e cada afirmação vem com citação verificável.
- **Avaliação com números.** A busca é medida com 46 perguntas de teste, sem gastar API.

```text
$ python -m panela buscar "o que faço com mandioca?"
1. Pão de macaxeira  (Região Nordeste, p. 190)
2. Doce de pinha com mandioca  (Região Sudeste, p. 302)
3. Monjica de pintado  (Região Centro-Oeste, p. 258)
4. Bolo de mandioca  (Região Centro-Oeste, p. 260)
5. Purê de maracujá  (Região Centro-Oeste, p. 231)
```

## Como funciona

```mermaid
flowchart LR
    PDF[PDF do livro<br/>486 páginas] -->|extrair.py<br/>PyMuPDF, layout| J[receitas.jsonl<br/>111 receitas]
    J -->|embeddinggemma-300m<br/>local, CPU| V[indice.npz<br/>vetores 768d]
    J --> B[BM25<br/>palavras]
    P([pergunta]) --> V & B
    V -->|ranking| R{RRF<br/>fusão}
    B -->|ranking| R
    R -->|top 5| C[Claude<br/>blocos search_result]
    C --> A([resposta com citação<br/>receita + página])
```

1. **Extração** (`panela/extrair.py`): o PDF tem uma receita a cada duas páginas (título numa,
   tabela de ingredientes e modo de preparo na outra). O parser lê a posição de cada linha na página
   para separar as colunas (ingrediente, peso, medida caseira), junta passos que quebram de linha e
   descarta notas de rodapé pelo tamanho da fonte. Os títulos vêm do Apêndice D do livro, porque a
   fonte decorativa das páginas de título não tem mapa de caracteres e sai ilegível no PDF.
2. **Índice** (`panela/busca.py`): cada receita inteira é um documento (nenhuma passa de ~2 mil
   caracteres, então não precisa picar em pedaços). Os vetores ficam numa matriz numpy: com 111
   documentos, multiplicar matriz é instantâneo e um banco vetorial seria peso morto.
3. **Busca**: três métodos para comparar. Vetorial (similaridade de cosseno), BM25 (palavras,
   sem acento e sem plural) e híbrida, que junta os dois rankings com
   [Reciprocal Rank Fusion](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf).
4. **Resposta** (`panela/resposta.py`): as 5 receitas vão ao Claude como blocos
   [`search_result`](https://platform.claude.com/docs/en/build-with-claude/search-results) com
   citações ligadas. Cada parte da receita (ingredientes, preparo, rendimento) é um bloco citável, e
   a resposta volta com `[n]` apontando para a receita e o link da página no PDF.

## Avaliação da busca

46 perguntas escritas à mão em `data/perguntas.jsonl`, cada uma com a receita certa:
**diretas** usam palavras da receita ("galinhada com pequi"); **paráfrases** descrevem sem elas
("pão feito com aipim" → Pão de macaxeira, "refogado de carne com cacto" → palma).

| Método | Todas (n=46) recall@5 / MRR | Diretas (n=20) recall@5 / MRR | Paráfrases (n=26) recall@5 / MRR |
|---|---|---|---|
| Vetorial (embeddings) | 0.98 / 0.92 | 1.00 / 1.00 | 0.96 / 0.85 |
| BM25 (palavras) | 0.93 / 0.82 | 1.00 / 1.00 | 0.88 / 0.68 |
| Híbrida (RRF) | 0.98 / 0.89 | 1.00 / 1.00 | 0.96 / 0.81 |

*recall@5: fração das receitas certas entre as 5 primeiras. MRR: média de 1/posição da primeira
certa (1,00 = sempre em primeiro).*

O que os números dizem:

- **Pergunta com a palavra certa, qualquer método acerta.** A diferença está nas paráfrases: BM25
  não sabe que aipim é mandioca nem que "de origem alemã" lembra cuca.
- **A híbrida não ganhou da vetorial aqui.** O RRF dá o mesmo peso aos dois rankings, e quando o
  BM25 erra ele puxa a receita certa um pouco para baixo. Com 46 perguntas, 0,92 contra 0,89 é
  diferença de uma ou duas perguntas, não um veredito; a híbrida continua como padrão porque
  protege contra nomes próprios e termos raros, onde embedding costuma escorregar.
- **O erro que sobra é de conhecimento, não de busca:** "versão paraibana do baião de dois" é o
  Rubacão, mas o texto da receita não diz isso em lugar nenhum.

Para reproduzir: `python -m panela avaliar --detalhe` (mostra cada pergunta que errou).

## Como rodar

Python 3.12+.

```bash
python -m venv .venv
.venv/Scripts/activate            # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt

python -m panela buscar "pão feito com aipim" -m bm25    # já funciona: sem modelo, sem chave
python -m panela indexar                                 # baixa o modelo (1,2 GB, uma vez) e gera os vetores
python -m panela buscar "o que faço com mandioca?"       # busca híbrida
python -m panela avaliar                                 # tabela acima
pytest                                                   # testes, sem rede e sem chave
```

As receitas já estão extraídas em `data/receitas.jsonl`. Para refazer a extração a partir do PDF
(baixado automaticamente, 31 MB): `python -m panela extrair`.

Para a resposta com citação, precisa de credencial do Claude. **Estado atual:** esta parte está
escrita e coberta por testes com resposta simulada, mas ainda não foi validada contra a API real.

```bash
ant auth login                  # ou defina ANTHROPIC_API_KEY
python -m panela perguntar "o que faço com mandioca?"
```

O modelo padrão é `claude-opus-5-5` com esforço `low`; troque com `PANELA_MODELO` e
`PANELA_ESFORCO`. A chamada usa `fallbacks: "default"`: se o modelo recusar a pergunta por
política, a própria API tenta outro modelo na mesma chamada.

**Recursos:** a busca só por BM25 usa ~30 MB de RAM. Com embeddings, o processo chega a ~860 MB
no pico e fica em ~580 MB; a primeira busca leva ~2 s para carregar o modelo, as seguintes ~20 ms.

## Problemas conhecidos nos dados

O parser não "conserta" o livro; os erros da fonte ficam registrados:

- **Bolo de jenipapo (p. 225):** o modo de preparo impresso no livro é de um pão com queijo e
  orégano, não do bolo da lista de ingredientes. A receita vai para o modelo com um aviso, e o
  Claude é instruído a repassá-lo.
- A introdução do livro fala em 110 receitas; o Apêndice D lista 111 e é o que vale aqui.
- Pequenos erros de digitação do original foram mantidos (ex.: "150 g g" no tomate da p. 419).
- O Rocambole de pinhão (p. 389) não informa rendimento.

## Estrutura

```text
panela/
  extrair.py    PDF -> data/receitas.jsonl
  busca.py      embeddings, BM25, RRF
  resposta.py   chamada ao Claude com search_result e citações
  avaliar.py    recall@5 e MRR por método
  __main__.py   linha de comando
data/
  receitas.jsonl   111 receitas (texto pronto para indexar + campos estruturados)
  perguntas.jsonl  perguntas de teste com a resposta esperada
tests/             testes sem rede
```

## Licenças

- **Código:** MIT (arquivo `LICENSE`).
- **Dados** (`data/receitas.jsonl` e o que for gerado a partir dele): adaptação de
  *Alimentos Regionais Brasileiros*, 2ª ed., Ministério da Saúde, 2015,
  [disponível no BVS](https://bvsms.saude.gov.br/bvs/publicacoes/alimentos_regionais_brasileiros_2ed.pdf),
  licenciado sob [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.pt_BR).
  Os dados seguem na mesma licença: cite a fonte, **sem uso comercial**, e compartilhe derivados
  pela mesma licença.
- **Modelo de embeddings:** [google/embeddinggemma-300m](https://huggingface.co/google/embeddinggemma-300m),
  baixado na hora de indexar (não vem no repositório), sob os termos de uso do Gemma.
