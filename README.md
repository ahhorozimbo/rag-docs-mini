# rag-docs-mini

Um **RAG (Retrieval-Augmented Generation)** pequeno, escrito em Python puro para estudo. Você faz uma pergunta e ele responde usando os seus documentos. Também vem pronto para rodar como **função AWS Lambda**.

> Projeto de estudo. Os documentos de exemplo são de uma empresa fictícia.

## Como funciona

```
 documentos ──► 1. quebrar em trechos ──► 2. virar vetores ──► índice
                                                                 │
 pergunta ──► vira vetor ──► busca os trechos mais parecidos ◄───┘
                                     │
                                     ▼
                3. Claude gera a resposta usando só esses trechos
```

| Etapa | Arquivo | O que faz |
|---|---|---|
| Ler e quebrar | `rag/chunker.py` | Lê `.txt`, `.md` e `.pdf` e divide em janelas de 50 palavras, com 10 de sobreposição |
| Vetorizar | `rag/vetores.py` | Usa TF-IDF (peso maior para palavras raras) e compara com similaridade do cosseno |
| Indexar e buscar | `rag/index.py` | Guarda os trechos, devolve os *k* mais parecidos com a pergunta e salva em JSON |
| Responder | `rag/resposta.py` | Manda pergunta e trechos para o Claude e pede uma resposta com a fonte citada |
| Rodar na nuvem | `lambda_function.py` | Handler para gatilho do S3 (indexar) e do API Gateway (perguntar) |

### Por que TF-IDF e não embeddings?

Em produção, a etapa 2 usa *embeddings*: vetores gerados por um modelo, que entendem sinônimos ("carro" fica perto de "automóvel"). Aqui usei TF-IDF para o projeto rodar **sem baixar modelos e sem custo**. A mecânica é a mesma: texto vira vetor e a busca acha os vetores mais próximos. Trocar por embeddings mexe só em `rag/vetores.py`.

## Rodando na sua máquina

```bash
pip install -r requirements.txt
python cli.py indexar docs_exemplo
python cli.py perguntar "Posso dividir minhas férias?"
```

Sem credencial da API, o programa mostra os trechos encontrados. Para gerar a resposta com o Claude, entre com `ant auth login` ou defina `ANTHROPIC_API_KEY`.

Testes (18, sem rede e sem AWS):

```bash
python -m pytest
```

## Rodando na AWS (Lambda + S3 + API Gateway)

```
 upload em s3://BUCKET/documentos/ ──► Lambda indexa ──► s3://BUCKET/indice/index.json
 POST /perguntar {"pergunta": "..."} ──► API Gateway ──► Lambda busca e responde
```

1. Crie um bucket S3 e uma função Lambda em Python 3.12.
2. Gere o pacote: `pip install pypdf anthropic -t pacote/ && cp -r rag lambda_function.py pacote/`. Compacte a pasta `pacote/` em um zip e envie para a função.
3. Na Lambda, defina as variáveis `BUCKET` e `ANTHROPIC_API_KEY`. Dê à função permissão de leitura e escrita no bucket.
4. Gatilho 1: evento do S3 *ObjectCreated* com o prefixo `documentos/`.
5. Gatilho 2: uma API HTTP no API Gateway apontando para a função.

O `boto3` já vem no ambiente da Lambda. Nos testes, o S3 é simulado em memória (`tests/test_rag.py`).

## Próximos passos

- Trocar o TF-IDF por embeddings e guardar os vetores em um banco vetorial (ex.: pgvector)
- Quebrar os trechos por parágrafo em vez de por número de palavras
- Extrair texto de PDFs escaneados com OCR
