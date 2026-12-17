"""Handler da AWS Lambda: o mesmo RAG, rodando sem servidor.

Dois gatilhos usam esta mesma função:

1. S3: quando um arquivo cai em s3://<bucket>/documentos/, a Lambda baixa o
   arquivo, atualiza o índice e salva em s3://<bucket>/indice/index.json.
2. API Gateway: um POST com {"pergunta": "..."} busca os trechos no índice e
   devolve a resposta em JSON.
"""

import base64
import json
import os
import tempfile
import urllib.parse
from pathlib import Path

from rag import Index
from rag.resposta import responder

BUCKET = os.environ.get("BUCKET", "")
CHAVE_INDICE = "indice/index.json"
PREFIXO_DOCUMENTOS = "documentos/"


def cliente_s3():
    import boto3  # já vem instalado no ambiente da Lambda

    return boto3.client("s3")


def carregar_indice(s3, bucket: str) -> Index:
    try:
        objeto = s3.get_object(Bucket=bucket, Key=CHAVE_INDICE)
    except s3.exceptions.NoSuchKey:
        return Index()
    return Index.de_json(objeto["Body"].read().decode("utf-8"))


def ao_receber_arquivo(registro: dict, s3) -> dict:
    bucket = registro["s3"]["bucket"]["name"]
    chave = urllib.parse.unquote_plus(registro["s3"]["object"]["key"])
    if not chave.startswith(PREFIXO_DOCUMENTOS):
        return {"ignorado": chave}

    index = carregar_indice(s3, bucket)
    with tempfile.TemporaryDirectory() as pasta:  # na Lambda, só /tmp aceita escrita
        destino = Path(pasta) / Path(chave).name
        s3.download_file(bucket, chave, str(destino))
        total = index.adicionar_arquivo(destino)
    s3.put_object(
        Bucket=bucket,
        Key=CHAVE_INDICE,
        Body=index.para_json().encode("utf-8"),
        ContentType="application/json",
    )
    return {"indexado": chave, "trechos": total}


def resposta_http(status: int, corpo: dict) -> dict:
    return {
        "statusCode": status,
        "headers": {"Content-Type": "application/json; charset=utf-8"},
        "body": json.dumps(corpo, ensure_ascii=False),
    }


def ao_receber_pergunta(evento: dict, s3) -> dict:
    corpo = evento.get("body") or "{}"
    if evento.get("isBase64Encoded"):
        corpo = base64.b64decode(corpo).decode("utf-8")
    try:
        pergunta = json.loads(corpo).get("pergunta", "").strip()
    except (json.JSONDecodeError, AttributeError):
        return resposta_http(400, {"erro": "Envie um JSON como {\"pergunta\": \"...\"}"})
    if not pergunta:
        return resposta_http(400, {"erro": "O campo 'pergunta' está vazio"})

    index = carregar_indice(s3, BUCKET)
    trechos = index.buscar(pergunta)
    return resposta_http(
        200,
        {
            "pergunta": pergunta,
            "resposta": responder(pergunta, trechos),
            "fontes": sorted({t.fonte for t in trechos}),
        },
    )


def lambda_handler(evento: dict, contexto=None, s3=None) -> dict:
    s3 = s3 or cliente_s3()
    registros = evento.get("Records") or []
    if registros and "s3" in registros[0]:
        return {"resultados": [ao_receber_arquivo(r, s3) for r in registros]}
    return ao_receber_pergunta(evento, s3)
