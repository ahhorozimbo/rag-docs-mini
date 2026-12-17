import io
import json
from pathlib import Path

import pytest

from rag import Index
from rag.chunker import quebrar_em_chunks
from rag.resposta import montar_prompt, responder
from rag.vetores import TfIdf, cosseno, tokenizar

DOCS = Path(__file__).resolve().parent.parent / "docs_exemplo"


# ---------- chunker ----------

def test_chunks_tem_sobreposicao():
    texto = " ".join(f"p{i}" for i in range(100))
    chunks = quebrar_em_chunks(texto, tamanho=40, sobreposicao=10)
    assert len(chunks) == 3
    assert chunks[0].split()[-10:] == chunks[1].split()[:10]
    assert chunks[-1].split()[-1] == "p99"


def test_texto_vazio_nao_gera_chunk():
    assert quebrar_em_chunks("   ") == []


def test_parametros_invalidos():
    with pytest.raises(ValueError):
        quebrar_em_chunks("a b c", tamanho=5, sobreposicao=5)


# ---------- vetores ----------

def test_tokenizar_remove_acentos_e_stopwords():
    assert tokenizar("As Férias do colaborador") == ["ferias", "colaborador"]


def test_cosseno_de_textos_iguais_e_1_e_diferentes_e_0():
    tfidf = TfIdf()
    tfidf.ajustar(["gato preto", "carro azul"])
    a = tfidf.vetorizar("gato preto")
    assert cosseno(a, a) == pytest.approx(1.0)
    assert cosseno(a, tfidf.vetorizar("carro azul")) == 0.0


# ---------- busca ----------

@pytest.fixture
def index():
    idx = Index()
    idx.adicionar_pasta(DOCS)
    return idx


@pytest.mark.parametrize(
    "pergunta, fonte_esperada",
    [
        ("Quantos dias de férias eu tenho?", "ferias.md"),
        ("Qual o valor do auxílio home office?", "home-office.md"),
        ("A empresa paga curso de idiomas?", "beneficios.md"),
        ("Com quanta antecedência peço as férias?", "ferias.md"),
    ],
)
def test_busca_acha_o_documento_certo(index, pergunta, fonte_esperada):
    resultados = index.buscar(pergunta)
    assert resultados, pergunta
    assert resultados[0].fonte == fonte_esperada


def test_pergunta_sem_relacao_nao_traz_nada(index):
    assert index.buscar("receita de bolo de cenoura") == []


def test_reindexar_mesma_fonte_substitui(index):
    antes = len(index.trechos)
    index.adicionar_texto("ferias.md", "texto novo e curto sobre ferias")
    assert len([t for t in index.trechos if t.fonte == "ferias.md"]) == 1
    assert len(index.trechos) < antes


def test_salvar_e_carregar(index, tmp_path):
    caminho = tmp_path / "indice.json"
    index.salvar(caminho)
    recarregado = Index.carregar(caminho)
    pergunta = "auxílio home office"
    assert recarregado.buscar(pergunta)[0].texto == index.buscar(pergunta)[0].texto


# ---------- resposta ----------

def test_prompt_inclui_fonte_e_pergunta(index):
    trechos = index.buscar("férias")
    prompt = montar_prompt("Quantos dias?", trechos)
    assert "[ferias.md]" in prompt and "Pergunta: Quantos dias?" in prompt


def test_resposta_sem_ia(index):
    trechos = index.buscar("vale-refeição")
    texto = responder("vale-refeição?", trechos, usar_ia=False)
    assert "beneficios.md" in texto


def test_resposta_sem_trechos():
    assert "Não encontrei" in responder("qualquer", [], usar_ia=False)


# ---------- Lambda (com um S3 falso em memória) ----------

class S3Falso:
    class exceptions:
        class NoSuchKey(Exception):
            pass

    def __init__(self, arquivos=None):
        self.arquivos = dict(arquivos or {})

    def get_object(self, Bucket, Key):
        if Key not in self.arquivos:
            raise self.exceptions.NoSuchKey(Key)
        return {"Body": io.BytesIO(self.arquivos[Key])}

    def put_object(self, Bucket, Key, Body, ContentType=None):
        self.arquivos[Key] = Body

    def download_file(self, Bucket, Key, Filename):
        Path(Filename).write_bytes(self.arquivos[Key])


def evento_s3(chave):
    return {"Records": [{"s3": {"bucket": {"name": "meu-bucket"}, "object": {"key": chave}}}]}


def test_lambda_indexa_arquivo_e_responde():
    import lambda_function

    s3 = S3Falso({"documentos/ferias.md": (DOCS / "ferias.md").read_bytes()})
    saida = lambda_function.lambda_handler(evento_s3("documentos/ferias.md"), s3=s3)
    assert saida["resultados"][0]["trechos"] > 0
    assert "indice/index.json" in s3.arquivos

    evento = {"body": json.dumps({"pergunta": "Quantos dias de férias?"})}
    resposta = lambda_function.lambda_handler(evento, s3=s3)
    corpo = json.loads(resposta["body"])
    assert resposta["statusCode"] == 200
    assert corpo["fontes"] == ["ferias.md"]


def test_lambda_ignora_arquivo_fora_da_pasta():
    import lambda_function

    saida = lambda_function.lambda_handler(evento_s3("outra/coisa.md"), s3=S3Falso())
    assert saida["resultados"][0] == {"ignorado": "outra/coisa.md"}


def test_lambda_pergunta_vazia_da_400():
    import lambda_function

    resposta = lambda_function.lambda_handler({"body": "{}"}, s3=S3Falso())
    assert resposta["statusCode"] == 400
