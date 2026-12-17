"""Transforma texto em vetores (TF-IDF) e compara vetores (similaridade do cosseno).

Em produção, esta etapa usaria *embeddings* de um modelo de linguagem, que
capturam o significado (ex.: "carro" fica perto de "automóvel"). O TF-IDF
captura só palavras em comum, mas a mecânica é a mesma: texto vira vetor e a
busca acha os vetores mais parecidos com o da pergunta.
"""

import math
import re
import unicodedata
from collections import Counter

STOPWORDS = set(
    """a o as os um uma uns umas de da do das dos em na no nas nos por para pra
    com sem e ou que se ao aos à às é ser são foi era está estão ter tem têm
    como mais menos muito já não sim isso esse essa este esta eu você ele ela
    nós eles elas seu sua seus suas meu minha qual quais quando onde sobre
    entre até também só pelo pela pelos pelas lhe deve devem pode podem
    """.split()
)


def normalizar(texto: str) -> str:
    """Minúsculas e sem acentos, para "Férias" e "ferias" virarem a mesma palavra."""
    sem_acento = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return sem_acento.lower()


STOPWORDS_NORMALIZADAS = {normalizar(p) for p in STOPWORDS}


def tokenizar(texto: str) -> list[str]:
    palavras = re.findall(r"[a-z0-9]+", normalizar(texto))
    return [p for p in palavras if p not in STOPWORDS_NORMALIZADAS and len(p) > 1]


class TfIdf:
    """Vetorizador TF-IDF simples, com vetores esparsos (dict palavra -> peso)."""

    def __init__(self) -> None:
        self.idf: dict[str, float] = {}

    def ajustar(self, documentos: list[str]) -> None:
        """Calcula o IDF: palavras raras no conjunto recebem peso maior."""
        total = len(documentos)
        frequencia_doc = Counter()
        for doc in documentos:
            frequencia_doc.update(set(tokenizar(doc)))
        self.idf = {
            palavra: math.log((1 + total) / (1 + freq)) + 1
            for palavra, freq in frequencia_doc.items()
        }

    def vetorizar(self, texto: str) -> dict[str, float]:
        contagem = Counter(tokenizar(texto))
        vetor = {
            palavra: qtd * self.idf[palavra]
            for palavra, qtd in contagem.items()
            if palavra in self.idf
        }
        norma = math.sqrt(sum(peso * peso for peso in vetor.values()))
        if norma == 0:
            return {}
        return {palavra: peso / norma for palavra, peso in vetor.items()}


def cosseno(a: dict[str, float], b: dict[str, float]) -> float:
    """Similaridade entre dois vetores já normalizados: 0 = nada a ver, 1 = idênticos."""
    if len(a) > len(b):
        a, b = b, a
    return sum(peso * b.get(palavra, 0.0) for palavra, peso in a.items())
