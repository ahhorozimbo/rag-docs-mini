"""Etapas 1 e 2 do RAG: indexar os pedaços e buscar os mais parecidos com a pergunta."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .chunker import ler_documento, quebrar_em_chunks
from .vetores import TfIdf, cosseno


@dataclass
class Trecho:
    fonte: str
    texto: str


@dataclass
class Resultado:
    fonte: str
    texto: str
    pontuacao: float


class Index:
    """Guarda os trechos dos documentos e seus vetores."""

    def __init__(self) -> None:
        self.trechos: list[Trecho] = []
        self._vetorizador = TfIdf()
        self._vetores: list[dict[str, float]] = []

    def adicionar_texto(self, fonte: str, texto: str) -> int:
        """Adiciona um documento (substituindo uma versão anterior da mesma fonte)."""
        self.trechos = [t for t in self.trechos if t.fonte != fonte]
        novos = [Trecho(fonte, chunk) for chunk in quebrar_em_chunks(texto)]
        self.trechos.extend(novos)
        self._reconstruir()
        return len(novos)

    def adicionar_arquivo(self, caminho: Path) -> int:
        caminho = Path(caminho)
        return self.adicionar_texto(caminho.name, ler_documento(caminho))

    def adicionar_pasta(self, pasta: Path) -> int:
        total = 0
        for caminho in sorted(Path(pasta).iterdir()):
            if caminho.suffix.lower() in {".txt", ".md", ".pdf"}:
                total += self.adicionar_arquivo(caminho)
        return total

    def _reconstruir(self) -> None:
        # O IDF depende de todos os trechos, então recalculamos tudo a cada mudança.
        # Para um mini-projeto isso é rápido; com milhões de trechos seria um banco vetorial.
        textos = [t.texto for t in self.trechos]
        self._vetorizador.ajustar(textos)
        self._vetores = [self._vetorizador.vetorizar(t) for t in textos]

    def buscar(self, pergunta: str, k: int = 3, minimo: float = 0.05) -> list[Resultado]:
        """Devolve os k trechos mais parecidos com a pergunta."""
        vetor_pergunta = self._vetorizador.vetorizar(pergunta)
        if not vetor_pergunta:
            return []
        pontuados = [
            Resultado(t.fonte, t.texto, cosseno(vetor_pergunta, v))
            for t, v in zip(self.trechos, self._vetores)
        ]
        pontuados = [r for r in pontuados if r.pontuacao >= minimo]
        pontuados.sort(key=lambda r: r.pontuacao, reverse=True)
        return pontuados[:k]

    # Persistência: só os trechos são salvos; os vetores são recalculados ao carregar.
    def para_json(self) -> str:
        return json.dumps([asdict(t) for t in self.trechos], ensure_ascii=False)

    @classmethod
    def de_json(cls, conteudo: str) -> "Index":
        index = cls()
        index.trechos = [Trecho(**t) for t in json.loads(conteudo)]
        index._reconstruir()
        return index

    def salvar(self, caminho: Path) -> None:
        Path(caminho).write_text(self.para_json(), encoding="utf-8")

    @classmethod
    def carregar(cls, caminho: Path) -> "Index":
        return cls.de_json(Path(caminho).read_text(encoding="utf-8"))
