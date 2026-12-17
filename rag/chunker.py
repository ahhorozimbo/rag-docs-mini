"""Etapa 1 do RAG: ler documentos e quebrar o texto em pedaços (chunks)."""

from pathlib import Path

EXTENSOES_TEXTO = {".txt", ".md"}


def ler_documento(caminho: Path) -> str:
    """Lê .txt, .md ou .pdf e devolve o texto puro."""
    caminho = Path(caminho)
    sufixo = caminho.suffix.lower()
    if sufixo in EXTENSOES_TEXTO:
        return caminho.read_text(encoding="utf-8")
    if sufixo == ".pdf":
        from pypdf import PdfReader  # import aqui: só quem lê PDF precisa do pypdf

        leitor = PdfReader(str(caminho))
        return "\n".join(pagina.extract_text() or "" for pagina in leitor.pages)
    raise ValueError(f"Formato não suportado: {caminho.name}")


def quebrar_em_chunks(texto: str, tamanho: int = 50, sobreposicao: int = 10) -> list[str]:
    """Divide o texto em janelas de `tamanho` palavras.

    A sobreposição evita que uma frase importante fique cortada bem na
    fronteira entre dois pedaços.
    """
    if tamanho <= 0:
        raise ValueError("tamanho precisa ser positivo")
    if not 0 <= sobreposicao < tamanho:
        raise ValueError("sobreposicao precisa ficar entre 0 e tamanho - 1")

    palavras = texto.split()
    if not palavras:
        return []

    passo = tamanho - sobreposicao
    chunks = []
    for inicio in range(0, len(palavras), passo):
        chunks.append(" ".join(palavras[inicio : inicio + tamanho]))
        if inicio + tamanho >= len(palavras):
            break
    return chunks
