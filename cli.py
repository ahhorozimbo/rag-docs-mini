"""Uso pela linha de comando.

    python cli.py indexar docs_exemplo
    python cli.py perguntar "Quantos dias de férias eu tenho?"
"""

import argparse
import sys
from pathlib import Path

from rag import Index
from rag.resposta import responder

ARQUIVO_INDICE = Path("indice.json")


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Mini RAG sobre seus documentos")
    sub = parser.add_subparsers(dest="comando", required=True)

    p_indexar = sub.add_parser("indexar", help="lê uma pasta e cria o índice")
    p_indexar.add_argument("pasta", type=Path)

    p_perguntar = sub.add_parser("perguntar", help="faz uma pergunta aos documentos")
    p_perguntar.add_argument("pergunta")
    p_perguntar.add_argument("-k", type=int, default=3, help="quantos trechos usar")
    p_perguntar.add_argument("--sem-ia", action="store_true", help="só mostra os trechos")

    args = parser.parse_args(argv)

    if args.comando == "indexar":
        index = Index()
        total = index.adicionar_pasta(args.pasta)
        index.salvar(ARQUIVO_INDICE)
        print(f"{total} trechos indexados em {ARQUIVO_INDICE}")
        return 0

    if not ARQUIVO_INDICE.exists():
        print("Rode primeiro: python cli.py indexar <pasta>")
        return 1
    index = Index.carregar(ARQUIVO_INDICE)
    trechos = index.buscar(args.pergunta, k=args.k)
    print(responder(args.pergunta, trechos, usar_ia=False if args.sem_ia else None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
