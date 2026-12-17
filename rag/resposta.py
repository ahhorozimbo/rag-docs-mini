"""Etapa 3 do RAG: gerar a resposta com o Claude, usando só os trechos encontrados."""

import os

from .index import Resultado

MODELO = "claude-opus-5-5"

INSTRUCOES = (
    "Você responde perguntas usando apenas os trechos de documentos fornecidos. "
    "Se a resposta não estiver nos trechos, diga que não encontrou essa informação "
    "nos documentos. Cite a fonte entre colchetes, por exemplo [ferias.md]. "
    "Responda em português, em no máximo 4 frases."
)


def montar_prompt(pergunta: str, trechos: list[Resultado]) -> str:
    blocos = "\n\n".join(f"[{t.fonte}]\n{t.texto}" for t in trechos)
    return f"Trechos dos documentos:\n\n{blocos}\n\nPergunta: {pergunta}"


def resposta_sem_ia(pergunta: str, trechos: list[Resultado]) -> str:
    """Modo offline: mostra os trechos encontrados, sem gerar texto."""
    if not trechos:
        return "Não encontrei nada sobre isso nos documentos."
    linhas = ["(modo sem IA: estes são os trechos mais relevantes)"]
    for t in trechos:
        linhas.append(f"- [{t.fonte}] ({t.pontuacao:.2f}) {t.texto[:200]}...")
    return "\n".join(linhas)


def credenciais_disponiveis() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def responder(pergunta: str, trechos: list[Resultado], usar_ia: bool | None = None) -> str:
    """Gera a resposta. Sem SDK ou sem credencial, cai no modo sem IA."""
    if not trechos:
        return "Não encontrei nada sobre isso nos documentos."
    if usar_ia is None:
        usar_ia = credenciais_disponiveis()
    if not usar_ia:
        return resposta_sem_ia(pergunta, trechos)

    try:
        import anthropic
    except ImportError:
        return resposta_sem_ia(pergunta, trechos)

    client = anthropic.Anthropic()
    try:
        resposta = client.beta.messages.create(
            model=MODELO,
            max_tokens=1024,
            system=INSTRUCOES,
            # Se o modelo principal recusar, a API tenta um modelo reserva na mesma chamada.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": montar_prompt(pergunta, trechos)}],
        )
    except anthropic.AuthenticationError:
        return "Credencial inválida: confira a ANTHROPIC_API_KEY."
    except anthropic.RateLimitError:
        return "Limite de uso atingido. Tente de novo em instantes."
    except anthropic.APIConnectionError:
        return "Sem conexão com a API. " + resposta_sem_ia(pergunta, trechos)
    except anthropic.APIStatusError as erro:
        return f"Erro da API ({erro.status_code}): {erro.message}"

    if resposta.stop_reason == "refusal":
        return "O modelo recusou responder essa pergunta."
    return "".join(b.text for b in resposta.content if b.type == "text").strip()
