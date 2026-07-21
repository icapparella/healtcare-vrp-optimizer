"""
Cliente unificado de LLM.

Dois providers: Groq (padrão — grátis, rápido, sem cartão de crédito) e
um fallback `template` que não chama API nenhuma — serve pra CI e demo
offline.

Em provider="auto" a escolha é Groq se `GROQ_API_KEY` estiver configurada,
senão cai pro Template.

Toda resposta gerada é logada se `LLMConfig.log_path` for informado —
por convenção, o app e o script de experimentos usam outputs/llm_calls.jsonl.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional


logger = logging.getLogger(__name__)

Provider = Literal["groq", "template", "auto"]


@dataclass
class LLMConfig:
    provider: Provider = "auto"
    model: Optional[str] = None     # ex: "llama-3.1-8b-instant"
    temperature: float = 0.3        # baixa: queremos respostas consistentes para saúde
    max_tokens: int = 1024
    log_path: Optional[Path] = None  # se setado, persiste cada prompt/resposta
    api_key: Optional[str] = None    # opcional: sobrescreve variável de ambiente


class LLMClient:
    """Cliente unificado. Resolve o provider efetivo na construção."""

    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig()
        self.effective_provider = self._resolve_provider(self.config.provider)
        logger.info("LLMClient inicializado com provider=%s", self.effective_provider)

    @staticmethod
    def _resolve_provider(requested: Provider) -> Provider:
        if requested == "auto":
            if os.getenv("GROQ_API_KEY"):
                return "groq"
            return "template"
        if requested not in ("groq", "template"):
            logger.warning(
                "Provider desconhecido %r (só existem 'groq' e 'template'). "
                "Caindo para 'template'.", requested,
            )
            return "template"
        return requested

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Gera uma resposta. Roteia para o provider efetivo e registra log."""
        if self.effective_provider == "groq":
            response = self._call_groq(system_prompt, user_prompt)
        else:
            response = self._call_template(system_prompt, user_prompt)
        self._log(system_prompt, user_prompt, response)
        return response

    # --- backends ---------------------------------------------------------

    def _call_groq(self, system_prompt: str, user_prompt: str) -> str:
        """
        Chama a API do Groq (OpenAI-compatible).

        Groq é um provedor gratuito de LLMs open-source (Llama, Mixtral, Gemma).
        Chave: https://console.groq.com/keys (grátis, sem cartão).
        Modelo padrão: llama-3.1-8b-instant (rápido e bom para nossos casos).
        Free tier: 14.400 requests/dia.
        """
        import urllib.request
        import urllib.error

        api_key = (
            self.config.api_key
            or os.getenv("GROQ_API_KEY")
        )
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY não configurada. Obtenha uma chave gratuita em "
                "https://console.groq.com/keys (só precisa conta GitHub/Google, "
                "sem cartão de crédito)."
            )

        model = self.config.model or "llama-3.1-8b-instant"
        url = "https://api.groq.com/openai/v1/chat/completions"

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "vrp-saude-mulher/1.0",
            },
        )

        # 429 (rate limit de TPM/RPM) é transitório — o Groq informa na própria
        # mensagem quantos segundos esperar ("Please try again in 22.75s").
        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="replace")

                if e.code == 429 and attempt < max_attempts:
                    import re
                    import time
                    m = re.search(r"try again in (\d+(?:\.\d+)?)s", body)
                    wait = float(m.group(1)) if m else 2 ** attempt
                    time.sleep(min(wait, 30) + 0.5)  # +0.5s de folga
                    continue

                if e.code == 429:
                    raise RuntimeError(
                        "Groq: limite de tokens/requests por minuto atingido "
                        f"mesmo após {max_attempts} tentativas. Espere um "
                        "pouco e tente de novo, ou reduza o tamanho do prompt "
                        f"(max_tokens atual: {self.config.max_tokens}). "
                        f"Detalhe: {body[:300]}"
                    ) from e
                raise RuntimeError(
                    f"Erro HTTP {e.code} na API do Groq: {body[:500]}"
                ) from e
            except Exception as e:
                raise RuntimeError(f"Falha ao chamar Groq: {e}") from e

        choices = data.get("choices", [])
        if not choices:
            return ""
        return choices[0].get("message", {}).get("content", "") or ""

    def _call_template(self, system_prompt: str, user_prompt: str) -> str:
        """
        Fallback sem LLM nenhuma: extrai a informação estruturada do prompt
        e devolve como texto formatado. Serve pra CI e demo sem internet —
        pra uso de verdade, prefira um provider real.
        """
        from .templates import template_generate
        return template_generate(system_prompt, user_prompt)

    # --- logging para fine-tuning futuro ---------------------------------

    def _log(self, system_prompt: str, user_prompt: str, response: str) -> None:
        if self.config.log_path is None:
            return
        self.config.log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "provider": self.effective_provider,
            "model": self.config.model,
            "system": system_prompt,
            "user": user_prompt,
            "response": response,
        }
        with open(self.config.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
