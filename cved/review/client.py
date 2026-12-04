"""OpenAI-compatible vision client for locally hosted open-source models.

One client speaks to every harness worth running locally, because they all
expose the same ``/v1/chat/completions`` surface:

===============  ========================================  ===================
Harness          Base URL                                  Typical model
===============  ========================================  ===================
Ollama           ``http://localhost:11434/v1``             ``qwen2.5vl:3b``
llama.cpp        ``http://localhost:8080/v1``              any vision GGUF
vLLM             ``http://localhost:8000/v1``              ``Qwen/Qwen2.5-VL-3B``
LM Studio        ``http://localhost:1234/v1``              any loaded VLM
===============  ========================================  ===================

Nothing here is specific to a vendor: swapping harness is a change to
``CVED_LLM_BASE_URL`` and ``CVED_LLM_VISION_MODEL``, not a change to code.
"""

from __future__ import annotations

import base64
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class LlmTransportError(RuntimeError):
    """A transport or protocol failure talking to the model server."""

    def __init__(self, message: str, *, retryable: bool, status: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status = status


@dataclass(slots=True)
class ChatCompletion:
    """The useful parts of a chat-completion response."""

    content: str
    model: str
    usage: dict[str, Any]
    latency_ms: int


def encode_image_data_url(jpeg: bytes, mime: str = "image/jpeg") -> str:
    """Wrap raw JPEG bytes as a ``data:`` URL for the vision message part."""
    return f"data:{mime};base64,{base64.b64encode(jpeg).decode('ascii')}"


class VisionLlmClient:
    """Minimal, dependency-light OpenAI-compatible chat client."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        model: str = "qwen2.5vl:3b",
        timeout: float = 90.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._headers = {"Content-Type": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"

    # ------------------------------------------------------------------ public
    async def list_models(self) -> list[str]:
        """Model ids the server reports. Empty list when it cannot be reached."""
        try:
            async with httpx.AsyncClient(timeout=min(self.timeout, 15.0)) as client:
                response = await client.get(f"{self.base_url}/models", headers=self._headers)
                response.raise_for_status()
                payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            logger.debug("Could not list models at %s: %s", self.base_url, exc)
            return []

        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list):
            return []
        return [str(item.get("id")) for item in data if isinstance(item, dict) and item.get("id")]

    async def health(self) -> dict[str, Any]:
        """Reachability probe used by ``/health`` and the console."""
        models = await self.list_models()
        return {
            "base_url": self.base_url,
            "reachable": bool(models),
            "model": self.model,
            "model_available": self.model in models if models else False,
            "models": models[:50],
        }

    async def complete(
        self,
        *,
        system: str,
        user_text: str,
        images: Sequence[bytes] = (),
        temperature: float = 0.1,
        max_tokens: int = 700,
        json_mode: bool = True,
    ) -> ChatCompletion:
        """Run one chat completion, optionally with images attached.

        Raises :class:`LlmTransportError` with ``retryable`` set so the caller
        can distinguish a timeout (retry) from a bad API key (do not retry).
        """
        content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        for jpeg in images:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": encode_image_data_url(jpeg)},
                }
            )

        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}

        return await self._post_chat(body, allow_json_mode_retry=json_mode)

    # ----------------------------------------------------------------- private
    async def _post_chat(
        self, body: dict[str, Any], *, allow_json_mode_retry: bool
    ) -> ChatCompletion:
        url = f"{self.base_url}/chat/completions"
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(url, json=body, headers=self._headers)
        except httpx.TimeoutException as exc:
            raise LlmTransportError(f"timeout after {self.timeout}s", retryable=True) from exc
        except httpx.HTTPError as exc:
            raise LlmTransportError(f"transport error: {exc}", retryable=True) from exc

        elapsed_ms = int(response.elapsed.total_seconds() * 1000)

        if response.status_code >= 400:
            detail = response.text[:400]
            # Some servers reject response_format outright; retry without it
            # rather than losing the review entirely.
            if (
                allow_json_mode_retry
                and response.status_code in (400, 404, 422, 501)
                and "response_format" in body
            ):
                logger.info(
                    "Model server rejected JSON mode (HTTP %d); retrying without it.",
                    response.status_code,
                )
                retry_body = {k: v for k, v in body.items() if k != "response_format"}
                return await self._post_chat(retry_body, allow_json_mode_retry=False)

            raise LlmTransportError(
                f"HTTP {response.status_code}: {detail}",
                # 4xx other than 408/429 are caller errors; retrying will not help.
                retryable=response.status_code in (408, 429) or response.status_code >= 500,
                status=response.status_code,
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise LlmTransportError("response was not JSON", retryable=True) from exc

        choices = payload.get("choices") or []
        if not choices:
            raise LlmTransportError("response contained no choices", retryable=True)

        message = choices[0].get("message") or {}
        text = message.get("content")
        if isinstance(text, list):
            # Some servers return content as a list of parts.
            text = "".join(part.get("text", "") for part in text if isinstance(part, dict))
        if not isinstance(text, str) or not text.strip():
            raise LlmTransportError("response message was empty", retryable=True)

        return ChatCompletion(
            content=text,
            model=str(payload.get("model") or self.model),
            usage=payload.get("usage") or {},
            latency_ms=elapsed_ms,
        )
