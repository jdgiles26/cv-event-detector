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
        json_schema: dict[str, Any] | None = None,
        schema_name: str = "response",
    ) -> ChatCompletion:
        """Run one chat completion, optionally with images attached.

        Raises :class:`LlmTransportError` with ``retryable`` set so the caller
        can distinguish a timeout (retry) from a bad API key (do not retry).

        ``json_schema`` asks the server to constrain decoding to that schema.
        llama.cpp compiles it to a GBNF grammar, vLLM and Ollama do the
        equivalent, and the result is that a reply which violates the schema
        becomes unrepresentable rather than merely discouraged. This matters
        most for the small local models this project targets: a 256M model
        asked for JSON returns ``{}`` and burns all three retries, while the
        same model under a grammar answers correctly first time.

        Servers that do not support it are downgraded automatically; see
        :func:`_downgrade_json_mode`.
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
            if json_schema is not None:
                # `strict` is deliberately not set: it obliges the schema to
                # carry additionalProperties=false and list every field as
                # required, which a pydantic schema with defaults does not.
                # Sending it would earn a 400 from the stricter servers, and
                # the grammar constraint works without it.
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": schema_name, "schema": json_schema},
                }
            else:
                body["response_format"] = {"type": "json_object"}

        return await self._post_chat(body)

    # ----------------------------------------------------------------- private
    async def _post_chat(self, body: dict[str, Any]) -> ChatCompletion:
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
            # Local servers vary in what they accept; give up one level of
            # constraint at a time rather than losing the review entirely.
            if response.status_code in (400, 404, 422, 501):
                weaker = _downgrade_json_mode(body)
                if weaker is not None:
                    logger.info(
                        "Model server rejected %s (HTTP %d); retrying with %s.",
                        _describe_json_mode(body),
                        response.status_code,
                        _describe_json_mode(weaker),
                    )
                    return await self._post_chat(weaker)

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


def _describe_json_mode(body: dict[str, Any]) -> str:
    """How this request constrains the reply, for a log line."""
    fmt = body.get("response_format")
    if not isinstance(fmt, dict):
        return "no response_format"
    kind = fmt.get("type")
    return "a JSON schema" if kind == "json_schema" else f"response_format={kind}"


def _downgrade_json_mode(body: dict[str, Any]) -> dict[str, Any] | None:
    """The next weaker request to try when a server rejects this one.

    Support is uneven across local servers: recent llama.cpp, vLLM and Ollama
    take a full JSON schema, older builds take only ``json_object``, and some
    OpenAI-compatible shims take neither. Rather than probe capabilities up
    front -- which costs a round trip on every single review -- the first
    request asks for the most it can use and steps down on rejection.

    Returns ``None`` when nothing is left to give up, so the caller reports
    the real error instead of looping.
    """
    fmt = body.get("response_format")
    if not isinstance(fmt, dict):
        return None
    if fmt.get("type") == "json_schema":
        return {**body, "response_format": {"type": "json_object"}}
    return {key: value for key, value in body.items() if key != "response_format"}
