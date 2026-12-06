"""Second-stage review: schema, circuit breaker, client and reviewer.

The client and reviewer are exercised against a real HTTP server speaking the
OpenAI chat-completions protocol (``tests/llmserver.py``), so sockets, status
codes, timeouts and JSON parsing are all genuine. Nothing here is patched.

A test marked ``requires_llm`` instead talks to whatever model server is
configured in the environment; those are skipped unless one is reachable.
"""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import Iterator

import pytest
from pydantic import ValidationError

from cved.review.breaker import BreakerState, CircuitBreaker, CircuitOpenError
from cved.review.client import LlmTransportError, VisionLlmClient, encode_image_data_url
from cved.review.reviewer import (
    EventReviewer,
    build_user_prompt,
    context_from_event,
)
from cved.review.schema import ReviewError, ReviewVerdict, extract_json_object, parse_verdict
from cved.store.sqlite_store import ReviewStatus
from tests.llmserver import DEFAULT_CONTENT, ModelServer, Reply, free_port, start_model_server

JPEG_A = b"\xff\xd8\xff\xe0frame-a\xff\xd9"
JPEG_B = b"\xff\xd8\xff\xe0frame-b\xff\xd9"


@pytest.fixture
def server() -> Iterator[ModelServer]:
    instance = start_model_server()
    try:
        yield instance
    finally:
        instance.shutdown()


@pytest.fixture
def client(server: ModelServer) -> VisionLlmClient:
    return VisionLlmClient(server.base_url, model="qwen2.5vl:3b", timeout=5.0)


def reviewer(client: VisionLlmClient, **overrides: object) -> EventReviewer:
    options: dict[str, object] = {
        "max_retries": 2,
        # Keep the suite fast: the backoff curve itself is tested separately.
        "backoff_base": 1.0,
        "backoff_max": 0.01,
    }
    options.update(overrides)
    return EventReviewer(client, **options)  # type: ignore[arg-type]


CONTEXT = {
    "stream_name": "driveway",
    "duration_seconds": 4.2,
    "peak_objects": 2,
    "class_counts": {"person": 2},
    "trigger_classes": "person",
    "frame_count": 3,
    "min_objects": 2,
}


# --------------------------------------------------------------------- schema
class TestSchemaExtraction:
    def test_bare_json(self) -> None:
        assert extract_json_object('{"a": 1}') == {"a": 1}

    def test_fenced_json(self) -> None:
        text = 'Here you go:\n```json\n{"event_confirmed": true}\n```\nHope that helps.'
        assert extract_json_object(text) == {"event_confirmed": True}

    def test_unlabelled_fence(self) -> None:
        assert extract_json_object('```\n{"a": 2}\n```') == {"a": 2}

    def test_json_embedded_in_prose(self) -> None:
        text = 'After reviewing the frames: {"event_confirmed": false, "confidence": 0.9} Done.'
        assert extract_json_object(text)["event_confirmed"] is False

    def test_nested_braces_and_strings(self) -> None:
        text = 'note {"a": {"b": "}"}, "c": 1} tail'
        assert extract_json_object(text) == {"a": {"b": "}"}, "c": 1}

    @pytest.mark.parametrize("text", ["", "   ", "no json here", "[1, 2, 3]", "{broken"])
    def test_unusable_text_raises(self, text: str) -> None:
        with pytest.raises(ReviewError):
            extract_json_object(text)


class TestVerdictValidation:
    def test_minimal_verdict(self) -> None:
        verdict = parse_verdict('{"event_confirmed": true}')
        assert verdict.event_confirmed is True
        assert verdict.confidence == 0.5
        assert verdict.severity == "low"

    @pytest.mark.parametrize(
        ("given", "expected"),
        [(0.85, 0.85), (85, 0.85), ("0.85", 0.85), ("85%", 0.85), (150, 1.0), ("junk", 0.5)],
    )
    def test_confidence_coercion(self, given: object, expected: float) -> None:
        verdict = ReviewVerdict.model_validate({"event_confirmed": True, "confidence": given})
        assert verdict.confidence == pytest.approx(expected)

    @pytest.mark.parametrize(
        ("given", "expected"),
        [
            ("HIGH", "high"),
            ("Major", "high"),
            ("severe", "critical"),
            ("moderate", "medium"),
            ("info", "low"),
            ("", "none"),
            ("wat", "low"),
            (None, "low"),
            (7, "low"),
        ],
    )
    def test_severity_normalisation(self, given: object, expected: str) -> None:
        verdict = ReviewVerdict.model_validate({"event_confirmed": True, "severity": given})
        assert verdict.severity == expected

    @pytest.mark.parametrize(
        ("given", "expected"),
        [
            ("person, car", ["person", "car"]),
            ("person; dog", ["person", "dog"]),
            (["person", " car "], ["person", "car"]),
            (None, []),
            (42, []),
        ],
    )
    def test_objects_seen_coercion(self, given: object, expected: list[str]) -> None:
        verdict = ReviewVerdict.model_validate({"event_confirmed": True, "objects_seen": given})
        assert verdict.objects_seen == expected

    @pytest.mark.parametrize(
        ("given", "expected"),
        [("yes", True), ("TRUE", True), ("confirmed", True), ("no", False), ("0", False)],
    )
    def test_confirmed_coercion(self, given: str, expected: bool) -> None:
        verdict = ReviewVerdict.model_validate({"event_confirmed": given})
        assert verdict.event_confirmed is expected

    def test_unknown_fields_are_ignored(self) -> None:
        verdict = parse_verdict('{"event_confirmed": true, "hallucinated_field": 1}')
        assert not hasattr(verdict, "hallucinated_field")

    def test_missing_required_field_is_a_review_error(self) -> None:
        with pytest.raises(ReviewError):
            parse_verdict('{"confidence": 0.9}')

    def test_schema_violation_is_a_review_error_not_a_validation_error(self) -> None:
        """A schema failure must reach the reviewer's retryable branch.

        Letting pydantic's ``ValidationError`` escape landed in the reviewer's
        defensive catch-all, which marks the failure non-retryable, so one badly
        shaped reply lost the review outright.
        """
        with pytest.raises(ReviewError, match="verdict schema"):
            parse_verdict('{"event_confirmed": "maybe later"}')

    def test_overlong_summary_string_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ReviewVerdict.model_validate({"event_confirmed": True, "summary": "x" * 601})

    @pytest.mark.parametrize(
        "given",
        [
            {"type": "one sentence describing what is visible"},
            ["Two people", "walking"],
            42,
            True,
        ],
    )
    def test_prose_fields_accept_whatever_a_small_model_returns(self, given: object) -> None:
        """A 256M-parameter model echoed the schema back as a nested object."""
        verdict = ReviewVerdict.model_validate(
            {"event_confirmed": True, "summary": given, "rationale": given}
        )
        assert isinstance(verdict.summary, str)
        assert verdict.summary
        assert isinstance(verdict.rationale, str)

    def test_flattened_prose_is_truncated_to_the_field_limit(self) -> None:
        verdict = ReviewVerdict.model_validate(
            {"event_confirmed": True, "summary": {"note": "y" * 5000}}
        )
        assert len(verdict.summary) <= 600

    def test_false_positive_reason_may_still_be_null(self) -> None:
        verdict = ReviewVerdict.model_validate(
            {"event_confirmed": True, "false_positive_reason": None}
        )
        assert verdict.false_positive_reason is None


# -------------------------------------------------------------------- breaker
class TestCircuitBreaker:
    async def test_starts_closed_and_allows_calls(self) -> None:
        breaker = CircuitBreaker(threshold=2)
        await breaker.acquire()
        assert breaker.state is BreakerState.CLOSED

    async def test_opens_after_threshold_failures(self) -> None:
        breaker = CircuitBreaker(threshold=3, reset_seconds=60)
        for _ in range(2):
            await breaker.record_failure()
        assert breaker.state is BreakerState.CLOSED

        await breaker.record_failure()
        assert breaker.state is BreakerState.OPEN

        with pytest.raises(CircuitOpenError):
            await breaker.acquire()

    async def test_success_resets_the_failure_count(self) -> None:
        breaker = CircuitBreaker(threshold=2, reset_seconds=60)
        await breaker.record_failure()
        await breaker.record_success()
        await breaker.record_failure()
        assert breaker.state is BreakerState.CLOSED

    async def test_half_open_after_reset_window(self) -> None:
        breaker = CircuitBreaker(threshold=1, reset_seconds=0.05)
        await breaker.record_failure()
        assert breaker.state is BreakerState.OPEN

        await asyncio.sleep(0.08)
        await breaker.acquire()
        assert breaker.state is BreakerState.HALF_OPEN

    async def test_half_open_success_closes(self) -> None:
        breaker = CircuitBreaker(threshold=1, reset_seconds=0.01)
        await breaker.record_failure()
        await asyncio.sleep(0.02)
        await breaker.acquire()
        await breaker.record_success()
        assert breaker.state is BreakerState.CLOSED

    async def test_half_open_failure_reopens_immediately(self) -> None:
        breaker = CircuitBreaker(threshold=5, reset_seconds=0.01)
        await breaker.record_failure()
        breaker._state = BreakerState.HALF_OPEN  # reached via the reset window
        await breaker.record_failure()
        assert breaker.state is BreakerState.OPEN

    async def test_rejections_are_counted(self) -> None:
        breaker = CircuitBreaker(threshold=1, reset_seconds=60)
        await breaker.record_failure()
        for _ in range(3):
            with pytest.raises(CircuitOpenError):
                await breaker.acquire()
        assert breaker.snapshot()["total_rejections"] == 3

    async def test_snapshot_shape(self) -> None:
        snapshot = CircuitBreaker().snapshot()
        assert set(snapshot) == {
            "name",
            "state",
            "consecutive_failures",
            "threshold",
            "reset_seconds",
            "total_failures",
            "total_rejections",
            "total_successes",
            "seconds_until_retry",
        }

    async def test_reset_clears_state(self) -> None:
        breaker = CircuitBreaker(threshold=1)
        await breaker.record_failure()
        await breaker.reset()
        assert breaker.state is BreakerState.CLOSED
        await breaker.acquire()

    async def test_seconds_until_retry_counts_down(self) -> None:
        breaker = CircuitBreaker(threshold=1, reset_seconds=10)
        await breaker.record_failure()
        assert 0 < breaker.seconds_until_retry() <= 10


# --------------------------------------------------------------------- client
class TestClientTransport:
    async def test_lists_models(self, client: VisionLlmClient) -> None:
        assert "qwen2.5vl:3b" in await client.list_models()

    async def test_health_reports_availability(self, client: VisionLlmClient) -> None:
        health = await client.health()
        assert health["reachable"] is True
        assert health["model_available"] is True

    async def test_health_on_unreachable_server(self) -> None:
        offline = VisionLlmClient(f"http://127.0.0.1:{free_port()}/v1", timeout=2.0)
        health = await offline.health()
        assert health["reachable"] is False
        assert health["models"] == []

    async def test_missing_model_is_reported(self, server: ModelServer) -> None:
        client = VisionLlmClient(server.base_url, model="not-pulled:latest")
        health = await client.health()
        assert health["reachable"] is True
        assert health["model_available"] is False

    async def test_completion_returns_content_and_usage(self, client: VisionLlmClient) -> None:
        completion = await client.complete(system="sys", user_text="hello")
        assert json.loads(completion.content)["event_confirmed"] is True
        assert completion.usage["total_tokens"] == 192
        assert completion.latency_ms >= 0

    async def test_images_are_sent_as_data_urls(
        self, client: VisionLlmClient, server: ModelServer
    ) -> None:
        await client.complete(system="sys", user_text="hi", images=[JPEG_A, JPEG_B])

        body = server.chat_requests[-1]["body"]
        assert body["messages"][0]["role"] == "system"
        parts = body["messages"][1]["content"]
        assert parts[0] == {"type": "text", "text": "hi"}

        urls = [p["image_url"]["url"] for p in parts if p["type"] == "image_url"]
        assert len(urls) == 2
        decoded = [base64.b64decode(url.split(",", 1)[1]) for url in urls]
        assert decoded == [JPEG_A, JPEG_B], "frames must arrive byte-identical"

    async def test_json_mode_is_requested_by_default(
        self, client: VisionLlmClient, server: ModelServer
    ) -> None:
        await client.complete(system="s", user_text="u")
        assert server.chat_requests[-1]["body"]["response_format"] == {"type": "json_object"}

    async def test_json_mode_rejection_falls_back(
        self, client: VisionLlmClient, server: ModelServer
    ) -> None:
        """llama.cpp builds that reject response_format must still be usable."""
        server.script(Reply(reject_json_mode=True))

        completion = await client.complete(system="s", user_text="u")
        assert json.loads(completion.content)["event_confirmed"] is True

        bodies = [r["body"] for r in server.chat_requests]
        assert len(bodies) == 2
        assert "response_format" in bodies[0]
        assert "response_format" not in bodies[1]

    async def test_json_mode_can_be_disabled(
        self, client: VisionLlmClient, server: ModelServer
    ) -> None:
        await client.complete(system="s", user_text="u", json_mode=False)
        assert "response_format" not in server.chat_requests[-1]["body"]

    async def test_content_returned_as_parts_is_joined(
        self, client: VisionLlmClient, server: ModelServer
    ) -> None:
        server.script(Reply(content='{"event_confirmed": true}', content_as_parts=True))
        completion = await client.complete(system="s", user_text="u")
        assert completion.content == '{"event_confirmed": true}'

    async def test_api_key_is_sent_as_bearer(self, server: ModelServer) -> None:
        client = VisionLlmClient(server.base_url, api_key="local-key")
        await client.complete(system="s", user_text="u")
        headers = server.chat_requests[-1]["headers"]
        assert headers["Authorization"] == "Bearer local-key"

    @pytest.mark.parametrize(
        ("status", "retryable"),
        [
            (500, True),
            (502, True),
            (503, True),
            (429, True),
            (408, True),
            (401, False),
            (403, False),
        ],
    )
    async def test_status_codes_classify_retryability(
        self, server: ModelServer, status: int, retryable: bool
    ) -> None:
        client = VisionLlmClient(server.base_url, timeout=5.0)
        server.script(Reply(status=status))

        with pytest.raises(LlmTransportError) as excinfo:
            await client.complete(system="s", user_text="u", json_mode=False)
        assert excinfo.value.retryable is retryable
        assert excinfo.value.status == status

    async def test_timeout_is_retryable(self, server: ModelServer) -> None:
        client = VisionLlmClient(server.base_url, timeout=0.25)
        server.script(Reply(delay=1.5))

        with pytest.raises(LlmTransportError) as excinfo:
            await client.complete(system="s", user_text="u")
        assert excinfo.value.retryable is True

    async def test_connection_refused_is_retryable(self) -> None:
        client = VisionLlmClient(f"http://127.0.0.1:{free_port()}/v1", timeout=2.0)
        with pytest.raises(LlmTransportError) as excinfo:
            await client.complete(system="s", user_text="u")
        assert excinfo.value.retryable is True

    async def test_non_json_body_is_an_error(
        self, client: VisionLlmClient, server: ModelServer
    ) -> None:
        server.script(Reply(raw_body="<html>gateway</html>"))
        with pytest.raises(LlmTransportError):
            await client.complete(system="s", user_text="u")

    async def test_empty_choices_is_an_error(
        self, client: VisionLlmClient, server: ModelServer
    ) -> None:
        server.script(Reply(empty_choices=True))
        with pytest.raises(LlmTransportError, match="no choices"):
            await client.complete(system="s", user_text="u")

    async def test_blank_content_is_an_error(
        self, client: VisionLlmClient, server: ModelServer
    ) -> None:
        server.script(Reply(content="   "))
        with pytest.raises(LlmTransportError, match="empty"):
            await client.complete(system="s", user_text="u")

    def test_data_url_encoding(self) -> None:
        url = encode_image_data_url(JPEG_A)
        assert url.startswith("data:image/jpeg;base64,")
        assert base64.b64decode(url.split(",", 1)[1]) == JPEG_A


# ------------------------------------------------------------------- reviewer
class TestReviewerOutcomes:
    async def test_confirmed_event(self, client: VisionLlmClient) -> None:
        outcome = await reviewer(client).review([JPEG_A, JPEG_B], CONTEXT)

        assert outcome.status is ReviewStatus.CONFIRMED
        assert outcome.confirmed is True
        assert outcome.verdict is not None
        assert outcome.verdict.severity == "medium"
        assert outcome.attempts == 1
        assert outcome.latency_ms is not None

    async def test_rejected_event(self, client: VisionLlmClient, server: ModelServer) -> None:
        server.script(
            Reply(
                content=json.dumps(
                    {
                        "event_confirmed": False,
                        "confidence": 0.9,
                        "false_positive_reason": "Shadows from the gate, not people.",
                    }
                )
            )
        )
        outcome = await reviewer(client).review([JPEG_A], CONTEXT)
        assert outcome.status is ReviewStatus.REJECTED
        assert outcome.verdict.false_positive_reason is not None

    async def test_low_confidence_denial_is_inconclusive_not_rejection(
        self, client: VisionLlmClient, server: ModelServer
    ) -> None:
        """Refusing to confirm because the frames are unclear is not a rejection."""
        server.script(Reply(content=json.dumps({"event_confirmed": False, "confidence": 0.2})))
        outcome = await reviewer(client).review([JPEG_A], CONTEXT)
        assert outcome.status is ReviewStatus.INCONCLUSIVE

    async def test_no_keyframes_short_circuits(self, client: VisionLlmClient) -> None:
        outcome = await reviewer(client).review([], CONTEXT)
        assert outcome.status is ReviewStatus.UNAVAILABLE
        assert outcome.attempts == 0

    async def test_verdict_payload_carries_attempt_count(self, client: VisionLlmClient) -> None:
        outcome = await reviewer(client).review([JPEG_A], CONTEXT)
        assert outcome.verdict_payload()["attempts"] == 1

    async def test_error_payload_when_there_is_no_verdict(
        self, client: VisionLlmClient, server: ModelServer
    ) -> None:
        server.script(*[Reply(status=401) for _ in range(4)])
        outcome = await reviewer(client).review([JPEG_A], CONTEXT)
        assert outcome.verdict_payload() == {"error": outcome.error}


class TestReviewerRetries:
    async def test_transient_failure_is_retried_then_succeeds(
        self, client: VisionLlmClient, server: ModelServer
    ) -> None:
        server.script(Reply(status=503), Reply(content=DEFAULT_CONTENT))

        outcome = await reviewer(client).review([JPEG_A], CONTEXT)
        assert outcome.status is ReviewStatus.CONFIRMED
        assert outcome.attempts == 2

    async def test_unusable_content_is_retried(
        self, client: VisionLlmClient, server: ModelServer
    ) -> None:
        server.script(
            Reply(content="I think there were people, but I am not sure."),
            Reply(content=DEFAULT_CONTENT),
        )
        outcome = await reviewer(client).review([JPEG_A], CONTEXT)
        assert outcome.status is ReviewStatus.CONFIRMED
        assert outcome.attempts == 2

    async def test_a_schema_violation_is_retried(
        self, client: VisionLlmClient, server: ModelServer
    ) -> None:
        """Valid JSON that breaks the contract is retryable, not fatal."""
        server.script(
            Reply(content='{"event_confirmed": "possibly", "confidence": "high"}'),
            Reply(content=DEFAULT_CONTENT),
        )
        outcome = await reviewer(client).review([JPEG_A], CONTEXT)
        assert outcome.status is ReviewStatus.CONFIRMED
        assert outcome.attempts == 2

    async def test_attempts_are_bounded_by_max_retries(
        self, client: VisionLlmClient, server: ModelServer
    ) -> None:
        server.script(*[Reply(status=503) for _ in range(10)])

        instance = reviewer(client, max_retries=2, breaker=CircuitBreaker(threshold=99))
        outcome = await instance.review([JPEG_A], CONTEXT)

        assert outcome.status is ReviewStatus.ERROR
        assert outcome.attempts == 3, "one initial attempt plus two retries"
        assert len(server.chat_requests) == 3

    async def test_retries_are_hard_capped_at_three(
        self, client: VisionLlmClient, server: ModelServer
    ) -> None:
        """A runaway retry loop must be impossible even if configured for one."""
        instance = reviewer(client, max_retries=50, breaker=CircuitBreaker(threshold=99))
        assert instance.max_retries == 3

        server.script(*[Reply(status=503) for _ in range(20)])
        outcome = await instance.review([JPEG_A], CONTEXT)
        assert outcome.attempts == 4
        assert len(server.chat_requests) == 4

    async def test_non_retryable_failure_stops_after_one_attempt(
        self, client: VisionLlmClient, server: ModelServer
    ) -> None:
        server.script(*[Reply(status=401) for _ in range(5)])

        outcome = await reviewer(client, max_retries=3).review([JPEG_A], CONTEXT)
        assert outcome.status is ReviewStatus.ERROR
        assert outcome.attempts == 1
        assert len(server.chat_requests) == 1

    async def test_zero_retries_is_honoured(
        self, client: VisionLlmClient, server: ModelServer
    ) -> None:
        server.script(*[Reply(status=503) for _ in range(5)])
        outcome = await reviewer(client, max_retries=0).review([JPEG_A], CONTEXT)
        assert outcome.attempts == 1

    async def test_backoff_is_bounded_and_jittered(self, client: VisionLlmClient) -> None:
        instance = EventReviewer(client, backoff_base=1.5, backoff_max=12.0)
        delays = [instance._backoff(attempt) for attempt in range(1, 12)]
        assert all(0 < delay <= 12.0 for delay in delays)
        assert len(set(delays)) > 1, "jitter must vary the delay"


class TestReviewerResilience:
    async def test_open_breaker_fails_fast_without_calling_the_server(
        self, client: VisionLlmClient, server: ModelServer
    ) -> None:
        breaker = CircuitBreaker(threshold=1, reset_seconds=60)
        await breaker.record_failure()

        outcome = await reviewer(client, breaker=breaker).review([JPEG_A], CONTEXT)
        assert outcome.status is ReviewStatus.UNAVAILABLE
        assert server.chat_requests == []

    async def test_repeated_failures_open_the_breaker(
        self, client: VisionLlmClient, server: ModelServer
    ) -> None:
        server.script(*[Reply(status=500) for _ in range(20)])
        instance = reviewer(
            client, max_retries=3, breaker=CircuitBreaker(threshold=2, reset_seconds=60)
        )
        await instance.review([JPEG_A], CONTEXT)
        assert instance.breaker.state is BreakerState.OPEN

        before = len(server.chat_requests)
        second = await instance.review([JPEG_A], CONTEXT)
        assert second.status is ReviewStatus.UNAVAILABLE
        assert len(server.chat_requests) == before, "no calls while open"

    async def test_breaker_recovers_after_the_reset_window(
        self, client: VisionLlmClient, server: ModelServer
    ) -> None:
        breaker = CircuitBreaker(threshold=1, reset_seconds=0.05)
        await breaker.record_failure()

        await asyncio.sleep(0.08)
        outcome = await reviewer(client, breaker=breaker).review([JPEG_A], CONTEXT)
        assert outcome.status is ReviewStatus.CONFIRMED
        assert breaker.state is BreakerState.CLOSED

    async def test_concurrency_limit_is_respected(
        self, client: VisionLlmClient, server: ModelServer
    ) -> None:
        """A burst of events must not stampede a single-GPU-less model server."""
        server.script(*[Reply(delay=0.05) for _ in range(6)])
        instance = reviewer(client, concurrency=2)

        await asyncio.gather(*(instance.review([JPEG_A], CONTEXT) for _ in range(6)))
        assert server.concurrent_peak <= 2

    async def test_counters_track_outcomes(
        self, client: VisionLlmClient, server: ModelServer
    ) -> None:
        server.script(
            Reply(content=DEFAULT_CONTENT),
            Reply(content=json.dumps({"event_confirmed": False, "confidence": 0.9})),
            Reply(status=401),
        )
        instance = reviewer(client)
        for _ in range(3):
            await instance.review([JPEG_A], CONTEXT)

        snapshot = instance.snapshot()
        assert snapshot["attempted"] == 3
        assert snapshot["confirmed"] == 1
        assert snapshot["rejected"] == 1
        assert snapshot["failed"] == 1
        assert snapshot["max_retries"] == 2


class TestPrompting:
    def test_user_prompt_contains_the_detector_evidence(self) -> None:
        prompt = build_user_prompt(CONTEXT)
        assert "driveway" in prompt
        assert "4.2 seconds" in prompt
        assert "2x person" in prompt
        assert "3 frames" in prompt
        assert "event_confirmed" in prompt, "the schema must be shown in-prompt"

    def test_zones_are_mentioned_when_present(self) -> None:
        prompt = build_user_prompt({**CONTEXT, "zones": ["zone_1", "zone_2"]})
        assert "zone_1, zone_2" in prompt

    def test_prompt_tolerates_a_sparse_context(self) -> None:
        prompt = build_user_prompt({})
        assert "unknown" in prompt
        assert "none recorded" in prompt

    def test_context_from_event(self) -> None:
        class Closed:
            stream_name = "cam-1"
            duration = 3.5
            peak_objects = 4
            class_counts = {"person": 4}
            trigger_classes = ("person", "car")
            frame_count = 35

        context = context_from_event(Closed(), min_objects=2, zones=["zone_1"])
        assert context["trigger_classes"] == "person, car"
        assert context["min_objects"] == 2
        assert context["zones"] == ["zone_1"]


@pytest.mark.requires_llm
class TestAgainstConfiguredModelServer:
    """Runs against the real model server named by the environment.

    Skipped unless ``CVED_LLM_BASE_URL`` points at a reachable harness with the
    configured vision model pulled, which is how this is verified on a macOS
    workstation running Ollama and on an exe.dev VM.
    """

    async def test_configured_server_is_reachable(self, llm_client: VisionLlmClient) -> None:
        health = await llm_client.health()
        assert health["reachable"] is True
        assert health["model_available"] is True, (
            f"pull the model first: ollama pull {llm_client.model}"
        )

    async def test_real_model_returns_a_valid_verdict(
        self, llm_client: VisionLlmClient, sample_keyframes: list[bytes]
    ) -> None:
        outcome = await EventReviewer(llm_client, max_retries=2).review(sample_keyframes, CONTEXT)
        assert outcome.status in {
            ReviewStatus.CONFIRMED,
            ReviewStatus.REJECTED,
            ReviewStatus.INCONCLUSIVE,
        }, f"review failed: {outcome.error}"
        assert outcome.verdict is not None
        assert 0.0 <= outcome.verdict.confidence <= 1.0


# ------------------------------------------------- grammar-constrained output
class TestStructuredOutputNegotiation:
    """The reviewer asks the server to make a bad verdict unrepresentable.

    ``response_format: {"type": "json_object"}`` only promises *some* JSON, and
    a small model happily answers ``{}`` -- valid JSON, no verdict, three
    wasted attempts. Passing the schema itself lets llama.cpp, vLLM and Ollama
    constrain decoding to the verdict shape.

    Support is uneven, so the client steps down one rung at a time rather than
    failing. Each rung is asserted here against a real HTTP server.
    """

    async def test_the_verdict_schema_is_sent(self, server: ModelServer) -> None:
        server.script(Reply())
        client = VisionLlmClient(server.base_url, model="m", timeout=5.0)
        await reviewer(client).review([b"jpeg-bytes"], CONTEXT)

        sent = server.chat_requests[0]["body"]["response_format"]
        assert sent["type"] == "json_schema"
        assert sent["json_schema"]["name"] == "review_verdict"
        # The real model's schema, not a hand-copied one that can drift.
        assert sent["json_schema"]["schema"] == ReviewVerdict.model_json_schema()
        # `strict` obliges additionalProperties=false and every field
        # required, which this schema does not satisfy; claiming it earns a
        # 400 from the stricter servers.
        assert "strict" not in sent["json_schema"]

    async def test_a_server_without_schema_support_falls_back_one_rung(
        self, server: ModelServer
    ) -> None:
        server.script(Reply(reject_schema_mode=True), Reply())
        client = VisionLlmClient(server.base_url, model="m", timeout=5.0)
        outcome = await reviewer(client).review([b"jpeg-bytes"], CONTEXT)

        assert outcome.status is ReviewStatus.CONFIRMED
        kinds = [r["body"]["response_format"]["type"] for r in server.chat_requests]
        assert kinds == ["json_schema", "json_object"], kinds

    async def test_a_server_without_any_json_mode_falls_all_the_way(
        self, server: ModelServer
    ) -> None:
        server.script(Reply(reject_json_mode=True), Reply(reject_json_mode=True), Reply())
        client = VisionLlmClient(server.base_url, model="m", timeout=5.0)
        outcome = await reviewer(client).review([b"jpeg-bytes"], CONTEXT)

        assert outcome.status is ReviewStatus.CONFIRMED
        requests = server.chat_requests
        assert [r["body"].get("response_format", {}).get("type") for r in requests] == [
            "json_schema",
            "json_object",
            None,
        ]

    async def test_the_downgrade_is_not_counted_as_a_review_attempt(
        self, server: ModelServer
    ) -> None:
        """Negotiation is transport, not a failed verdict.

        If a downgrade consumed one of the three retries, a server that merely
        speaks an older dialect would get two tries at the actual review
        instead of three.
        """
        server.script(
            Reply(reject_json_mode=True),
            Reply(reject_json_mode=True),
            Reply(content="not json at all"),
            Reply(reject_json_mode=True),
            Reply(reject_json_mode=True),
            Reply(content="still not json"),
            Reply(reject_json_mode=True),
            Reply(reject_json_mode=True),
            Reply(),
        )
        client = VisionLlmClient(server.base_url, model="m", timeout=5.0)
        outcome = await reviewer(client, max_retries=2).review([b"jpeg-bytes"], CONTEXT)

        assert outcome.status is ReviewStatus.CONFIRMED
        assert outcome.attempts == 3
