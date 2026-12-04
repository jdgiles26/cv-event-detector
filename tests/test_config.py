"""Settings resolution, legacy compatibility and guardrails.

Configuration is where a portable build is most likely to go wrong silently, so
each precedence rule and each coercion has a test. Environment reads go through
``monkeypatch`` against the real ``Settings`` class; no loader is replaced.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from cved.config import Settings, get_settings, reset_settings_cache


def build(env: dict[str, str] | None, monkeypatch: pytest.MonkeyPatch, **kwargs) -> Settings:
    """Construct settings from a clean environment and no .env file."""
    for name in list(__import__("os").environ):
        if name.startswith(("CVED_", "OUTPUT_FOLDER", "CLIP_CACHE_", "OPENAI_", "VLM_")):
            monkeypatch.delenv(name, raising=False)
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, value)
    kwargs.setdefault("_env_file", None)
    return Settings(**kwargs)


class TestPrecedence:
    def test_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = build(None, monkeypatch)
        assert settings.port == 8000
        assert settings.detector == "yolox-nano"
        assert settings.review_enabled is False
        assert settings.min_event_objects == 3

    def test_keyword_arguments_are_honoured(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Regression: aliased fields were settable only by their alias.

        ``output_dir`` and ``port`` carry a ``validation_alias`` for legacy
        variable names. Without ``populate_by_name`` the obvious call —
        ``Settings(output_dir=...)`` — was silently discarded as an extra
        field, so every programmatic caller got the default path.
        """
        settings = build(None, monkeypatch, output_dir=Path("/tmp/cved-test/out"), port=9123)
        assert settings.output_dir == Path("/tmp/cved-test/out")
        assert settings.port == 9123

    def test_environment_overrides_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = build({"CVED_PORT": "8123", "CVED_DETECTOR": "yolox-s"}, monkeypatch)
        assert settings.port == 8123
        assert settings.detector == "yolox-s"

    def test_keyword_arguments_beat_the_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = build({"CVED_PORT": "8123"}, monkeypatch, port=7000)
        assert settings.port == 7000

    def test_db_path_defaults_under_the_output_directory(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = build(None, monkeypatch, output_dir=Path("/tmp/cved-test/out"))
        assert settings.db_path == Path("/tmp/cved-test/out/events.db")

    def test_explicit_db_path_is_kept(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = build(
            None,
            monkeypatch,
            output_dir=Path("/tmp/cved-test/out"),
            db_path=Path("/var/lib/cved/events.db"),
        )
        assert settings.db_path == Path("/var/lib/cved/events.db")

    def test_settings_singleton_is_cached_and_resettable(self) -> None:
        reset_settings_cache()
        assert get_settings() is get_settings()
        reset_settings_cache()


class TestLegacyCompatibility:
    """The previous deployment's variable names must keep working."""

    @pytest.mark.parametrize(
        ("variable", "attribute", "given", "expected"),
        [
            ("OUTPUT_FOLDER", "output_dir", "/tmp/cved-test/legacy", Path("/tmp/cved-test/legacy")),
            ("NV_CV_EVENT_DETECTOR_API_PORT", "port", "9001", 9001),
            ("OPENAI_BASE_URL", "llm_base_url", "http://host:8080/v1", "http://host:8080/v1"),
            ("VLM_MODEL", "llm_vision_model", "llava:7b", "llava:7b"),
            ("CLIP_CACHE_PRE_EV_TIME", "pre_event_seconds", "4", 4.0),
            ("CLIP_CACHE_POST_EV_TIME", "post_event_seconds", "6", 6.0),
        ],
    )
    def test_legacy_variable_is_accepted(
        self,
        monkeypatch: pytest.MonkeyPatch,
        variable: str,
        attribute: str,
        given: str,
        expected: object,
    ) -> None:
        settings = build({variable: given}, monkeypatch)
        assert getattr(settings, attribute) == expected

    def test_prefixed_variable_wins_over_the_legacy_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = build(
            {"CVED_PORT": "8200", "NV_CV_EVENT_DETECTOR_API_PORT": "9001"}, monkeypatch
        )
        assert settings.port == 8200

    @pytest.mark.parametrize(
        ("given", "expected"),
        [
            ("5", 5.0),
            ("0.5", 0.5),
            ("999", 999.0),
            ("1000000000", 1.0),
            ("5000000000", 5.0),
            ("10000000000", 10.0),
        ],
    )
    def test_nanosecond_padding_is_converted(
        self, monkeypatch: pytest.MonkeyPatch, given: str, expected: float
    ) -> None:
        """The legacy deployment expressed clip padding in nanoseconds."""
        settings = build({"CVED_PRE_EVENT_SECONDS": given}, monkeypatch)
        assert settings.pre_event_seconds == pytest.approx(expected)

    def test_unparseable_padding_is_rejected_not_silently_zeroed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ValidationError):
            build({"CVED_PRE_EVENT_SECONDS": "soon"}, monkeypatch)

    @pytest.mark.parametrize(
        ("given", "expected"),
        [
            ("http://a.test,http://b.test", ["http://a.test", "http://b.test"]),
            ("http://a.test", ["http://a.test"]),
            ("*", ["*"]),
        ],
    )
    def test_comma_separated_cors_origins(
        self, monkeypatch: pytest.MonkeyPatch, given: str, expected: list[str]
    ) -> None:
        assert build({"CVED_CORS_ORIGINS": given}, monkeypatch).cors_origins == expected

    def test_comma_separated_providers(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = build(
            {"CVED_DETECTOR_PROVIDERS": "CoreMLExecutionProvider,CPUExecutionProvider"},
            monkeypatch,
        )
        assert settings.detector_providers == [
            "CoreMLExecutionProvider",
            "CPUExecutionProvider",
        ]

    def test_empty_provider_list_falls_back_to_automatic_selection(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert build({"CVED_DETECTOR_PROVIDERS": " , "}, monkeypatch).detector_providers is None


class TestGuardrails:
    def test_retries_cannot_exceed_three(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A runaway retry loop must be unconfigurable, not just discouraged."""
        with pytest.raises(ValidationError):
            build({"CVED_REVIEW_MAX_RETRIES": "10"}, monkeypatch)

    @pytest.mark.parametrize("value", ["0", "1", "2", "3"])
    def test_permitted_retry_counts(self, monkeypatch: pytest.MonkeyPatch, value: str) -> None:
        assert build({"CVED_REVIEW_MAX_RETRIES": value}, monkeypatch).review_max_retries == int(
            value
        )

    def test_max_clip_must_not_be_shorter_than_min_clip(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ValidationError, match="max_clip_seconds"):
            build(None, monkeypatch, min_clip_seconds=20.0, max_clip_seconds=5.0)

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("conf_threshold", 1.5),
            ("conf_threshold", -0.1),
            ("iou_threshold", 2.0),
            ("min_event_objects", 0),
            ("max_clip_seconds", 0.0),
            ("review_keyframes", 0),
            ("review_keyframes", 99),
            ("review_concurrency", 0),
            ("review_concurrency", 50),
            ("frame_stride", -1),
            ("preview_max_width", 10),
        ],
    )
    def test_out_of_range_values_are_rejected(
        self, monkeypatch: pytest.MonkeyPatch, field: str, value: object
    ) -> None:
        with pytest.raises(ValidationError):
            build(None, monkeypatch, **{field: value})

    def test_invalid_log_level_is_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with pytest.raises(ValidationError):
            build({"CVED_LOG_LEVEL": "CHATTY"}, monkeypatch)

    def test_unknown_variables_are_ignored(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An unrelated CVED_* variable must not stop the service booting."""
        settings = build({"CVED_SOMETHING_ELSE": "1"}, monkeypatch)
        assert settings.port == 8000


class TestSecretsAndHelpers:
    def test_api_key_is_not_printed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = build({"CVED_API_KEY": "topsecret"}, monkeypatch)
        assert "topsecret" not in repr(settings)
        assert settings.api_key is not None
        assert settings.api_key.get_secret_value() == "topsecret"

    def test_llm_api_key_is_not_printed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = build({"CVED_LLM_API_KEY": "sk-local"}, monkeypatch)
        assert "sk-local" not in repr(settings)
        assert settings.llm_api_key.get_secret_value() == "sk-local"

    def test_buffer_seconds_is_the_retention_budget(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = build(None, monkeypatch, pre_event_seconds=3.0, post_event_seconds=7.0)
        assert settings.buffer_seconds == pytest.approx(10.0)

    def test_ensure_directories_creates_everything_written_to(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        settings = build(
            None,
            monkeypatch,
            output_dir=tmp_path / "out",
            weights_dir=tmp_path / "weights",
            db_path=tmp_path / "db" / "events.db",
        )
        settings.ensure_directories()

        assert (tmp_path / "out").is_dir()
        assert (tmp_path / "weights").is_dir()
        assert (tmp_path / "db").is_dir()

    def test_ensure_directories_is_idempotent(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        settings = build(None, monkeypatch, output_dir=tmp_path / "out")
        settings.ensure_directories()
        settings.ensure_directories()
        assert (tmp_path / "out").is_dir()
