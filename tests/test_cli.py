"""Command-line interface.

``cved process`` runs the real pipeline, so these tests encode a real video and
assert on the clips, the database rows and the JSON the command prints. The
commands are invoked through ``main()`` in-process rather than as a subprocess,
so a failure points at the line that caused it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cved.config import Settings, reset_settings_cache
from cved.main import build_parser, effective_settings, main
from tests.videogen import GeneratedVideo


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch, settings: Settings):
    """Run CLI commands against the isolated test settings."""
    import cved.main as module

    monkeypatch.setattr(module, "get_settings", lambda: settings)
    reset_settings_cache()
    return main


class TestParsing:
    def test_no_arguments_defaults_to_serve(self) -> None:
        args = build_parser().parse_args([])
        assert args.command is None  # resolved to "serve" in main()

    @pytest.mark.parametrize(
        "argv",
        [
            ["serve"],
            ["weights"],
            ["config"],
            ["process", "clip.mp4"],
            ["version"],
        ],
    )
    def test_subcommands_are_registered(self, argv: list[str]) -> None:
        assert build_parser().parse_args(argv).command == argv[0]

    def test_legacy_flags_still_parse(self) -> None:
        """The previous interface was flags only; it must keep working."""
        args = build_parser().parse_args(["--print-config"])
        assert args.print_config is True
        args = build_parser().parse_args(["--fetch-weights"])
        assert args.fetch_weights is True

    def test_serve_overrides(self) -> None:
        args = build_parser().parse_args(
            ["serve", "--host", "127.0.0.1", "--port", "9100", "--review"]
        )
        assert (args.host, args.port, args.review) == ("127.0.0.1", 9100, True)

    def test_unknown_subcommand_exits(self) -> None:
        with pytest.raises(SystemExit):
            build_parser().parse_args(["teleport"])


class TestEffectiveSettings:
    def test_overrides_are_applied(self, settings: Settings) -> None:
        args = build_parser().parse_args(
            ["serve", "--port", "9100", "--detector", "yolox-tiny", "--review"]
        )
        import cved.main as module

        original = module.get_settings
        module.get_settings = lambda: settings  # type: ignore[assignment]
        try:
            resolved = effective_settings(args)
        finally:
            module.get_settings = original  # type: ignore[assignment]

        assert resolved.port == 9100
        assert resolved.detector == "yolox-tiny"
        assert resolved.review_enabled is True
        assert settings.port != 9100, "the base settings must not be mutated"

    def test_process_output_redirects_the_database_too(
        self, settings: Settings, tmp_path: Path
    ) -> None:
        args = build_parser().parse_args(["process", "x.mp4", "--output", str(tmp_path / "runs")])
        import cved.main as module

        original = module.get_settings
        module.get_settings = lambda: settings  # type: ignore[assignment]
        try:
            resolved = effective_settings(args)
        finally:
            module.get_settings = original  # type: ignore[assignment]

        assert resolved.output_dir == tmp_path / "runs"
        assert resolved.db_path == tmp_path / "runs" / "events.db"


class TestVersionAndConfig:
    def test_version(self, cli, capsys: pytest.CaptureFixture) -> None:
        assert cli(["version"]) == 0
        assert capsys.readouterr().out.startswith("cved ")

    def test_config_is_valid_json(self, cli, capsys: pytest.CaptureFixture) -> None:
        assert cli(["config"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["detector"] == "yolox-nano"
        assert payload["min_event_objects"] == 2

    def test_config_does_not_print_secrets(
        self, monkeypatch: pytest.MonkeyPatch, settings: Settings, capsys
    ) -> None:
        import cved.main as module

        secret = settings.model_copy(
            update={"api_key": __import__("pydantic").SecretStr("hunter2")}
        )
        monkeypatch.setattr(module, "get_settings", lambda: secret)

        assert main(["config"]) == 0
        output = capsys.readouterr().out
        assert "hunter2" not in output
        assert json.loads(output)["api_key"] == "***set***"

    def test_config_env_format_is_shell_sourceable(
        self, cli, capsys: pytest.CaptureFixture
    ) -> None:
        assert cli(["config", "--format", "env"]) == 0
        lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
        assert lines
        for line in lines:
            assert line.startswith("CVED_")
            assert "=" in line
        assert any(line.startswith("CVED_DETECTOR=") for line in lines)

    def test_legacy_print_config_flag(self, cli, capsys: pytest.CaptureFixture) -> None:
        assert cli(["--print-config"]) == 0
        assert json.loads(capsys.readouterr().out)["detector"] == "yolox-nano"


class TestWeights:
    def test_list_shows_the_registry_and_what_is_cached(
        self, cli, capsys: pytest.CaptureFixture
    ) -> None:
        assert cli(["weights", "list"]) == 0
        output = capsys.readouterr().out

        assert "yolox-nano" in output
        assert "yolox-tiny" in output
        assert "Apache-2.0" in output
        # The session fixture has already cached the default weights.
        nano = next(line for line in output.splitlines() if line.startswith("yolox-nano"))
        assert nano.strip().endswith("yes")

    def test_weights_without_a_subcommand_lists(self, cli, capsys: pytest.CaptureFixture) -> None:
        assert cli(["weights"]) == 0
        assert "yolox-nano" in capsys.readouterr().out

    def test_pull_reports_the_cached_file(self, cli, capsys: pytest.CaptureFixture) -> None:
        assert cli(["weights", "pull", "yolox-nano"]) == 0
        output = capsys.readouterr().out
        assert "weights ready" in output
        assert "Apache-2.0" in output

    def test_pull_of_an_unknown_name_fails_cleanly(
        self, cli, capsys: pytest.CaptureFixture
    ) -> None:
        assert cli(["weights", "pull", "yolox-enormous"]) == 1
        assert "error:" in capsys.readouterr().err


class TestProcess:
    def test_missing_file_is_reported(self, cli, capsys: pytest.CaptureFixture) -> None:
        assert cli(["process", "/nonexistent/clip.mp4"]) == 1
        assert "not a file" in capsys.readouterr().err

    def test_a_real_video_is_processed_and_reported(
        self, cli, event_video: GeneratedVideo, settings: Settings, capsys
    ) -> None:
        assert cli(["process", str(event_video.path), "--prompt", "dog", "--quiet"]) == 0

        output = capsys.readouterr().out
        assert f"{event_video.frame_count} frames" in output
        assert "2x dog" in output
        assert "events" in output

        clips = list(settings.output_dir.glob("*.mp4"))
        assert clips, "no clip was written"
        assert clips[0].stat().st_size > 1000
        assert (settings.output_dir / "events.db").is_file()

    def test_json_output_is_machine_readable(
        self, cli, event_video: GeneratedVideo, capsys: pytest.CaptureFixture
    ) -> None:
        """Log lines must not reach stdout and corrupt the JSON."""
        assert cli(["process", str(event_video.path), "--prompt", "dog", "--json", "--quiet"]) == 0

        payload = json.loads(capsys.readouterr().out)
        assert payload["state"] == "completed"
        assert payload["error"] is None
        assert payload["frames_processed"] == event_video.frame_count
        assert payload["detections"] > 0
        assert payload["events"]

        event = payload["events"][0]
        assert event["class_counts"]["dog"] >= 2
        assert event["video"]["browser_playable"] in (True, False)
        assert Path(event["keyframe_urls"][0]).name.startswith("keyframe") is False

    def test_a_quiet_video_reports_no_events(
        self, cli, empty_video: GeneratedVideo, capsys: pytest.CaptureFixture
    ) -> None:
        assert cli(["process", str(empty_video.path), "--json", "--quiet"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["events"] == []

    def test_min_objects_override_suppresses_the_event(
        self, cli, event_video: GeneratedVideo, capsys: pytest.CaptureFixture
    ) -> None:
        assert (
            cli(
                [
                    "process",
                    str(event_video.path),
                    "--prompt",
                    "dog",
                    "--min-objects",
                    "9",
                    "--json",
                    "--quiet",
                ]
            )
            == 0
        )
        payload = json.loads(capsys.readouterr().out)
        assert payload["detections"] > 0
        assert payload["events"] == []

    def test_output_directory_is_honoured(
        self, cli, event_video: GeneratedVideo, tmp_path: Path, capsys
    ) -> None:
        destination = tmp_path / "runs"
        assert (
            cli(
                [
                    "process",
                    str(event_video.path),
                    "--prompt",
                    "dog",
                    "--output",
                    str(destination),
                    "--quiet",
                ]
            )
            == 0
        )
        capsys.readouterr()
        assert list(destination.glob("*.mp4"))
        assert (destination / "events.db").is_file()
