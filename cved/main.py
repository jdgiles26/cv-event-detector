"""Console entrypoint: ``cved`` or ``python -m cved``.

Subcommands:

``serve``     run the HTTP service and operator console (the default)
``weights``   list or fetch checksum-verified detector weights
``config``    print the effective configuration
``process``   run the pipeline over a video file without starting a server

``process`` exists because the common first question about a new camera — "would
this have triggered anything?" — should not require running a service, opening a
browser and submitting a stream. It runs the identical pipeline and writes the
same clips, metadata and database rows.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from . import __version__
from .config import Settings, get_settings

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------- parsing
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cved",
        description=(
            "CV Event Detector — portable event detection with local open-source model review."
        ),
    )
    parser.add_argument("--version", action="version", version=f"cved {__version__}")

    # Pre-subcommand flags, kept so the previous invocation style still works.
    parser.add_argument("--host", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--port", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--detector", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--review", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--reload", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--print-config", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--fetch-weights", action="store_true", help=argparse.SUPPRESS)

    sub = parser.add_subparsers(dest="command")

    serve = sub.add_parser("serve", help="Run the HTTP service and console.")
    serve.add_argument("--host", default=None, help="Bind address.")
    serve.add_argument("--port", type=int, default=None, help="Bind port.")
    serve.add_argument(
        "--detector",
        default=None,
        help="Detector name (yolox-nano, yolox-tiny, yolox-s) or 'onnx:/path.onnx'.",
    )
    serve.add_argument("--review", action="store_true", help="Enable local VLM event review.")
    serve.add_argument("--reload", action="store_true", help="Auto-reload (development only).")

    weights = sub.add_parser("weights", help="Manage detector weights.")
    weights_sub = weights.add_subparsers(dest="weights_command")
    weights_sub.add_parser("list", help="Show the registry and what is cached.")
    pull = weights_sub.add_parser("pull", help="Download and verify weights.")
    pull.add_argument(
        "name",
        nargs="?",
        default=None,
        help="Weight name. Defaults to the configured detector.",
    )

    config = sub.add_parser("config", help="Print the effective configuration.")
    config.add_argument("--format", choices=("json", "env"), default="json", help="Output format.")

    process = sub.add_parser(
        "process", help="Run the pipeline over a video file and report events."
    )
    process.add_argument("video", help="Path to a video file.")
    process.add_argument("--prompt", default=None, help="Target classes, e.g. 'person . car'.")
    process.add_argument("--threshold", type=float, default=None, help="Detection confidence.")
    process.add_argument(
        "--min-objects",
        type=int,
        default=None,
        help="Simultaneous objects that open an event.",
    )
    process.add_argument("--output", default=None, help="Directory for clips and metadata.")
    process.add_argument("--detector", default=None, help="Detector name or 'onnx:/path.onnx'.")
    process.add_argument("--json", action="store_true", help="Print the event list as JSON.")
    process.add_argument("--quiet", action="store_true", help="Suppress the progress line.")

    sub.add_parser("version", help="Print the version.")
    return parser


def effective_settings(args: argparse.Namespace) -> Settings:
    """Apply CLI overrides on top of the environment-derived settings."""
    settings = get_settings()
    overrides: dict[str, object] = {}

    for flag, field in (
        ("host", "host"),
        ("port", "port"),
        ("detector", "detector"),
    ):
        value = getattr(args, flag, None)
        if value:
            overrides[field] = value
    if getattr(args, "review", False):
        overrides["review_enabled"] = True
    if getattr(args, "threshold", None) is not None:
        overrides["conf_threshold"] = args.threshold
    if getattr(args, "min_objects", None) is not None:
        overrides["min_event_objects"] = args.min_objects
    if getattr(args, "output", None):
        overrides["output_dir"] = Path(args.output).expanduser()
        overrides["db_path"] = Path(args.output).expanduser() / "events.db"

    return settings.model_copy(update=overrides) if overrides else settings


# ------------------------------------------------------------------- commands
def command_weights(args: argparse.Namespace, settings: Settings) -> int:
    from .detect.registry import describe_available
    from .detect.weights import WeightError, resolve_weights

    if getattr(args, "weights_command", None) == "list":
        settings.weights_dir.mkdir(parents=True, exist_ok=True)
        print(f"weights directory: {settings.weights_dir}\n")
        print(f"{'name':<14} {'input':<10} {'size':>8}  {'license':<12} cached")
        for spec in describe_available():
            cached = any(settings.weights_dir.glob("*.onnx"))
            name = str(spec["name"])
            try:
                resolve_weights(name, settings.weights_dir, allow_download=False)
                cached = True
            except WeightError:
                cached = False
            size = f"{spec['size_mb']} MB"
            dims = "x".join(str(value) for value in spec["input_size"])
            print(
                f"{name:<14} {dims:<10} {size:>8}  {str(spec['license']):<12} "
                f"{'yes' if cached else 'no'}"
            )
        return 0

    name = getattr(args, "name", None) or settings.detector
    settings.ensure_directories()
    try:
        path, spec = resolve_weights(name, settings.weights_dir, allow_download=True)
    except WeightError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    label = f" ({spec.license})" if spec else ""
    print(f"weights ready: {path}{label}")
    return 0


def command_config(args: argparse.Namespace, settings: Settings) -> int:
    payload = settings.model_dump(mode="json")
    for secret in ("api_key", "llm_api_key"):
        if payload.get(secret) is not None:
            payload[secret] = "***set***"

    if getattr(args, "format", "json") == "env":
        for key, value in sorted(payload.items()):
            if isinstance(value, list):
                value = ",".join(str(item) for item in value)
            elif isinstance(value, bool):
                value = "true" if value else "false"
            print(f"CVED_{key.upper()}={value if value is not None else ''}")
        return 0

    print(json.dumps(payload, indent=2, default=str))
    return 0


def command_process(args: argparse.Namespace, settings: Settings) -> int:
    """Run one video file through the real pipeline, with no server."""
    from .detect.registry import build_detector
    from .manager import PipelineParams
    from .store.sqlite_store import EventStore
    from .telemetry.metrics import get_metrics
    from .worker import StreamConfig, StreamState, StreamWorker

    video = Path(args.video).expanduser()
    if not video.is_file():
        print(f"error: not a file: {video}", file=sys.stderr)
        return 1

    settings.ensure_directories()
    params = PipelineParams.from_settings(settings)

    detector = build_detector(settings)
    store = EventStore(settings.db_path or settings.output_dir / "events.db")
    worker = StreamWorker(
        StreamConfig(
            stream_id=f"cli-{int(time.time())}",
            stream_url=str(video),
            pipeline_id="cli",
            stream_name=video.stem,
            output_dir=settings.output_dir,
            prompt=args.prompt,
            overlay=settings.overlay,
            min_event_objects=params.minimum_detection_threshold,
            frame_stride=params.frame_skip_interval,
            min_clip_seconds=min(params.min_clip_duration, params.max_clip_duration),
            max_clip_seconds=params.max_clip_duration,
        ),
        settings=settings,
        detector=detector,
        store=store,
        metrics=get_metrics() if settings.metrics_enabled else None,
    )

    if not args.quiet:
        print(
            f"Processing {video.name} with {getattr(detector, 'name', 'detector')} "
            f"on {', '.join(getattr(detector, 'providers', [])) or 'cpu'}",
            file=sys.stderr,
        )

    started = time.monotonic()
    worker.start()
    try:
        while worker.is_alive:
            worker.wait(0.5)
            if not args.quiet:
                print(
                    f"\r  {worker.frames_processed} frames · "
                    f"{worker.detections_total} detections · "
                    f"{worker.events_written} events · "
                    f"{worker.observed_fps:.1f} fps",
                    end="",
                    file=sys.stderr,
                    flush=True,
                )
    except KeyboardInterrupt:
        print("\ninterrupted; stopping...", file=sys.stderr)
        worker.stop(10.0)
    finally:
        if not args.quiet:
            print(file=sys.stderr)

    elapsed = time.monotonic() - started
    records, total = store.query(limit=500)
    mine = [record for record in records if record.stream_id == worker.config.stream_id]

    if args.json:
        print(
            json.dumps(
                {
                    "video": str(video),
                    "state": worker.state.value,
                    "error": worker.error,
                    "frames_read": worker.frames_read,
                    "frames_processed": worker.frames_processed,
                    "detections": worker.detections_total,
                    "elapsed_seconds": round(elapsed, 2),
                    "events": [record.to_payload() for record in mine],
                },
                indent=2,
                default=str,
            )
        )
    else:
        print(
            f"\n{worker.frames_processed} frames in {elapsed:.1f}s "
            f"({worker.frames_processed / elapsed if elapsed else 0:.1f} fps), "
            f"{worker.detections_total} detections, {len(mine)} events"
        )
        for record in mine:
            counts = ", ".join(
                f"{count}x {name}" for name, count in sorted(record.class_counts.items())
            )
            print(
                f"  {record.created_at}  {record.duration_seconds:>5.1f}s  "
                f"peak {record.peak_objects:<3} {counts or '-'}"
            )
            if record.clip_path:
                print(f"      {record.clip_path}")
        if not mine:
            print("  (no events; try --min-objects or a lower --threshold)")
        print(f"\nStored in {store.path} ({total} events total)")

    store.close()
    detector.close()
    return 0 if worker.state is not StreamState.ERROR else 1


def command_serve(args: argparse.Namespace, settings: Settings) -> int:
    import uvicorn

    from .api.app import create_app

    settings.ensure_directories()
    if getattr(args, "reload", False):
        uvicorn.run(
            "cved.api.app:build",
            factory=True,
            host=settings.host,
            port=settings.port,
            reload=True,
            log_level=settings.log_level.lower(),
        )
    else:
        uvicorn.run(
            create_app(settings),
            host=settings.host,
            port=settings.port,
            log_level=settings.log_level.lower(),
        )
    return 0


# ----------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = effective_settings(args)

    command = args.command
    # The previous flag-only interface maps onto the subcommands.
    if command is None:
        if args.print_config:
            command = "config"
        elif args.fetch_weights:
            command, args.weights_command = "weights", "pull"
        else:
            command = "serve"

    from .api.app import configure_logging

    # Only ``serve`` logs to stdout: every other subcommand prints a result
    # there, and a log line in the middle of it would corrupt the output.
    configure_logging(settings, stream=None if command == "serve" else sys.stderr)

    if command == "version":
        print(f"cved {__version__}")
        return 0
    if command == "config":
        return command_config(args, settings)
    if command == "weights":
        if getattr(args, "weights_command", None) is None:
            args.weights_command = "list"
        return command_weights(args, settings)
    if command == "process":
        return command_process(args, settings)
    return command_serve(args, settings)


if __name__ == "__main__":
    raise SystemExit(main())
