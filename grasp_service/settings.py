"""The settings of the service, read once at start from the flags of the
start command and the `GRASP_SERVICE_*` environment variables.

A flag wins over its variable. The API token has no flag, because a flag
shows in the process list. A bad value refuses the start with a
`SettingsError` that names the flag or the variable.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from grasp_service.points import MIN_POINTS


class SettingsError(ValueError):
    """A setting has a bad value or is missing."""


@dataclass(frozen=True)
class Settings:
    config: Path
    """The checkpoint root, with the folders `gen/` and `dis/`."""
    assets_dir: Path
    grippers: tuple[str, ...]
    host: str
    port: int
    api_token: str | None
    num_grasps: int
    max_queue: int
    queue_timeout_s: float
    max_points: int
    max_body_bytes: int


def _folder(text: str) -> Path:
    path = Path(text)
    if not path.is_dir():
        raise ValueError(f"{text} is not a folder")
    return path


def _grippers(text: str) -> tuple[str, ...]:
    names = [name.strip() for name in text.split(",") if name.strip()]
    if not names:
        raise ValueError("names no gripper")
    return tuple(dict.fromkeys(names))


def _integer(least: int, most: int | None = None) -> Callable[[str], int]:
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise ValueError(f"{text!r} is not an integer") from None
        if value < least or (most is not None and value > most):
            span = f"from {least} to {most}" if most is not None else f">= {least}"
            raise ValueError(f"{value} is out of range ({span})")
        return value

    return parse


def _positive_seconds(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{text!r} is not a number") from None
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{text} is out of range (a finite number > 0)")
    return value


def _token(text: str) -> str:
    # A token must pass in an HTTP header and compare as bytes.
    if not text:
        raise ValueError("is set but empty")
    if not all("!" <= character <= "~" for character in text):
        raise ValueError("must hold visible ASCII characters only")
    return text


REQUIRED = object()


@dataclass(frozen=True)
class Option:
    field: str
    flag: str | None
    variable: str
    parse: Callable[[str], Any]
    default: Any
    help: str


OPTIONS = (
    Option(
        "config",
        "--config",
        "GRASP_SERVICE_CONFIG",
        _folder,
        REQUIRED,
        "checkpoint root, with gen/ and dis/",
    ),
    Option(
        "assets_dir",
        "--assets-dir",
        "GRASP_SERVICE_ASSETS_DIR",
        _folder,
        REQUIRED,
        "assets folder of GraspGenX",
    ),
    Option(
        "grippers",
        "--grippers",
        "GRASP_SERVICE_GRIPPERS",
        _grippers,
        ("openarm_v2",),
        "grippers to serve, separated by commas",
    ),
    Option(
        "host", "--host", "GRASP_SERVICE_HOST", str, "0.0.0.0", "address to listen on"
    ),
    Option(
        "port",
        "--port",
        "GRASP_SERVICE_PORT",
        _integer(1, 65535),
        8600,
        "port to listen on",
    ),
    Option(
        "api_token",
        None,
        "GRASP_SERVICE_API_TOKEN",
        _token,
        None,
        "bearer token of POST /v1/grasps; not set: no token is checked",
    ),
    Option(
        "num_grasps",
        "--num-grasps",
        "GRASP_SERVICE_NUM_GRASPS",
        _integer(1),
        200,
        "grasps that the model samples and keeps for each request",
    ),
    Option(
        "max_queue",
        "--max-queue",
        "GRASP_SERVICE_MAX_QUEUE",
        _integer(0),
        4,
        "requests that wait while one runs; one more gets 429",
    ),
    Option(
        "queue_timeout_s",
        "--queue-timeout-s",
        "GRASP_SERVICE_QUEUE_TIMEOUT_S",
        _positive_seconds,
        10.0,
        "longest wait for the model, in seconds",
    ),
    Option(
        "max_points",
        "--max-points",
        "GRASP_SERVICE_MAX_POINTS",
        _integer(MIN_POINTS),
        20000,
        "most points of one request",
    ),
    Option(
        "max_body_bytes",
        "--max-body-bytes",
        "GRASP_SERVICE_MAX_BODY_BYTES",
        _integer(1),
        1048576,
        "largest request body, in bytes",
    ),
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m grasp_service",
        description="A stateless HTTP service in front of GraspGenX.",
    )
    for option in OPTIONS:
        if option.flag is None:
            continue
        default = "required" if option.default is REQUIRED else option.default
        if isinstance(default, tuple):
            default = ",".join(default)
        parser.add_argument(
            option.flag,
            dest=option.field,
            metavar="VALUE",
            help=f"{option.help} (${option.variable}; default: {default})",
        )
    return parser


def parse_settings(argv: Sequence[str], environ: Mapping[str, str]) -> Settings:
    """The settings from the flags `argv` and the variables `environ`."""
    flags = vars(_parser().parse_args(list(argv)))
    values = {}
    for option in OPTIONS:
        text, source = flags.get(option.field), option.flag
        if text is None:
            text, source = environ.get(option.variable), option.variable
        if text is None:
            if option.default is REQUIRED:
                raise SettingsError(f"{option.flag} (or {option.variable}) is required")
            values[option.field] = option.default
            continue
        try:
            values[option.field] = option.parse(text)
        except ValueError as error:
            raise SettingsError(f"{source}: {error}") from None
    return Settings(**values)
