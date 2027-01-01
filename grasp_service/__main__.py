"""The start command of the service: `python -m grasp_service`.

It reads the settings and the gripper profiles, loads the model and times
a warm request, warns when a full waiting line cannot fit the queue timeout,
then serves the app with uvicorn in one process. The port opens only when
the model and the grippers are loaded.
"""

from __future__ import annotations

import logging
import os
import sys

from grasp_service.app import create_app
from grasp_service.gate import queue_timeout_warning
from grasp_service.profiles import ProfileError, load_profiles
from grasp_service.settings import SettingsError, parse_settings

# `asyncio.timeout` has a fix in 3.11.3.
MIN_PYTHON = (3, 11, 3)

logger = logging.getLogger("grasp_service")


def setup_logging() -> None:
    """Gives the service its own handler, so its lines show once whatever
    the root logger does."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def main(argv: list[str]) -> int:
    setup_logging()
    if sys.version_info < MIN_PYTHON:
        logger.error(
            "the service needs Python %s or later",
            ".".join(map(str, MIN_PYTHON)),
        )
        return 2
    try:
        settings = parse_settings(argv, os.environ)
        profiles = load_profiles(list(settings.grippers))
    except (SettingsError, ProfileError) as error:
        logger.error("the service cannot start: %s", error)
        return 2

    from grasp_service.graspgenx_backend import GraspGenXBackend

    logger.info("loading the model for %s", ", ".join(settings.grippers))
    backend = GraspGenXBackend(
        settings.config,
        settings.assets_dir,
        settings.grippers,
        num_grasps=settings.num_grasps,
        warm_up_points=settings.max_points,
    )
    for name, (first_s, timed_s) in backend.warm_up_times.items():
        logger.info(
            "warm-up of %s with %d points: first request %.3f s, timed request %.3f s",
            name,
            settings.max_points,
            first_s,
            timed_s,
        )
    longest_wait_s = settings.max_queue * backend.warm_inference_s
    warning = queue_timeout_warning(
        backend.warm_inference_s, settings.max_queue, settings.queue_timeout_s
    )
    if warning is None:
        logger.info(
            "a full line of %d requests waits up to %.2f s, within the queue "
            "timeout of %g s",
            settings.max_queue,
            longest_wait_s,
            settings.queue_timeout_s,
        )
    else:
        logger.warning(warning)

    import uvicorn

    app = create_app(backend, profiles, settings)
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        workers=1,
        access_log=False,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
