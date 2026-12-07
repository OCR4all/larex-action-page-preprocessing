# SPDX-License-Identifier: MIT
import logging
from dataclasses import dataclass
from multiprocessing.connection import Connection
from typing import Literal

from .config import env

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG if env.ACTION_DEBUG else logging.INFO)


@dataclass(frozen=True)
class PreprocessingOptions:
    orientation: bool
    unwarping: bool
    device: str | None


@dataclass
class WorkerRequest:
    """Inputs for the worker process"""

    image: bytes
    current_angle: int


@dataclass
class WorkerResponse:
    """Worker outputs on success"""

    angle: int | None
    image: bytes | None
    extension: str
    mime_type: str


@dataclass
class WorkerStatus:
    """Status message from the worker"""

    type: Literal['loaded', 'error']
    message: str | None = None


def _send(connection: Connection, message: object) -> bool:
    """Send a message to the parent. Returns False if the parent is gone."""
    try:
        connection.send(message)
    except OSError:
        logger.warning(f'Could not send {type(message).__name__} to parent')
        return False
    return True


def load_models(options: PreprocessingOptions):
    from paddleocr import DocImgOrientationClassification, TextImageUnwarping

    from .engine import ORIENTATION_MODEL, UNWARPING_MODEL, Models

    kwargs = {'device': options.device} if options.device else {}
    return Models(
        orientation=(
            DocImgOrientationClassification(model_name=ORIENTATION_MODEL, **kwargs) if options.orientation else None
        ),
        unwarping=TextImageUnwarping(model_name=UNWARPING_MODEL, **kwargs) if options.unwarping else None,
    )


def process(models, request: WorkerRequest) -> WorkerResponse:
    from .engine import correct

    correction = correct(models, request.image, request.current_angle)
    return WorkerResponse(
        angle=correction.angle,
        image=correction.image,
        extension=correction.extension,
        mime_type=correction.mime_type,
    )


def worker(connection: Connection, options: PreprocessingOptions) -> None:
    """
    Process-isolated action worker.

    Protocol:
    1. Send exactly one `WorkerStatus` after startup: 'loaded', or 'error' followed by exit if loading failed.
    2. For every request (`request = connection.recv()`), send exactly one `WorkerResponse`
       or `WorkerStatus('error', ...)` (`connection.send(obj)`).
    3. Exit when `None` is received or the parent closes the pipe.
    """
    logger.debug('Initialize worker')

    with connection:
        try:
            models = load_models(options)
        except Exception as exc:
            logger.exception('Failed to load worker')
            _send(connection, WorkerStatus('error', f'{type(exc).__name__} {exc}'))
            return

        if not _send(connection, WorkerStatus('loaded')):
            return

        while True:
            try:
                request = connection.recv()
            except (EOFError, OSError):
                logger.debug('Parent closed pipe; shutting down worker')
                break
            if request is None:
                logger.debug('Parent sent shutdown signal; shutting down worker')
                break

            try:
                if not isinstance(request, WorkerRequest):
                    raise TypeError(f'Unexpected request: {type(request).__name__}')
                connection.send(process(models, request))

            except Exception as exc:
                logger.exception('Failed to process element')
                if not _send(connection, WorkerStatus('error', f'{type(exc).__name__} {exc}')):
                    break

    logger.info('Worker stopped successfully')
