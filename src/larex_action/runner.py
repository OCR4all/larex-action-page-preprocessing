# SPDX-License-Identifier: MIT
import asyncio
import contextlib
import logging
import math
import multiprocessing
from multiprocessing.connection import Connection
from multiprocessing.context import SpawnProcess
from pathlib import PurePath

from larex_actions import ActionCancelled, ActionContext, ResultSubmissionError
from larex_actions.models import ActionFile

from .config import env
from .page_xml import quarter_turn, read_page, same_orientation, set_orientation, target_orientation
from .worker import PreprocessingOptions, WorkerRequest, WorkerResponse, WorkerStatus, worker

logger = logging.getLogger(__name__)

EXTENSIONS = {'.jpg': ('.jpg', '.jpeg'), '.tif': ('.tif', '.tiff'), '.png': ('.png',)}


class PageError(Exception):
    pass


VARIANT = 'original'


def _flag(action_input, name: str) -> bool:
    value = action_input.parameters.get(name, True)
    if not isinstance(value, bool):
        raise ValueError(f'{name} must be true or false, got {value!r}')
    return value


def _options(action_input) -> PreprocessingOptions:
    orientation = _flag(action_input, 'orientation')
    unwarping = _flag(action_input, 'unwarping')
    if not orientation and not unwarping:
        raise ValueError('Enable orientation or unwarping')
    return PreprocessingOptions(orientation=orientation, unwarping=unwarping, device=env.PADDLEOCR_DEVICE)


def _source_image(page, options: PreprocessingOptions) -> ActionFile:
    if not page.images:
        raise PageError('The page has no image')
    image = page.images[0]
    if options.unwarping and image.variant != VARIANT:
        raise PageError(
            f'Unwarping replaces the {VARIANT} image, but the {image.variant} image was selected; select {VARIANT}'
        )
    return image


def _page_xml(page) -> ActionFile:
    if not page.xml:
        raise PageError('The page has no PAGE XML')
    return page.xml[0]


def _image_file_name(image: ActionFile, extension: str) -> str:
    path = PurePath(image.file_name)
    if path.suffix.lower() in EXTENSIONS[extension]:
        return path.name
    return f'{image.file_name.split(".", 1)[0]}{extension}'


def _summary(current: float, orientation: float, unwarped: bool) -> str:
    if same_orientation(current, orientation):
        changes = ['orientation unchanged']
    else:
        changes = [f'orientation set to {orientation:g}°']
    if unwarped:
        changes.append('unwarped')
    return ', '.join(changes)


async def _process_page(ctx: ActionContext, process, connection, page, options: PreprocessingOptions, results) -> str:
    image = _source_image(page, options)
    xml_file = _page_xml(page)
    xml = await ctx.download_bytes(xml_file)
    info = read_page(xml)
    if options.unwarping and info.annotated:
        raise PageError('The page has annotations that unwarping would misalign; remove them or turn unwarping off')

    connection.send(WorkerRequest(image=await ctx.download_bytes(image), current_angle=quarter_turn(info.orientation)))
    result = await _receive(ctx, process, connection, env.ACTION_PROCESSING_TIMEOUT)
    if isinstance(result, WorkerStatus) and result.type == 'error':
        raise PageError(result.message or 'Worker error')
    if not isinstance(result, WorkerResponse):
        raise RuntimeError(f'Worker returned an unknown result type: {type(result).__name__}')

    unwarped = result.image is not None
    orientation = target_orientation(info.orientation, result.angle, unwarped)
    if not same_orientation(info.orientation, orientation):
        results.add_xml_bytes(page.id, set_orientation(xml, orientation), xml_file.file_name or f'{page.id}.xml')
    if unwarped:
        results.add_image_bytes(
            page_id=page.id,
            content=result.image,
            file_name=_image_file_name(image, result.extension),
            variant=VARIANT,
            mime_type=result.mime_type,
        )
    return _summary(info.orientation, orientation, unwarped)


def _calculate_progress(page: int, total: int) -> int:
    return page * 100 // total


def _start_worker(*args: object) -> tuple[SpawnProcess, Connection]:
    """
    Spawn a new worker process.
    Args:
        *args: Extra arguments passed to the worker after its pipe connection.
    Returns:
        The worker process and the parent end of the pipe used to talk to it.
    """
    context = multiprocessing.get_context('spawn')
    connection, child_connection = context.Pipe()
    process = context.Process(target=worker, args=(child_connection, *args))

    process.start()
    child_connection.close()
    return process, connection


async def _stop_worker(process: SpawnProcess, connection: Connection, graceful: bool = True) -> None:
    """
    Stop the worker and close the pipe.
    Args:
        process: The worker process to stop.
        connection: The pipe connection to the worker. It is closed afterwards.
        graceful: If True, ask the worker to exit and give it a grace period first. Use False for a
                  worker that is busy or stuck, because it would never read the stop signal.
    """
    if graceful and process.is_alive():
        with contextlib.suppress(EOFError, OSError):
            connection.send(None)
        await asyncio.to_thread(process.join, 10)

    if process.is_alive():
        logger.warning('Terminating worker process')
        process.terminate()
        await asyncio.to_thread(process.join, 5)
        if process.is_alive():
            logger.warning('Worker ignored SIGTERM; killing process')
            process.kill()

    await asyncio.to_thread(process.join)
    connection.close()


async def _check_cancelled(ctx: ActionContext) -> None:
    """
    Check if the action was cancelled from LAREX.
    Args:
        ctx: The ActionContext provided by the SDK.
    Raises:
        ActionCancelled: If the action was cancelled.
    """
    try:
        await ctx.check_cancelled()
    except ActionCancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.debug(f'ctx.check_cancelled() raised an error: {exc}')


async def _receive(
    ctx: ActionContext, process: SpawnProcess, connection: Connection, timeout: int | None
) -> WorkerResponse | WorkerStatus:
    """
    Wait for the next message from the worker.
    Args:
        ctx: The ActionContext provided by the SDK.
        process: The worker process to monitor.
        connection: The pipe connection used to receive the worker's message.
        timeout: Maximum time to wait in seconds, or None to wait indefinitely.
    Raises:
        TimeoutError: If the timeout is reached.
        RuntimeError: If the worker exits unexpectedly before sending a message.
    Returns:
        The received message.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout if timeout is not None else math.inf
    next_cancel_check = 0.0

    while True:
        if loop.time() >= next_cancel_check:
            await _check_cancelled(ctx)
            next_cancel_check = loop.time() + 1.0

        remaining = deadline - loop.time()
        if remaining <= 0:
            raise TimeoutError(f'Worker timed out after {timeout} seconds')

        if connection.poll(min(0.1, remaining)):
            with contextlib.suppress(EOFError):
                return await asyncio.to_thread(connection.recv)
        elif process.is_alive() or connection.poll(0):
            continue

        await asyncio.to_thread(process.join, 1)
        raise RuntimeError(f'Worker exited unexpectedly with code {process.exitcode}')


async def _wait_until_loaded(ctx: ActionContext, process: SpawnProcess, connection: Connection) -> None:
    """
    Wait for the worker to report that it finished loading. The first message of a worker must be
    a WorkerStatus: 'loaded' on success, 'error' if loading failed.
    Args:
        ctx: The ActionContext provided by the SDK.
        process: The freshly started worker process.
        connection: The pipe connection to the worker.
    Raises:
        RuntimeError: If loading failed, timed out, or the worker died while loading.
    """
    await ctx.heartbeat(status_message='Loading worker', raise_on_cancel=True)

    try:
        status = await _receive(ctx, process, connection, env.ACTION_LOADING_TIMEOUT)
    except TimeoutError:
        raise RuntimeError(f'Worker did not finish loading within {env.ACTION_LOADING_TIMEOUT} seconds') from None
    except RuntimeError as exc:
        raise RuntimeError(f'{exc} while loading') from None

    if isinstance(status, WorkerStatus):
        if status.type == 'loaded':
            logger.info('Worker loaded')
            return
        if status.type == 'error':
            raise RuntimeError(f'Worker failed to load: {status.message}')
    raise RuntimeError(f'Worker sent an unexpected message while loading: {type(status).__name__}')


async def _run(ctx: ActionContext) -> None:
    action_input = await ctx.pull_input()
    if not action_input.pages:
        await ctx.fail('Action input is empty')
        return

    await ctx.heartbeat(status_message='Initialize action', raise_on_cancel=True)

    total = len(action_input.pages)
    logger.info(f'Starting worker for {total} pages(s)')

    try:
        options = _options(action_input)
    except ValueError as exc:
        await ctx.fail(str(exc))
        return
    args = (options,)

    process, connection = _start_worker(*args)

    succeeded = 0
    restart_needed = False
    try:
        await _wait_until_loaded(ctx, process, connection)
        for i, page in enumerate(action_input.pages, start=1):
            prefix = f'[{i}/{total}]'

            if restart_needed:
                logger.info(f'{prefix} Restarting worker after timeout')
                process, connection = _start_worker(*args)
                restart_needed = False
                await _wait_until_loaded(ctx, process, connection)

            await ctx.heartbeat(
                progress_percent=_calculate_progress(i - 1, total),
                status_message=f'{page.name} ({i}/{total})',
                raise_on_cancel=True,
            )

            logger.debug(f'{prefix} Processing page {page.name}')
            results = ctx.result_builder()

            try:
                summary = await _process_page(ctx, process, connection, page, options, results)
                message = f'{prefix} {page.name}: {summary}'
                status = 'SUCCEEDED'
                logger.debug(message)
                succeeded += 1

            except PageError as exc:
                message = f'{prefix} Action failed for {page.name}: {exc}'
                status = 'FAILED'
                logger.error(message)

            except (asyncio.CancelledError, ActionCancelled):
                raise

            except TimeoutError:
                timeout = env.ACTION_PROCESSING_TIMEOUT
                logger.error(f'{prefix} Worker timed out after {timeout} seconds while processing {page.name}')
                if env.ACTION_TIMEOUT_MODE != 'fail_page':
                    raise
                message = f'{prefix} Action timed out for {page.name} after {env.ACTION_PROCESSING_TIMEOUT} seconds'
                status = 'FAILED'
                await _stop_worker(process, connection, graceful=False)
                restart_needed = True

            except Exception as exc:
                message = f'{prefix} Action failed for {page.name}: {type(exc).__name__} {exc}'
                status = 'FAILED'
                logger.exception(message)

            try:
                await ctx.submit_page_results(page.id, results, message, page_status=status, reason=message)
                await ctx.heartbeat(progress_percent=_calculate_progress(i, total), raise_on_cancel=True)
            except ResultSubmissionError as exc:
                if exc.response.status_code == 403 and 'cancelled' in str(exc).lower():
                    raise ActionCancelled('Run was cancelled') from exc
                raise

        if not restart_needed:
            await _stop_worker(process, connection)
            if process.exitcode != 0:
                message = f'Worker exited with code {process.exitcode}'
                logger.error(message)
                await ctx.fail(message)
                return

        message = f'Successfully processed {succeeded}/{total} element(s)'
        logger.info(message)
        await ctx.complete(message=message)

    except (asyncio.CancelledError, ActionCancelled):
        logger.info('Action cancelled')
        raise

    except RuntimeError as exc:
        logger.error(str(exc))
        await ctx.fail(str(exc))

    except Exception:
        logger.exception('Unexpected action failure')
        await ctx.fail('Action failed')

    finally:
        await _stop_worker(process, connection, graceful=False)


async def runner(ctx: ActionContext) -> None:
    async with env.RUN_SEMAPHORE:
        await _run(ctx)
