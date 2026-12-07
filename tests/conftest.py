# SPDX-License-Identifier: MIT
import os
from contextlib import ExitStack

os.environ.setdefault('LAREX_PROCESSOR_ID', 'page-preprocessing')
os.environ.setdefault('LAREX_DISPATCH_HMAC_SECRET', 'test-dispatch-secret')
os.environ.setdefault('LAREX_ALLOWED_CALLBACK_ORIGINS', '["https://larex.example.org"]')
os.environ.setdefault('LAREX_ROUTE_PREFIXES', '[]')
os.environ.setdefault('ACTION_LOADING_TIMEOUT', '30')

from larex_actions import ResultBuilder  # noqa: E402
from larex_actions.models import ActionInput  # noqa: E402


class FakeContext:
    def __init__(self, pages, *, parameters=None, target_selection=None, files=None):
        payload = {
            'protocolVersion': 1,
            'runId': 'run-1',
            'processorKey': 'page-preprocessing',
            'projectId': 'project-1',
            'parameters': parameters or {},
            'pages': pages,
        }
        if target_selection is not None:
            payload['targetSelection'] = target_selection
        self.input = ActionInput.model_validate(payload)
        self.files = files or {}
        self.outcomes = {}
        self.reasons = {}
        self.results = {}
        self.manifests = {}
        self.completed = None
        self.failed = None

    async def pull_input(self):
        return self.input

    async def heartbeat(self, progress_percent=None, status_message=None, *, raise_on_cancel=False):
        if raise_on_cancel:
            await self.check_cancelled()

    async def check_cancelled(self):
        return None

    async def download_bytes(self, file):
        return self.files[file.id]

    def result_builder(self):
        return ResultBuilder()

    async def submit_page_results(self, page_id, results, message, *, page_status, reason):
        self.outcomes[page_id] = page_status
        self.reasons[page_id] = reason
        with ExitStack() as stack:
            self.results[page_id] = [file for _, file in results.httpx_files(exit_stack=stack)[1:]]
            self.manifests[page_id] = results.manifest().files

    async def complete(self, message=None):
        self.completed = message

    async def fail(self, message):
        self.failed = message


def page(index, *, image=True, xml=True, file_name=None, variant='original', mime_type='image/png'):
    result = {'id': f'page-{index}', 'name': f'page {index}', 'images': [], 'xml': []}
    if image:
        result['images'].append(
            {
                'id': f'image-{index}',
                'fileName': file_name or f'page-{index}.png',
                'variant': variant,
                'mimeType': mime_type,
                'downloadUrl': f'https://larex.example.org/i/{index}',
            }
        )
    if xml:
        result['xml'].append(
            {
                'id': f'xml-{index}',
                'fileName': f'page-{index}.xml',
                'variant': 'original',
                'mimeType': 'application/xml',
                'downloadUrl': f'https://larex.example.org/x/{index}',
            }
        )
    return result


def page_xml(orientation=None, *, annotated=False):
    attribute = '' if orientation is None else f' orientation="{orientation}"'
    region = '<TextRegion id="r1"><Coords points="1,1 9,1 9,9 1,9"/></TextRegion>' if annotated else ''
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">'
        '<Metadata><Creator>test</Creator><Created>2026-01-01T00:00:00</Created>'
        '<LastChange>2026-01-01T00:00:00</LastChange></Metadata>'
        f'<Page imageFilename="page.png" imageWidth="40" imageHeight="60"{attribute}>{region}</Page>'
        '</PcGts>'
    ).encode()
