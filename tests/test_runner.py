# SPDX-License-Identifier: MIT
import importlib

import fake_worker
import pytest
from conftest import FakeContext, page, page_xml
from larex_actions.models import ActionFile
from lxml import etree

runner = importlib.import_module('larex_action.runner')


@pytest.fixture(autouse=True)
def use_fake_worker(monkeypatch):
    monkeypatch.setattr(runner, 'worker', fake_worker.worker)


def files(image, xml=None):
    return {'image-1': image, 'xml-1': xml or page_xml()}


def orientation(ctx, page_id='page-1'):
    xml = [content for name, content, _ in ctx.results[page_id] if name.endswith('.xml')]
    if not xml:
        return None
    root = etree.fromstring(xml[0])
    return next(root.iter('{*}Page')).get('orientation', '')


def images(ctx, page_id='page-1'):
    return [(file.variant, file.file_name) for file in ctx.manifests[page_id] if file.type == 'image']


def image_content(ctx, page_id='page-1'):
    return [content for name, content, _ in ctx.results[page_id] if not name.endswith('.xml')]


async def test_orientation_is_written_to_the_page_xml():
    ctx = FakeContext([page(1)], parameters={'unwarping': False}, files=files(b'sideways'))
    await runner.runner(ctx)
    assert ctx.failed is None
    assert ctx.completed == 'Successfully processed 1/1 element(s)'
    assert orientation(ctx) == '-90'
    assert images(ctx) == []
    assert [file.file_name for file in ctx.manifests['page-1']] == ['page-1.xml']
    assert ctx.reasons['page-1'] == '[1/1] page 1: orientation set to -90°'


async def test_orientation_keeps_annotations_and_any_image_variant():
    ctx = FakeContext(
        [page(1, variant='bin.png')],
        parameters={'unwarping': False},
        files=files(b'upside-down', page_xml(annotated=True)),
    )
    await runner.runner(ctx)
    assert ctx.outcomes == {'page-1': 'SUCCEEDED'}
    assert orientation(ctx) == '180'
    root = etree.fromstring(ctx.results['page-1'][0][1])
    assert next(root.iter('{*}TextRegion')).get('id') == 'r1'


async def test_upright_page_returns_nothing():
    ctx = FakeContext([page(1)], parameters={'unwarping': False}, files=files(b'upright'))
    await runner.runner(ctx)
    assert ctx.outcomes == {'page-1': 'SUCCEEDED'}
    assert ctx.results['page-1'] == []
    assert ctx.reasons['page-1'] == '[1/1] page 1: orientation unchanged'


async def test_finer_angle_is_kept_on_top_of_the_quarter_turn():
    ctx = FakeContext([page(1)], parameters={'unwarping': False}, files=files(b'sideways', page_xml(1.5)))
    await runner.runner(ctx)
    assert orientation(ctx) == '-88.5'


async def test_unwarped_image_overwrites_the_original():
    ctx = FakeContext([page(1)], files=files(b'sideways'))
    await runner.runner(ctx)
    assert ctx.outcomes == {'page-1': 'SUCCEEDED'}
    assert orientation(ctx) == '-90'
    assert images(ctx) == [('original', 'page-1.png')]
    assert image_content(ctx) == [b'None|0|sideways']
    assert ctx.reasons['page-1'] == '[1/1] page 1: orientation set to -90°, unwarped'


async def test_unwarping_alone_uses_the_stored_orientation():
    ctx = FakeContext([page(1)], parameters={'orientation': False}, files=files(b'img', page_xml(-90)))
    await runner.runner(ctx)
    assert image_content(ctx) == [b'None|90|img']
    assert orientation(ctx) is None
    assert ctx.reasons['page-1'] == '[1/1] page 1: orientation unchanged, unwarped'


async def test_unwarping_resets_a_finer_angle():
    ctx = FakeContext([page(1)], files=files(b'upright', page_xml(1.5)))
    await runner.runner(ctx)
    assert orientation(ctx) == ''


async def test_unwarped_image_takes_the_new_extension():
    ctx = FakeContext([page(1, file_name='0001.tif', mime_type='image/tiff')], files=files(b'img'))
    await runner.runner(ctx)
    assert images(ctx) == [('original', '0001.png')]


def test_file_name_is_kept_when_the_format_is_kept():
    image = ActionFile(id='i', fileName='scan.JPEG', downloadUrl='https://larex.example.org/i')
    assert runner._image_file_name(image, '.jpg') == 'scan.JPEG'
    assert runner._image_file_name(image, '.png') == 'scan.png'


async def test_unwarping_rejects_annotated_pages():
    ctx = FakeContext([page(1)], files=files(b'img', page_xml(annotated=True)))
    await runner.runner(ctx)
    assert ctx.outcomes == {'page-1': 'FAILED'}
    assert 'annotations' in ctx.reasons['page-1']
    assert ctx.results['page-1'] == []


async def test_unwarping_rejects_derived_variants():
    ctx = FakeContext([page(1, variant='bin.png')], files=files(b'img'))
    await runner.runner(ctx)
    assert ctx.outcomes == {'page-1': 'FAILED'}
    assert 'select original' in ctx.reasons['page-1']


async def test_device_is_passed_from_the_environment(monkeypatch):
    monkeypatch.setattr(runner.env, 'PADDLEOCR_DEVICE', 'gpu:0')
    ctx = FakeContext([page(1)], files=files(b'img'))
    await runner.runner(ctx)
    assert image_content(ctx) == [b'gpu:0|0|img']


async def test_worker_error_fails_only_that_page():
    ctx = FakeContext(
        [page(1), page(2)],
        files={'image-1': b'broken', 'xml-1': page_xml(), 'image-2': b'sideways', 'xml-2': page_xml()},
    )
    await runner.runner(ctx)
    assert ctx.outcomes == {'page-1': 'FAILED', 'page-2': 'SUCCEEDED'}
    assert ctx.results['page-1'] == []
    assert 'could not be decoded' in ctx.reasons['page-1']
    assert ctx.completed == 'Successfully processed 1/2 element(s)'


@pytest.mark.parametrize(('kwargs', 'message'), [({'image': False}, 'no image'), ({'xml': False}, 'no PAGE XML')])
async def test_page_without_inputs_fails(kwargs, message):
    ctx = FakeContext([page(1, **kwargs)], files=files(b'img'))
    await runner.runner(ctx)
    assert ctx.outcomes == {'page-1': 'FAILED'}
    assert message in ctx.reasons['page-1']


@pytest.mark.parametrize(
    ('parameters', 'message'),
    [
        ({'orientation': False, 'unwarping': False}, 'Enable orientation or unwarping'),
        ({'orientation': 'yes'}, 'orientation must be true or false'),
        ({'unwarping': 1}, 'unwarping must be true or false'),
    ],
)
async def test_invalid_parameters_fail_the_run(parameters, message):
    ctx = FakeContext([page(1)], parameters=parameters, files=files(b'img'))
    await runner.runner(ctx)
    assert message in ctx.failed
    assert ctx.outcomes == {}
