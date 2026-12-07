# SPDX-License-Identifier: MIT
import pytest
from conftest import page_xml
from lxml import etree

from larex_action.page_xml import orientation_for, quarter_turn, read_page, set_orientation, target_orientation


@pytest.mark.parametrize(('angle', 'orientation'), [(0, 0), (90, -90), (180, 180), (270, 90)])
def test_correction_follows_the_page_convention(angle, orientation):
    assert orientation_for(angle) == orientation
    assert quarter_turn(orientation) == angle


def test_quarter_turn_rounds_finer_angles():
    assert quarter_turn(-88.5) == 90
    assert quarter_turn(2) == 0
    assert quarter_turn(-179) == 180


def test_read_page():
    assert read_page(page_xml()).orientation == 0
    assert not read_page(page_xml()).annotated
    assert read_page(page_xml(270)).orientation == -90
    assert read_page(page_xml(annotated=True)).annotated


def test_read_page_requires_a_page_element():
    with pytest.raises(ValueError, match='Page element'):
        read_page(b'<PcGts/>')


@pytest.mark.parametrize(
    ('current', 'angle', 'unwarped', 'expected'),
    [
        (0, 90, False, -90),
        (1.5, 90, False, -88.5),
        (1.5, 90, True, -90),
        (-90, None, True, -90),
        (-88.5, None, True, -90),
        (179, 0, False, -1),
    ],
)
def test_target_orientation(current, angle, unwarped, expected):
    assert target_orientation(current, angle, unwarped) == pytest.approx(expected)


def test_set_orientation_keeps_the_document():
    data = set_orientation(page_xml(annotated=True), -88.5)
    root = etree.fromstring(data)
    page = next(root.iter('{*}Page'))
    assert page.get('orientation') == '-88.5'
    assert root.nsmap[None].endswith('2019-07-15')
    assert next(page.iter('{*}Coords')).get('points') == '1,1 9,1 9,9 1,9'


def test_upright_orientation_removes_the_attribute():
    page = next(etree.fromstring(set_orientation(page_xml(-90), 0)).iter('{*}Page'))
    assert 'orientation' not in page.attrib
