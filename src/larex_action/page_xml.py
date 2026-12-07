# SPDX-License-Identifier: MIT
import math
from dataclasses import dataclass

from lxml import etree


@dataclass
class PageInfo:
    orientation: float
    annotated: bool


def _page(root) -> etree._Element:
    page = next(root.iter('{*}Page'), None)
    if page is None:
        raise ValueError('The PAGE XML has no Page element')
    return page


def _parse(data: bytes):
    return etree.fromstring(data, etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=True))


def read_page(data: bytes) -> PageInfo:
    page = _page(_parse(data))
    value = page.get('orientation')
    orientation = float(value) if value else 0.0
    if not math.isfinite(orientation):
        raise ValueError(f'Invalid page orientation {value!r}')
    return PageInfo(orientation=normalize(orientation), annotated=next(page.iter('{*}Coords'), None) is not None)


def normalize(orientation: float) -> float:
    value = math.fmod(orientation, 360)
    if value > 180:
        value -= 360
    elif value <= -180:
        value += 360
    return value + 0.0


def orientation_for(angle: int) -> float:
    return normalize(-angle)


def quarter_turn(orientation: float) -> int:
    return int(-round(orientation / 90) * 90) % 360


def target_orientation(current: float, angle: int | None, unwarped: bool) -> float:
    turn = quarter_turn(current) if angle is None else angle
    residual = 0.0 if unwarped else current - orientation_for(quarter_turn(current))
    return normalize(orientation_for(turn) + residual)


def same_orientation(a: float, b: float) -> bool:
    return math.isclose(a, b, abs_tol=1e-6)


def set_orientation(data: bytes, orientation: float) -> bytes:
    root = _parse(data)
    page = _page(root)
    if same_orientation(orientation, 0):
        page.attrib.pop('orientation', None)
    else:
        page.set('orientation', f'{orientation:.6f}'.rstrip('0').rstrip('.'))
    return etree.tostring(root.getroottree(), encoding='UTF-8', xml_declaration=True)
