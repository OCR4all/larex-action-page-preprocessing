# SPDX-License-Identifier: MIT
import importlib
from pathlib import Path
from types import SimpleNamespace

import yaml

runner = importlib.import_module('larex_action.runner')

ACTION = yaml.safe_load((Path(__file__).parents[1] / 'action.yml').read_text())
PARAMETERS = ACTION['parameters']


def action_input(**parameters):
    return SimpleNamespace(parameters=parameters)


def test_defaults_match_the_runner():
    options = runner._options(action_input())
    assert options.orientation is PARAMETERS['orientation']['default']
    assert options.unwarping is PARAMETERS['unwarping']['default']


def test_parameters_are_booleans():
    assert {parameter['type'] for parameter in PARAMETERS.values()} == {'boolean'}
    assert set(PARAMETERS) == {'orientation', 'unwarping'}


def test_outputs_page_xml_and_the_original_image():
    outputs = ACTION['outputs']
    assert outputs['images'] == {'enabled': True, 'variants': [runner.VARIANT]}
    assert runner.VARIANT == 'original'
    assert outputs['xml'] == {'enabled': True, 'overwrites': {'PAGE': []}}
    assert outputs['files'] == {'enabled': False}


def test_runs_on_whole_pages_with_image_and_xml():
    assert ACTION['targets'] == ['PAGE']
    assert ACTION['inputs']['images']['level'] == 'required'
    assert ACTION['inputs']['images'].get('multiple', False) is False
    assert ACTION['inputs']['xml']['level'] == 'required'
