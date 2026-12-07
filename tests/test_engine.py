# SPDX-License-Identifier: MIT
import cv2
import numpy as np
import pytest

from larex_action.engine import Models, correct, decode_image, is_binary, rotate


class FakeClassifier:
    def __init__(self, label):
        self.label = label
        self.inputs = []

    def predict(self, image):
        self.inputs.append(image)
        return [{'label_names': [self.label], 'scores': [0.9]}]


class FakeUnwarper:
    def __init__(self, blur=False):
        self.blur = blur
        self.inputs = []

    def predict(self, image):
        self.inputs.append(image)
        output = cv2.GaussianBlur(image, (5, 5), 0) if self.blur else image
        return [{'doctr_img': np.ascontiguousarray(output[:, :, ::-1])}]


def page_image(height=60, width=40):
    image = np.full((height, width, 3), 230, np.uint8)
    image[:10, :10] = (255, 0, 0)
    image[-5:, -20:] = (0, 0, 255)
    return image


def png(image):
    return cv2.imencode('.png', image)[1].tobytes()


def decoded(correction):
    return cv2.imdecode(np.frombuffer(correction.image, np.uint8), cv2.IMREAD_UNCHANGED)


def test_decode_keeps_grayscale():
    assert decode_image(png(np.zeros((20, 30), np.uint8))).shape == (20, 30)


def test_decode_drops_alpha():
    assert decode_image(png(np.zeros((20, 30, 4), np.uint8))).shape == (20, 30, 3)


def test_decode_scales_sixteen_bit_images():
    image = decode_image(png(np.full((20, 30), 65535, np.uint16)))
    assert image.dtype == np.uint8
    assert image.max() == 255


def test_decode_rejects_garbage():
    with pytest.raises(ValueError, match='decoded'):
        decode_image(b'not an image')


def test_rotation_turns_counterclockwise_without_resampling():
    image = page_image()
    turned_clockwise = np.rot90(image, -1)
    assert np.array_equal(rotate(turned_clockwise, 90), image)
    assert np.array_equal(rotate(np.rot90(image, 2), 180), image)
    assert np.array_equal(rotate(np.rot90(image, 1), 270), image)
    assert np.array_equal(rotate(image, 0), image)


def test_orientation_alone_returns_only_the_angle():
    correction = correct(Models(FakeClassifier('90'), None), png(page_image()), 0)
    assert correction.angle == 90
    assert correction.image is None


def test_unwarping_runs_upright_and_keeps_the_stored_geometry():
    image = page_image()
    sideways = np.rot90(image, -1)
    unwarper = FakeUnwarper()
    correction = correct(Models(FakeClassifier('90'), unwarper), png(sideways), 0)
    assert np.array_equal(unwarper.inputs[0], image)
    assert (correction.extension, correction.mime_type) == ('.png', 'image/png')
    assert np.array_equal(decoded(correction), sideways)


def test_unwarping_alone_uses_the_current_angle():
    image = page_image()
    unwarper = FakeUnwarper()
    correction = correct(Models(None, unwarper), png(np.rot90(image, 2)), 180)
    assert correction.angle is None
    assert np.array_equal(unwarper.inputs[0], image)
    assert np.array_equal(decoded(correction), np.rot90(image, 2))


def test_grayscale_page_stays_grayscale():
    gray = cv2.cvtColor(page_image(), cv2.COLOR_BGR2GRAY)
    classifier, unwarper = FakeClassifier('0'), FakeUnwarper(blur=True)
    correction = correct(Models(classifier, unwarper), png(gray), 0)
    assert classifier.inputs[0].shape == (*gray.shape, 3)
    assert unwarper.inputs[0].shape == (*gray.shape, 3)
    assert decoded(correction).shape == gray.shape
    assert not is_binary(decoded(correction))


def test_binary_page_stays_binary():
    binary = np.full((60, 40), 255, np.uint8)
    binary[20:30, 5:35] = 0
    correction = correct(Models(None, FakeUnwarper(blur=True)), png(binary), 0)
    assert is_binary(decoded(correction))


def test_jpeg_input_returns_jpeg():
    data = cv2.imencode('.jpg', page_image())[1].tobytes()
    correction = correct(Models(None, FakeUnwarper()), data, 0)
    assert (correction.extension, correction.mime_type) == ('.jpg', 'image/jpeg')
    assert correction.image[:3] == b'\xff\xd8\xff'


def test_tiff_input_returns_tiff():
    data = cv2.imencode('.tif', page_image())[1].tobytes()
    correction = correct(Models(None, FakeUnwarper()), data, 0)
    assert (correction.extension, correction.mime_type) == ('.tif', 'image/tiff')
    assert np.array_equal(decoded(correction), page_image())


def test_unknown_orientation_label_fails():
    with pytest.raises(ValueError, match='orientation'):
        correct(Models(FakeClassifier('45'), None), png(page_image()), 0)
