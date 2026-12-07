# SPDX-License-Identifier: MIT
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

ORIENTATION_MODEL = 'PP-LCNet_x1_0_doc_ori'
UNWARPING_MODEL = 'UVDoc'
ANGLES = (0, 90, 180, 270)
JPEG_QUALITY = 95


@dataclass
class Models:
    orientation: Any | None
    unwarping: Any | None


@dataclass
class Correction:
    angle: int | None
    image: bytes | None = None
    extension: str = ''
    mime_type: str = ''


def decode_image(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError('The image could not be decoded')
    if image.dtype != np.uint8:
        image = cv2.convertScaleAbs(image, alpha=255 / np.iinfo(image.dtype).max)
    if image.ndim == 3 and image.shape[2] == 1:
        image = image[:, :, 0]
    elif image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def image_format(data: bytes) -> tuple[str, str]:
    if data[:3] == b'\xff\xd8\xff':
        return '.jpg', 'image/jpeg'
    if data[:4] in (b'II*\x00', b'MM\x00*'):
        return '.tif', 'image/tiff'
    return '.png', 'image/png'


def is_binary(image: np.ndarray) -> bool:
    return image.ndim == 2 and not np.any((image != 0) & (image != 255))


def as_color(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image


def classify_orientation(model, image: np.ndarray) -> int:
    label = model.predict(as_color(image))[0]['label_names'][0]
    angle = int(label)
    if angle not in ANGLES:
        raise ValueError(f'Unexpected orientation {label!r}')
    return angle


def rotate(image: np.ndarray, angle: int) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(image, angle // 90))


def unwarp(model, image: np.ndarray) -> np.ndarray:
    unwarped = model.predict(as_color(image))[0]['doctr_img']
    unwarped = np.ascontiguousarray(unwarped[:, :, ::-1])
    if image.ndim == 2:
        unwarped = cv2.cvtColor(unwarped, cv2.COLOR_BGR2GRAY)
        if is_binary(image):
            unwarped = np.where(unwarped > 127, 255, 0).astype(np.uint8)
    return unwarped


def encode_image(image: np.ndarray, extension: str) -> bytes:
    parameters = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY] if extension == '.jpg' else []
    ok, encoded = cv2.imencode(extension, image, parameters)
    if not ok:
        raise ValueError('The corrected image could not be encoded')
    return encoded.tobytes()


def correct(models: Models, data: bytes, current_angle: int) -> Correction:
    image = decode_image(data)
    angle = classify_orientation(models.orientation, image) if models.orientation is not None else None
    if models.unwarping is None:
        return Correction(angle)
    upright = current_angle if angle is None else angle
    image = rotate(unwarp(models.unwarping, rotate(image, upright)), (360 - upright) % 360)
    extension, mime_type = image_format(data)
    return Correction(angle, encode_image(image, extension), extension, mime_type)
