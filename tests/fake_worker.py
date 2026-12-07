# SPDX-License-Identifier: MIT
from larex_action.worker import WorkerResponse, WorkerStatus

ANGLES = {b'sideways': 90, b'upside-down': 180, b'upright': 0}


def worker(connection, options):
    with connection:
        connection.send(WorkerStatus('loaded'))
        while (request := connection.recv()) is not None:
            if request.image == b'broken':
                connection.send(WorkerStatus('error', 'ValueError The image could not be decoded'))
                continue
            angle = ANGLES.get(request.image, 0) if options.orientation else None
            if not options.unwarping:
                connection.send(WorkerResponse(angle, None, '', ''))
                continue
            content = f'{options.device}|{request.current_angle}|'.encode() + request.image
            connection.send(WorkerResponse(angle, content, '.png', 'image/png'))
