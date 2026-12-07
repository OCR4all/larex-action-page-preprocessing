# SPDX-License-Identifier: MIT
from .engine import ORIENTATION_MODEL, UNWARPING_MODEL
from .worker import PreprocessingOptions, load_models


def main() -> None:
    load_models(PreprocessingOptions(orientation=True, unwarping=True, device='cpu'))
    print(f'{ORIENTATION_MODEL} and {UNWARPING_MODEL} are ready.')


if __name__ == '__main__':
    main()
