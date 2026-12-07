# LAREX Action: Page Preprocessing

Detects pages that are upside down or on their side and flattens curved pages for [LAREX](https://github.com/OCR4all/LAREX), with the orientation and unwarping models of [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) 3.8.0. Built from the [LAREX Action starter template](https://github.com/OCR4all/larex-action-starter).

## What it does

For each selected page, the Action runs up to two steps:

| Step | Parameter | Model | Result |
| --- | --- | --- | --- |
| Orientation | `orientation` | `PP-LCNet_x1_0_doc_ori` | Detects whether the page is turned by 0°, 90°, 180° or 270° and writes the correction to `Page/@orientation` in the PAGE XML. |
| Unwarping | `unwarping` | `UVDoc` | Flattens curved, bent or skewed pages and overwrites the `original` image. |

Both steps are on by default. A run with both switched off fails.

### Orientation

The image is not rotated. The Action returns the page's PAGE XML with `orientation` set, as PAGE defines it: the angle in degrees by which the page has to be turned clockwise to be upright. A page turned a quarter clockwise gets `-90`, one turned a quarter counterclockwise gets `90`, and one upside down gets `180`. An upright page has no `orientation` attribute.

- Existing annotations stay valid, since their coordinates refer to the unchanged image. LAREX takes a version snapshot before it imports the XML.
- The LAREX editor shows the page turned by this angle, so it appears upright.
- A finer angle already in the XML, for example from a manual deskew, is kept on top of the detected quarter turns. If the quarter turn is unchanged, no XML is returned.
- Layout and OCR Actions receive the image as it is stored. None of them read `orientation` yet, so they see the page on its side.

### Unwarping

UVDoc runs on the upright page, using the detected or stored orientation. The flattened image is then turned back, so it keeps the geometry of the stored image and the PAGE XML stays consistent with it.

- The result overwrites the image variant `original`. LAREX keeps no copy of the previous image, and the overwrite cannot be undone.
- The image keeps its resolution and file name. JPEG stays JPEG at quality 95, TIFF stays TIFF, everything else becomes PNG.
- Grayscale images stay grayscale. Binary images stay binary: they are thresholded back to black and white.
- Unwarping also straightens skew, so a finer angle in `orientation` is reset to the nearest quarter turn.

Pages fail when:

- unwarping is on and the selected image is not the `original` variant, so that a binarized or other derived image never replaces the original.
- unwarping is on and the PAGE XML already has regions, lines or other elements with coordinates. Those would no longer line up with the flattened image.
- the page has no image or no PAGE XML.

Other image variants of the page, such as an earlier binarization, are not touched and keep the old geometry. Run the Action first, before any other Action that creates images or annotations.

The run report gives the result for each page, e.g. `orientation set to -90°, unwarped`.

## Setup

1. Copy `template.env` to `.env`, then set the dispatch secret and the origin of the LAREX server.

   ```bash
   cp template.env .env
   ```

2. Download both models into `MODEL_DIR`. PaddleOCR fetches them from Hugging Face.

   ```bash
   mkdir -p models
   MODEL_UID=$(id -u) MODEL_GID=$(id -g) docker compose --profile setup run --rm --build models
   ```

   Without this step the first run downloads them.

3. Start the processor.

   ```bash
   docker compose up -d --build
   ```

   For NVIDIA GPUs, add the overlay. It needs an x86_64 host with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) and its CDI configuration, and installs `paddlepaddle-gpu` built for CUDA 12.6.

   ```bash
   docker compose -f compose.yml -f compose.gpu.yml up -d --build
   ```

4. Adjust the URLs and `secretRef` in `action.yml` and add the definition in LAREX. The endpoint path has to start with one of `LAREX_ROUTE_PREFIXES`.

## Configuration

The variables of the starter template are described in its [README](https://github.com/OCR4all/larex-action-starter#environment). This Action adds:

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL_DIR` | required | Host directory mounted at `/models`, where PaddleOCR keeps its models. |
| `PADDLEOCR_DEVICE` | empty | Paddle device such as `cpu` or `gpu:0`. Empty uses the GPU when one is available. |

`ACTION_LOADING_TIMEOUT` defaults to 180 seconds here, enough for Paddle to start on a GPU and for a first run to download the models.

The models load in a worker process at the start of every run and free their memory when the run ends. Nothing stays loaded between runs. The orientation model is small. UVDoc runs on the full-resolution page, so a large spread holds a few hundred MB of GPU memory while it is processed. If GPU memory is short, set `PADDLEOCR_DEVICE=cpu`.

## Parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `orientation` | `true` | Detect page orientation and write it to the PAGE XML in 90° steps. |
| `unwarping` | `true` | Flatten curved or warped pages with UVDoc and overwrite the `original` image. |

Turn `unwarping` off for flat scans, since it resamples the whole image, and for pages that already have annotations. UVDoc was trained on single pages; check a few results before running it on a whole book of two-page spreads.

## Pinned versions

`paddleocr` 3.8.0 and `paddlepaddle` 3.3.1, as in the [PaddleOCR-VL Action](https://github.com/OCR4all/larex-action-paddleocr-vl). The GPU image installs `paddlepaddle-gpu` built for CUDA 12.6 from Paddle's package index, and Linux arm64 gets the CPU build from there too, since PyPI has no wheel for it.

## Licences

The Action is MIT licensed. PaddleOCR and the `PP-LCNet_x1_0_doc_ori` and `UVDoc` models it downloads are published under Apache 2.0.

## Development

```bash
uv sync --extra cpu --extra test
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

The tests use fake models and do not load PaddleOCR.
