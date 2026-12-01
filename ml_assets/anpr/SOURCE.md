# Number-plate reading models — provenance

The three files next to this one are stock, unmodified release assets of two
MIT-licensed projects by the same author (ankandrew). They are committed so
the app never downloads anything at runtime, and each is pinned by sha256 in
`mlcore/config.py` (`PLATE_ASSET_SHA256`); `mlcore.plates.runtime` refuses a
file whose digest differs. `.gitattributes` marks this directory `-text` so
git never rewrites a byte on checkout.

| File (as committed) | Upstream release asset | Size (bytes) | sha256 |
|---|---|---|---|
| `yolo-v9-t-512-license-plate-end2end.onnx` | <https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-t-512-license-plates-end2end.onnx> | 7,799,480 | `746fdd358ec110418775d7c9d8d07910d48b1a21471f92bf4421f6510d6daade` |
| `cct_s_v2_global.onnx` | <https://github.com/ankandrew/fast-plate-ocr/releases/download/arg-plates/cct_s_v2_global.onnx> | 5,262,230 | `384bbbd2cea3ef54761d3df70822ef3a349ee1a112aeafddbe0e3ba06bc6e47b` |
| `cct_s_v2_global_plate_config.yaml` | <https://github.com/ankandrew/fast-plate-ocr/releases/download/arg-plates/cct_s_v2_global_plate_config.yaml> | 1,725 | `0335c74a305173bb6f393efed0fde03cadeaa0b649ed8e19f431016d8232d0a6` |

- **Detector** — open-image-models, GitHub release tag `assets` ("Models").
  The library (v0.6.0) registers it as model `yolo-v9-t-512-license-plate-end2end`
  (class `License Plate`, 512×512 input, NMS inside the graph) and downloads
  it from the URL above; the committed file keeps the model name. GitHub
  publishes no digest for this 2024 upload; the sha256 above was computed on
  the downloaded file.
- **OCR** — fast-plate-ocr, GitHub release tag `arg-plates`. fast-plate-ocr
  v1.1.0 calls this pair `cct-s-v2-global-model` (a Compact Convolutional
  Transformer for "global" plates; its config lists 65 countries/regions,
  Pakistan not among them). GitHub's published asset
  digests match the sha256 values above. The plate config is the model's own
  inference contract: 10 character slots, alphabet `0-9A-Z` plus `_` as the pad,
  64×128 RGB input, no aspect-ratio padding; the model's second (region) head
  is not used.
- Downloaded 2026-12-01 with `curl -L`.
- **Not trained on Pakistani plates.** Expect character errors on local
  layouts until a fine-tuned OCR replaces `cct_s_v2_global.*` (same file
  roles; add the new files' sha256 to `PLATE_ASSET_SHA256`).

The wrappers in `mlcore/plates/` (`detector.py`, `ocr.py`) re-implement the
two libraries' pre- and post-processing on onnxruntime directly; neither
library is a runtime dependency. `tests/test_plate_runtime.py` checks the
wrappers against outputs recorded with fast-plate-ocr 1.1.0 and
open-image-models 0.6.0 on synthetic fixtures
(`tests/fixtures/plates/make_fixtures.py`, `golden.json`).

## Licence

Both projects are MIT-licensed with identical licence text
(`LICENSE` in each repository and in each package's `dist-info`):

```
MIT License

Copyright (c) 2024 ankandrew

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

- open-image-models: <https://github.com/ankandrew/open-image-models>
- fast-plate-ocr: <https://github.com/ankandrew/fast-plate-ocr>
