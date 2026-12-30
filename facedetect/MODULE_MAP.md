# facedetect module map

| Path | Responsibility |
| --- | --- |
| `facedetect/__init__.tg` | Public import |
| `facedetect/_decode.tg` | Faces, anchors, box and five-point decoding, suppression |
| `facedetect/_landmarks.tg` | Heatmap peaks, 98 to 68 points |
| `facedetect/_models.tg` | The two ONNX sessions |
| `tests/test_decode.tg` | Arithmetic and memory, no model needed |
| `tests/bench_models.tg` | Times and memory with the models |

Direct dependencies: `tigr_onnxruntime` (`_models.tg`), `tigr_pixels` (`_models.tg`: resize, crop).
