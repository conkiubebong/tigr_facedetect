# tigr_facedetect

Face detection (RetinaFace, ResNet50) and 98 point landmarks (FAN, WFLW layout) on ONNX Runtime, CPU,
Windows x64. Anchor decoding, non-maximum suppression, heatmap peaks and the 98 to 68 point conversion
are written in Tigr and follow facexlib 0.3.0.

```sh
daomai install tigr_facedetect
```

Depends on `tigr_pixels` v0.3.0 and `tigr_onnxruntime` v0.1.0. `tigr_pixels` is a private repository:
without access to it the install fails. The repository holds no model and no DLL.

```python
from facedetect import FaceDetector, Landmarker, LandmarkedFace, largest_face

detector: FaceDetector = FaceDetector("C:/ort/onnxruntime.dll", "C:/models/retinaface_r50.onnx")
landmarker: Landmarker = Landmarker("C:/ort/onnxruntime.dll", "C:/models/fan_wflw98.onnx")
found: LandmarkedFace | None = largest_face(detector, landmarker, bgr, width, height)
if found is not None:
    print(found.face.score, found.box.x1, found.box.y1, found.points98[0])
detector.close()
landmarker.close()
```

`bgr` is a `bytearray` of width * height * 3 bytes. Models, functions and measured times:
[facedetect/docs/README.md](facedetect/docs/README.md).

## Licence

[MIT](facedetect/LICENSE-MIT) or [Apache-2.0](facedetect/LICENSE-APACHE), at your option. Upstream notices:
[facedetect/LICENSE-UPSTREAM](facedetect/LICENSE-UPSTREAM).

The licence covers this code only. **Model weights (RetinaFace, FAN) and their training data have their
own terms**; check them before use, in particular for commercial use.
