# facedetect

## API

```text
FaceDetector(dll_path, model_path, threads=8, max_side=0)      # raises OrtError
    threshold = 0.9, overlap = 0.4, max_side                   # fields, may be changed
    detect(bgr, width, height) -> list[Face]                   # best first
    close()
Landmarker(dll_path, model_path, threads=8)
    points(bgr, width, height, box: Box) -> list[float]        # 98 x, y pairs in picture pixels
    close()
largest_face(detector, landmarker, bgr, width, height) -> LandmarkedFace | None   # face, box, points98
Face: x1, y1, x2, y2, score, points5        Box: x1, y1, x2, y2 (whole pixels)
pixel_box(face, width, height)   overlap(a, b)   nms(faces, limit)   largest(faces)
decode_faces(loc, conf, landms, width, height, threshold, limit)     # your own inference
heatmap_points(maps, count, side)   points_98_to_68(points)   anchor_count(width, height)
detector_input(bgr, width, height) -> list[float]
```

## Models

Export once from facexlib's `detection_Resnet50_Final.pth` and `alignment_WFLW_4HG.pth` with
`torch.onnx.export`:

| File | Input `image` | Outputs, in this order |
|---|---|---|
| RetinaFace | 1x3xHxW float, BGR minus (104, 117, 123), dynamic H and W | loc 1xNx4, conf 1xNx2 (softmax), landms 1xNx10 |
| FAN | 1x3x256x256 float, RGB / 255 | 1x98x64x64: the last stack without the boundary map |

## Against facexlib

Five pictures (256x256 to 1024x1536): detector boxes within 0.0002 px, the 98 landmarks within
0.00005 px.

## Times

Release build, 2x Xeon E5-2686 v4, ONNX Runtime 1.x on the CPU, 576x768 picture:

| threads | detect | landmarks |
|---|---|---|
| 0 (ONNX Runtime's choice) | 512 ms | 487 ms |
| 8 | 290 ms | 284 ms |
| 16 | 275 ms | 225 ms |
| 36 | 868 ms | 478 ms |
| 16, max_side 384 | 71 ms | 240 ms |

About 640 MiB private memory with both models loaded; it does not grow with repeated calls.
`max_side` trades accuracy and small faces for speed; how far the boxes move has not been measured.
