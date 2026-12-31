# Models from the Ultralytics library

The files in this folder import and extend [Ultralytics](https://github.com/ultralytics/ultralytics), which is under the GNU Affero
General Public License 3.0 (AGPL-3.0). The whole repository is under the same license, see [LICENSE](../../LICENSE). LiteCariesNet,
SSDLite, the scoring and the phone test program do not import these files, so they also run without Ultralytics.

- `detectors.py`: YOLO11n, YOLOv8n, YOLO26n, YOLO12n, YOLOv8s and RT-DETR-L with one class.
- `for_phone.py`: the YOLO models as a TensorFlow Lite file.
- `yolo_with_reference.py`: YOLO11n with a comparison with the same person's teeth (one row of S5 Table).
