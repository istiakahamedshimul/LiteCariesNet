"""All models by name. LiteCariesNet needs none of the libraries of the compared models."""

from .model import LiteCariesNet

PROPOSED = "litecariesnet"
YOLO = ("yolo11n", "yolov8n", "yolo26n", "yolo12n", "yolov8s")
COMPARED = ("yolo11n", "yolov8n", "yolo26n", "yolo12n", "ssdlite", "yolov8s", "rtdetr-l")
MAIN_MODELS = (PROPOSED, *COMPARED)
LABELS = {"litecariesnet": "LiteCariesNet (proposed)", "yolo11n": "YOLO11n", "yolov8n": "YOLOv8n",
          "yolo26n": "YOLO26n", "yolo12n": "YOLO12n", "ssdlite": "SSDLite-MobileNetV3", "yolov8s": "YOLOv8s",
          "rtdetr-l": "RT-DETR-L"}


def make_model(name, download_folder="work/downloads", pretrained=True):
    """The untrained model, with published starting weights. Design variants are explained in design_variants/."""
    base = name.split("+")[0]           # "+distill", "+lookalike" and "+balance" change the training, not the model
    if base == PROPOSED:
        return LiteCariesNet(pretrained)
    if base == "ssdlite":
        from compared_models.ssdlite import SSDLite
        return SSDLite(download_folder, pretrained)
    if base in COMPARED:
        from compared_models.ultralytics_agpl.detectors import UltralyticsDetector
        return UltralyticsDetector(base, download_folder, pretrained)
    if base.startswith("yolo11n-"):
        from compared_models.ultralytics_agpl.yolo_with_reference import YoloWithReference
        return YoloWithReference(own_reference=base == "yolo11n-own", download_folder=download_folder,
                                 pretrained=pretrained)
    from design_variants.networks import make_variant
    return make_variant(base, pretrained)
