"""The saved output of the Infinix Note 30 Pro, scored again, must give the mAP50 of the article (0.876)."""

import json
import os

import numpy as np
import pytest
from conftest import ROOT
from detections import map50


def test_accuracy_on_the_phone():
    path = os.path.join(ROOT, "results", "phones", "detections_LiteCariesNet_Infinix-Note-30-Pro.json")
    with open(path, encoding="utf-8") as handle:
        photographs = json.load(handle)
    assert len(photographs) == 1012
    found = {name: (np.array(p["scores"], "float32"), np.array(p["boxes"]).reshape(-1, 4)) for name, p in photographs.items()}
    assert map50(found, {name: p["dentists"] for name, p in photographs.items()}) == pytest.approx(0.8763, abs=1e-4)
