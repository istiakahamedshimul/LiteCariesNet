"""A few training steps on made-up pictures, only to see that everything runs."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from litecariesnet.settings import TrainingSettings, random_start
from litecariesnet.training import predict, train


def made_up_data(people=12):
    generator, rows = np.random.default_rng(0), []
    for k in range(people):
        for view in ("Mandibular", "Maxillary_Occlusal"):
            rows.append(dict(person=f"m{k}", part=k % 2, view=view, group="no_retractors", boxes=int(k % 3 > 0)))
    photos = pd.DataFrame(rows)
    boxes = [np.array([[200, 200, 280, 270]], "float32") if n else np.zeros((0, 4), "float32") for n in photos.boxes]
    pictures = generator.integers(60, 200, (len(photos), 480, 640, 3), dtype="uint8")
    return SimpleNamespace(photos=photos, pictures=pictures, tooth_maps=np.zeros((len(photos), 30, 40), "float32"), boxes=boxes,
                           person=photos.person.values, part=photos.part.values, view=photos["view"].values,
                           with_retractor=np.zeros(len(photos), bool), occlusal=np.ones(len(photos), bool),
                           box_count=photos.boxes.values, caries_by_person=photos.groupby("person").boxes.sum(),
                           __len__=lambda: len(photos))


def test_training_runs_and_is_repeatable():
    data = made_up_data()
    settings = TrainingSettings(steps=2, warmup_steps=1, people_per_step=2)
    results = []
    for _ in range(2):
        net, _ = train(data, "litecariesnet", 0, random_start(0), settings, "downloads")
        results.append(predict(net, data, np.where(data.part == 0)[0]))
    for i, (scores, boxes) in results[0].items():
        assert scores == pytest.approx(results[1][i][0]) and boxes.shape == (len(scores), 4)
