"""Training and prediction, the same for every model."""

import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision

from .augment import augment
from .boxes import pad_boxes
from .models import make_model
from .settings import DUPLICATE_OVERLAP, MAX_DETECTIONS, MIN_SCORE


def device_in_use():
    return "cuda" if torch.cuda.is_available() else "cpu"


def split_training_people(data, part, share=0.12):
    """People of the other parts: those used for training, and about 12% who are kept aside.

    The people kept aside were not used to change the weights, to stop early, or to choose a model.
    """
    boxes = data.photos[data.part != part].groupby("person").boxes.sum()
    generator = np.random.default_rng(1000 + part)
    kept_aside = set()
    for group, least in ((boxes[boxes > 0].index, 1), (boxes[boxes == 0].index, 0)):
        count = max(least, int(share * len(group)))
        kept_aside.update(generator.permutation(group.to_numpy(object))[:count])
    return [person for person in boxes.index if person not in kept_aside], kept_aside


class PeopleSampler:
    """Every step: six people, up to four photographs each, at least two of them occlusal where available."""

    def __init__(self, data, people, settings, chance, lookalikes=None):
        rows = data.photos[data.photos.person.isin(people)].groupby("person").groups
        self.rows = {person: list(index) for person, index in rows.items()}
        self.people, self.settings, self.chance = people, settings, chance
        self.occlusal, self.lookalikes, self.waiting = data.occlusal, lookalikes, []

    def _photos_of(self, person):
        rows = self.rows[person][:]
        self.chance.shuffle(rows)
        if self.lookalikes is not None:
            rows = self.lookalikes.prefer(rows, self.chance)
        chosen = [i for i in rows if self.occlusal[i]][:2]
        return chosen + [i for i in rows if i not in chosen][: self.settings.photos_per_person - len(chosen)]

    def next_batch(self):
        """Row numbers of the photographs, and for each the number (0 to 5) of its person."""
        rows, group = [], []
        for number in range(self.settings.people_per_step):
            if not self.waiting:
                self.waiting = self.people[:]
                self.chance.shuffle(self.waiting)
            photos = self._photos_of(self.waiting.pop())
            rows += photos
            group += [number] * len(photos)
        return rows, group


class WeightAverage:
    """Exponential moving average of all weights; it follows quickly during the first steps."""

    def __init__(self, net, decay):
        self.live, self.decay = net.state_dict(), decay
        self.average = {name: value.detach().clone() for name, value in self.live.items()}
        self.smooth = [name for name, value in self.live.items() if value.dtype.is_floating_point]
        self.counters = [name for name in self.live if name not in set(self.smooth)]

    @torch.no_grad()
    def update(self, step):
        decay = min(self.decay, (1 + step) / (10 + step))
        average = [self.average[name] for name in self.smooth]
        torch._foreach_mul_(average, decay)
        torch._foreach_add_(average, [self.live[name] for name in self.smooth], alpha=1 - decay)
        for name in self.counters:
            self.average[name].copy_(self.live[name])


def make_optimizer(net, settings):
    prefix = net.backbone_prefix
    backbone, rest = [], []
    for name, parameter in net.named_parameters():
        (backbone if prefix and name.startswith(prefix) else rest).append(parameter)
    groups = [dict(params=backbone, lr=settings.learning_rate * settings.backbone_factor),
              dict(params=rest, lr=settings.learning_rate * net.learning_rate_factor)]
    return torch.optim.AdamW([g for g in groups if g["params"]], weight_decay=settings.weight_decay)


def learning_rate_share(step, settings):
    """Warm-up, then cosine decay to 1% of the starting value."""
    warmup = min(1, (step + 1) / settings.warmup_steps)
    cosine = 0.5 + 0.5 * math.cos(math.pi * step / settings.steps)
    return max(warmup * cosine, settings.last_learning_rate_share)


def load_batch(data, rows, device, chance, lookalikes=None):
    """Changed photographs, padded boxes with their mask, tooth maps, and the look-alike marks if there are any."""
    photos = torch.from_numpy(data.pictures[rows]).to(device, non_blocking=True).permute(0, 3, 1, 2).float()
    boxes = [data.boxes[i] for i in rows]
    if lookalikes is not None:
        boxes = [lookalikes.with_marks(i, box) for i, box in zip(rows, boxes)]
    boxes = [torch.from_numpy(np.asarray(box, "float32")) for box in boxes]
    tooth_maps = torch.from_numpy(data.tooth_maps[rows]).to(device)
    photos, boxes, tooth_maps = augment(photos, boxes, tooth_maps, chance)
    marks = None
    if lookalikes is not None:
        boxes, marks = lookalikes.separate(boxes, device)
    boxes, real = pad_boxes(boxes, device)
    return photos, boxes, real, tooth_maps, marks


def train(data, name, part, seed, settings, download_folder, people=None, lookalikes=None, teacher=None,
          extra_people=None, report=print):
    """Train one model on all people outside `part`. Returns the averaged model and the people kept aside.

    part = -1 trains on all development people. The arguments after `download_folder` are used only by the
    design variants (design_variants/).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    chance = random.Random(seed)
    device = device_in_use()
    training_people, kept_aside = split_training_people(data, part, settings.kept_aside_share)
    if people is not None:
        training_people = list(people)
    if set(training_people) & set(data.person[data.part == part]):
        raise ValueError("a person of the test part is among the training people")
    net = make_model(name, download_folder).to(device)
    average = None
    optimizer = make_optimizer(net, settings)
    base_rates = [group["lr"] for group in optimizer.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    sampler = PeopleSampler(data, training_people + list(extra_people(training_people) if extra_people else []),
                            settings, chance, lookalikes)
    started = time.time()

    for step in range(settings.steps):
        share = learning_rate_share(step, settings)
        for group, rate in zip(optimizer.param_groups, base_rates):
            group["lr"] = rate * share
        rows, person_number = sampler.next_batch()
        group = torch.tensor(person_number, device=device)
        photos, boxes, real, tooth_maps, marks = load_batch(data, rows, device, chance, lookalikes)

        optimizer.zero_grad()
        halves, total = net.micro_batches, 0.0
        for k in range(halves):
            with torch.autocast("cuda", enabled=device == "cuda"):
                outputs = net(photos[k::halves], group[k::halves])
            penalty = 0.0
            if marks is not None and marks.shape[2] == 5:
                outputs, penalty = lookalikes.apply(net, outputs, marks[k::halves])
            loss, parts = net.loss(outputs, boxes[k::halves], real[k::halves], tooth_maps[k::halves])
            if lookalikes is not None:
                loss = loss + lookalikes.weight * penalty / real[k::halves].sum().clamp(min=1)
            if teacher is not None:
                extra = teacher.loss(net, outputs, photos[k::halves])
                loss, parts["teacher"] = loss + extra, float(extra)
            scaler.scale(loss / halves).backward()
            total += float(loss.detach()) / halves
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(net.parameters(), settings.gradient_limit)
        scaler.step(optimizer)
        scaler.update()
        if average is None:                                           # starts from the weights after the first step
            average = WeightAverage(net, settings.average_decay)
        average.update(step)

        if step % max(1, settings.steps // 12) == 0 or step == settings.steps - 1:
            shown = {key: round(value, 3) for key, value in parts.items()}
            report(f"  {name} part {part} step {step} loss {total:.3f} {shown} {time.time() - started:.0f} s")
    net.load_state_dict(average.average)
    return net.eval(), kept_aside


def remove_duplicates(scores, boxes):
    """Detections above 0.01, strongest first, without duplicates, at most 50."""
    keep = scores > MIN_SCORE
    scores, boxes = scores[keep], boxes[keep]
    order = torchvision.ops.nms(boxes, scores, DUPLICATE_OVERLAP)[:MAX_DETECTIONS]
    return scores[order].cpu().numpy(), boxes[order].cpu().numpy()


@torch.no_grad()
def predict(net, data, rows, one_photo_at_a_time=False):
    """Row number -> (scores, boxes). The photographs of one visit of one person go through the network together.

    one_photo_at_a_time: every photograph is its own reference, for the variants that compare photographs of a person.
    """
    device = next(net.parameters()).device
    if one_photo_at_a_time:
        visits = [[i] for i in rows]
    else:
        chosen = data.photos.loc[rows]
        visits = [list(g) for g in chosen.groupby(["person", chosen.group == "retractors"]).groups.values()]
    found = {}
    for k in range(0, len(visits), 4):
        together = visits[k:k + 4]
        photos = [i for visit in together for i in visit]
        group = torch.tensor([number for number, visit in enumerate(together) for _ in visit], device=device)
        batch = torch.from_numpy(data.pictures[photos]).to(device).permute(0, 3, 1, 2).float()
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            scores, boxes = net.detect(batch, group)
        for number, i in enumerate(photos):
            found[i] = remove_duplicates(scores[number], boxes[number])
    return found
