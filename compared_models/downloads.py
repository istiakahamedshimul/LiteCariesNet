"""Published starting weights (COCO) of the compared models."""

import os

import torch


def fetch(address, folder):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, address.split("/")[-1])
    if not os.path.exists(path):
        torch.hub.download_url_to_file(address, path, progress=False)
    return path


def copy_matching(net, published, name):
    """Take over every published tensor whose name and shape fit; the output layers have another number of classes."""
    own = net.state_dict()
    fitting = {key: value for key, value in published.items() if key in own and own[key].shape == value.shape}
    net.load_state_dict(fitting, strict=False)
    print(f"  {name}: published weights used for {len(fitting)} of {len(own)} tensors")
