import torch

from litecariesnet.model import LiteCariesNet, load_litecariesnet, parameter_count


def test_number_of_parameters_of_the_article():
    assert parameter_count(LiteCariesNet(pretrained=False)) == 433_224


def test_one_score_and_one_box_for_every_place():
    net = LiteCariesNet(pretrained=False).eval()
    with torch.no_grad():
        scores, boxes = net.detect(torch.rand(2, 3, 480, 640) * 255, torch.zeros(2, dtype=torch.long))
    assert scores.shape == (2, 30 * 40) and boxes.shape == (2, 30 * 40, 4)
    assert 0 <= scores.min() and scores.max() <= 1
    assert (boxes[..., 2] >= boxes[..., 0]).all() and (boxes[..., 3] >= boxes[..., 1]).all()


def test_saved_weights_can_be_loaded(tmp_path):
    net = LiteCariesNet(pretrained=False)
    torch.save(net.state_dict(), tmp_path / "weights.pt")
    loaded = load_litecariesnet(tmp_path / "weights.pt")
    assert all(torch.equal(a, b) for a, b in zip(net.state_dict().values(), loaded.state_dict().values()))
