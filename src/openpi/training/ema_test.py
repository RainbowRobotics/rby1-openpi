import pytest
import torch

from openpi.training.ema import ExponentialMovingAverage


class TiedModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
        self.alias = self.weight
        self.register_buffer("counter", torch.tensor(7))


def test_ema_recurrence_and_tied_parameters():
    model = TiedModel()
    ema = ExponentialMovingAverage(model, 0.99)
    expected = model.weight.detach().clone()
    for value in (3.0, 5.0, -2.0):
        with torch.no_grad():
            model.weight.fill_(value)
        ema.update(model)
        expected = 0.99 * expected + 0.01 * model.weight.detach()
    assert len(ema.shadow) == 1
    assert ema.num_updates == 3
    torch.testing.assert_close(ema.shadow["weight"], expected)


def test_model_state_dict_exports_ema_tied_aliases_and_buffers_without_live_mutation():
    model = TiedModel()
    ema = ExponentialMovingAverage(model, 0.5)
    with torch.no_grad():
        model.weight.add_(10)
        model.counter.fill_(11)
    before = {
        name: (tensor.data_ptr(), tensor.device, tensor._version, tensor.detach().clone())  # noqa: SLF001
        for name, tensor in model.state_dict(keep_vars=True).items()
    }

    exported = ema.model_state_dict(model, ema.state_dict())

    assert exported.keys() == {"weight", "alias", "counter"}
    assert exported["weight"].device.type == "cpu"
    assert exported["counter"].device.type == "cpu"
    assert torch.equal(exported["weight"], torch.tensor([1.0, 2.0]))
    assert torch.equal(exported["alias"], exported["weight"])
    assert exported["alias"].untyped_storage().data_ptr() == exported["weight"].untyped_storage().data_ptr()
    assert torch.equal(exported["counter"], before["counter"][3])
    assert model.weight is model.alias
    for name, tensor in model.state_dict(keep_vars=True).items():
        pointer, device, version, values = before[name]
        assert tensor.data_ptr() == pointer
        assert tensor.device == device
        assert tensor._version == version  # noqa: SLF001 - Regression guard for autograd hooks.
        assert torch.equal(tensor, values)


def test_ema_restore_and_continue():
    model = TiedModel()
    ema = ExponentialMovingAverage(model, 0.99)
    ema.update(model)
    restored = ExponentialMovingAverage(model, 0.99)
    restored.load_state_dict(ema.state_dict())
    with torch.no_grad():
        model.weight.add_(2)
    ema.update(model)
    restored.update(model)
    assert restored.num_updates == 2
    torch.testing.assert_close(restored.shadow["weight"], ema.shadow["weight"])
    with pytest.raises(ValueError, match="decay changed"):
        ExponentialMovingAverage(model, 0.9).load_state_dict(ema.state_dict())


@pytest.mark.parametrize("decay", [-0.1, 1.0, float("nan")])
def test_invalid_decay(decay):
    with pytest.raises(ValueError, match="EMA decay"):
        ExponentialMovingAverage(TiedModel(), decay)
