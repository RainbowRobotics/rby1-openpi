import os
from types import SimpleNamespace

# The lighting tests compare against the JAX implementation, including its private gamma constant.
# ruff: noqa: SLF001

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import augmax
import jax.numpy as jnp
import numpy as np
import torch

from openpi.models_pytorch import preprocessing_pytorch as preprocessing


def _observation(images: dict[str, torch.Tensor], image_masks=None) -> SimpleNamespace:
    batch_size = next(iter(images.values())).shape[0]
    return SimpleNamespace(
        images=images,
        image_masks={} if image_masks is None else image_masks,
        state=torch.zeros(batch_size, 4),
        tokenized_prompt=None,
        tokenized_prompt_mask=None,
        token_ar_mask=None,
        token_loss_mask=None,
    )


def test_exposure_matches_jax_and_washes_out_highlights():
    from openpi.models import model as jax_model

    # Saturated red, a mid-grey and black; NHWC with batch of 3 different exposures.
    pixels = np.array([[0.9, 0.1, 0.1], [0.5, 0.5, 0.5], [0.0, 0.0, 0.0]], dtype=np.float32)
    image = np.broadcast_to(pixels[None, :, None, :], (3, 3, 1, 3)).copy()
    ev = np.array([0.0, 1.5, -1.0], dtype=np.float32)

    actual = preprocessing.apply_exposure(torch.from_numpy(image), torch.from_numpy(ev)).numpy()
    expected = np.asarray(jax_model.apply_exposure(jnp.asarray(image), jnp.asarray(ev)))
    np.testing.assert_allclose(actual, expected, atol=1e-5)

    np.testing.assert_allclose(actual[0], image[0], atol=1e-5)  # 0 stops is a no-op.
    red_bright, red_dark = actual[1, 0, 0], actual[2, 0, 0]
    assert red_bright[0] == 1.0  # The strongest channel clips first...
    assert red_bright[1] > pixels[0, 1]  # ...while the weak channels keep rising, so the colour washes out.
    saturation = lambda rgb: (rgb.max() - rgb.min()) / rgb.max()  # noqa: E731
    assert saturation(red_bright) < saturation(pixels[0])
    assert np.all(red_dark < pixels[0])
    assert np.all(actual[:, 2] == 0.0)  # Black stays black.


def test_saturation_matches_jax_and_keeps_hue_and_value():
    from openpi.models import model as jax_model

    # Strong red, pale blue, grey and black; NHWC with a batch of 3 saturation factors.
    pixels = np.array([[0.9, 0.1, 0.1], [0.4, 0.5, 0.6], [0.5, 0.5, 0.5], [0.0, 0.0, 0.0]], dtype=np.float32)
    image = np.broadcast_to(pixels[None, :, None, :], (3, 4, 1, 3)).copy()
    factor = np.array([1.0, 0.8, 1.2], dtype=np.float32)

    actual = preprocessing.apply_saturation(torch.from_numpy(image), torch.from_numpy(factor)).numpy()
    expected = np.asarray(jax_model.apply_saturation(jnp.asarray(image), jnp.asarray(factor)))
    np.testing.assert_allclose(actual, expected, atol=1e-6)

    np.testing.assert_allclose(actual[0], image[0], atol=1e-6)  # A factor of 1 is a no-op.
    for batch_index in range(3):
        for pixel_index in range(4):
            hue, saturation, value = augmax.utils.rgb_to_hsv(jnp.asarray(actual[batch_index, pixel_index, 0]))
            ref_hue, ref_saturation, ref_value = augmax.utils.rgb_to_hsv(jnp.asarray(pixels[pixel_index]))
            np.testing.assert_allclose(value, ref_value, atol=1e-6)
            if ref_saturation > 0:
                np.testing.assert_allclose(hue, ref_hue, atol=1e-5)
            expected_saturation = min(ref_saturation * factor[batch_index], 1.0)
            np.testing.assert_allclose(saturation, expected_saturation, atol=1e-5)
    assert actual.min() >= 0.0  # The red is already near full saturation, so 1.2x clips at 1 instead of overshooting.


def test_lighting_constants_match_jax():
    from openpi.models import model as jax_model

    assert preprocessing.LIGHTING_EXPOSURE_STOPS == jax_model.LIGHTING_EXPOSURE_STOPS
    assert preprocessing.LIGHTING_SATURATION == jax_model.LIGHTING_SATURATION
    assert preprocessing._EXPOSURE_GAMMA == jax_model._EXPOSURE_GAMMA


def test_lighting_augmentation_is_off_by_default_and_per_camera_when_enabled():
    images = {key: torch.zeros(4, 224, 224, 3) for key in preprocessing.IMAGE_KEYS}
    observation = _observation(images)

    torch.manual_seed(0)
    default = preprocessing.preprocess_observation_pytorch(observation, train=True)
    torch.manual_seed(0)
    explicit_off = preprocessing.preprocess_observation_pytorch(observation, train=True, lighting_augmentation=False)
    for key in preprocessing.IMAGE_KEYS:
        assert torch.equal(default.images[key], explicit_off.images[key])

    grey = {key: torch.zeros(4, 224, 224, 3) for key in preprocessing.IMAGE_KEYS}  # 0.5 after [-1, 1] -> [0, 1]
    torch.manual_seed(0)
    inference = preprocessing.preprocess_observation_pytorch(
        _observation(grey), train=False, lighting_augmentation=True
    )
    for key in preprocessing.IMAGE_KEYS:
        assert torch.equal(inference.images[key], grey[key])  # Inference never applies augmentation.

    exposure_calls, saturation_calls = [], []
    original_exposure, original_saturation = preprocessing.apply_exposure, preprocessing.apply_saturation

    def recording_apply_exposure(image, ev):
        exposure_calls.append(ev.clone())
        return original_exposure(image, ev)

    def recording_apply_saturation(image, factor):
        saturation_calls.append(factor.clone())
        return original_saturation(image, factor)

    preprocessing.apply_exposure = recording_apply_exposure
    preprocessing.apply_saturation = recording_apply_saturation
    try:
        preprocessing.preprocess_observation_pytorch(_observation(grey), train=True, lighting_augmentation=True)
    finally:
        preprocessing.apply_exposure = original_exposure
        preprocessing.apply_saturation = original_saturation
    assert len(exposure_calls) == len(saturation_calls) == len(preprocessing.IMAGE_KEYS)
    assert all(ev.abs().max() <= preprocessing.LIGHTING_EXPOSURE_STOPS for ev in exposure_calls)
    assert all((factor - 1).abs().max() <= preprocessing.LIGHTING_SATURATION for factor in saturation_calls)
    assert not torch.equal(exposure_calls[0], exposure_calls[1])  # Cameras draw independent exposures.
    assert not torch.equal(saturation_calls[0], saturation_calls[1])
