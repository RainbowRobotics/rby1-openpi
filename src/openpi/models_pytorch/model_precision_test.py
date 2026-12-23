import importlib.util
import pathlib
import sys
from types import SimpleNamespace

import pytest
import torch

import openpi.models_pytorch.gemma_pytorch as gemma_pytorch
from openpi.models_pytorch.gemma_pytorch import PaliGemmaWithExpertModel
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch


class _TinyVision(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)
        self.autocast_enabled = []

    def get_image_features(self, image):
        self.autocast_enabled.append(torch.is_autocast_enabled("cpu"))
        return self.proj(image)


class _TinyPaliGemma(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _TinyVision()


class _TinyRotaryEmbedding(torch.nn.Module):
    def forward(self, x, position_ids):
        shape = (*position_ids.shape, x.shape[-1])
        return torch.ones(shape, dtype=x.dtype, device=x.device), torch.zeros(shape, dtype=x.dtype, device=x.device)


class _TinyLanguageModel(torch.nn.Module):
    def __init__(self, replacement_modeling_gemma, *, use_adarms):
        super().__init__()
        config = SimpleNamespace(
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=8,
            num_key_value_heads=8,
            head_dim=2,
            attention_bias=False,
            attention_dropout=0.0,
            hidden_act="gelu_pytorch_tanh",
            rms_norm_eps=1e-6,
            use_adarms=use_adarms,
            adarms_cond_dim=16 if use_adarms else None,
        )
        self.layers = torch.nn.ModuleList([replacement_modeling_gemma.GemmaDecoderLayer(config, layer_idx=0)])
        self.norm = replacement_modeling_gemma.GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, cond_dim=config.adarms_cond_dim
        )
        self.rotary_emb = _TinyRotaryEmbedding()
        self.gradient_checkpointing = True


class _TinyJointPaliGemma(torch.nn.Module):
    def __init__(self, language_model):
        super().__init__()
        self.language_model = language_model
        self.model = torch.nn.Module()
        self.model.language_model = language_model
        self.config = SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=1))


class _TinyExpert(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model


def _tiny_gemma_wrapper():
    model = PaliGemmaWithExpertModel.__new__(PaliGemmaWithExpertModel)
    torch.nn.Module.__init__(model)
    model.paligemma = _TinyPaliGemma()
    model.gemma_expert = torch.nn.Module()
    model._training_compute_dtype = None  # noqa: SLF001
    return model


def _load_replacement_modeling_gemma():
    replacement_path = (
        pathlib.Path(gemma_pytorch.__file__).with_name("transformers_replace")
        / "models"
        / "gemma"
        / "modeling_gemma.py"
    )
    module_name = "transformers.models.gemma.modeling_gemma_openpi_precision_test"
    spec = importlib.util.spec_from_file_location(module_name, replacement_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _tiny_joint_gemma_wrapper(replacement_modeling_gemma, *, use_adarms):
    model = PaliGemmaWithExpertModel.__new__(PaliGemmaWithExpertModel)
    torch.nn.Module.__init__(model)
    prefix_model = _TinyLanguageModel(replacement_modeling_gemma, use_adarms=False)
    expert_model = _TinyLanguageModel(replacement_modeling_gemma, use_adarms=use_adarms)
    model.paligemma = _TinyJointPaliGemma(prefix_model)
    model.gemma_expert = _TinyExpert(expert_model)
    model._training_compute_dtype = None  # noqa: SLF001
    return model.to(dtype=torch.float32)


def test_bfloat16_training_compute_keeps_fp32_master_params_and_checkpoint_context():
    model = _tiny_gemma_wrapper().train()
    model.set_training_compute_dtype("bfloat16")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    original_weight = model.paligemma.model.proj.weight.detach().clone()
    inputs = torch.randn(2, 4, requires_grad=True)

    output = torch.utils.checkpoint.checkpoint(model.embed_image, inputs, use_reentrant=False)
    output.float().square().mean().backward()
    optimizer.step()

    parameter = model.paligemma.model.proj.weight
    assert output.dtype == torch.bfloat16
    assert len(model.paligemma.model.autocast_enabled) >= 2
    assert all(model.paligemma.model.autocast_enabled)
    assert parameter.dtype == torch.float32
    assert parameter.grad is not None
    assert parameter.grad.dtype == torch.float32
    assert optimizer.state[parameter]["exp_avg"].dtype == torch.float32
    assert not torch.equal(parameter, original_weight)


@pytest.mark.parametrize("use_adarms", [False, True])
def test_joint_forward_uses_bf16_gemms_fp32_norms_and_checkpoint_recompute(use_adarms, monkeypatch):
    replacement_modeling_gemma = _load_replacement_modeling_gemma()
    monkeypatch.setattr(gemma_pytorch, "modeling_gemma", replacement_modeling_gemma)
    model = _tiny_joint_gemma_wrapper(replacement_modeling_gemma, use_adarms=use_adarms).train()
    model.set_training_compute_dtype("bfloat16")
    expert_layer = model.gemma_expert.model.layers[0]
    q_proj_dtypes = []
    o_proj_input_dtypes = []
    norm_dense_outputs = []
    expert_layer.self_attn.q_proj.register_forward_hook(
        lambda _module, inputs, output: q_proj_dtypes.append((inputs[0].dtype, output.dtype))
    )
    expert_layer.self_attn.o_proj.register_forward_pre_hook(
        lambda _module, inputs: o_proj_input_dtypes.append(inputs[0].dtype)
    )
    if use_adarms:
        expert_layer.input_layernorm.dense.register_forward_hook(
            lambda _module, inputs, output: norm_dense_outputs.append(
                (torch.is_autocast_enabled("cpu"), inputs[0].dtype, output.dtype)
            )
        )

    prefix_embs = torch.randn(2, 2, 16, requires_grad=True)
    suffix_embs = torch.randn(2, 3, 16, requires_grad=True)
    cond = torch.randn(2, 16) if use_adarms else None
    attention_mask = torch.zeros(2, 1, 5, 5)
    position_ids = torch.arange(5).expand(2, -1)

    outputs, _ = model.forward(
        attention_mask=attention_mask,
        position_ids=position_ids,
        inputs_embeds=[prefix_embs, suffix_embs],
        use_cache=False,
        adarms_cond=[None, cond],
    )
    (outputs[0].float().sum() + outputs[1].float().sum()).backward()

    assert outputs[0].dtype == torch.bfloat16
    assert outputs[1].dtype == torch.bfloat16
    assert len(q_proj_dtypes) >= 2
    assert all(item == (torch.bfloat16, torch.bfloat16) for item in q_proj_dtypes)
    assert len(o_proj_input_dtypes) >= 2
    assert all(dtype == torch.bfloat16 for dtype in o_proj_input_dtypes)
    assert expert_layer.self_attn.q_proj.weight.dtype == torch.float32
    assert expert_layer.self_attn.q_proj.weight.grad is not None
    assert expert_layer.self_attn.q_proj.weight.grad.dtype == torch.float32
    if use_adarms:
        assert len(norm_dense_outputs) >= 2
        assert all(item == (False, torch.float32, torch.float32) for item in norm_dense_outputs)


@pytest.mark.parametrize("training", [False, True])
def test_legacy_bfloat16_joint_forward_without_compute_api_preserves_selective_norms(training, monkeypatch):
    replacement_modeling_gemma = _load_replacement_modeling_gemma()
    monkeypatch.setattr(gemma_pytorch, "modeling_gemma", replacement_modeling_gemma)
    model = _tiny_joint_gemma_wrapper(replacement_modeling_gemma, use_adarms=True)
    model.to(dtype=torch.bfloat16)
    for module in model.modules():
        if isinstance(module, replacement_modeling_gemma.GemmaRMSNorm):
            module.to(dtype=torch.float32)
    model.train(training)

    prefix_embs = torch.randn(2, 2, 16, dtype=torch.bfloat16, requires_grad=training)
    suffix_embs = torch.randn(2, 3, 16, dtype=torch.bfloat16, requires_grad=training)
    cond = torch.randn(2, 16, dtype=torch.float32)

    outputs, _ = model.forward(
        attention_mask=torch.zeros(2, 1, 5, 5, dtype=torch.bfloat16),
        position_ids=torch.arange(5).expand(2, -1),
        inputs_embeds=[prefix_embs, suffix_embs],
        use_cache=False,
        adarms_cond=[None, cond],
    )

    assert model.training_compute_dtype is None
    assert outputs[0].dtype == torch.bfloat16
    assert outputs[1].dtype == torch.bfloat16
    assert model.gemma_expert.model.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16
    assert model.gemma_expert.model.layers[0].input_layernorm.dense.weight.dtype == torch.float32


def test_training_compute_dtype_preserves_inference_default_and_rejects_bf16_storage():
    model = _tiny_gemma_wrapper()
    model.set_training_compute_dtype("bfloat16")

    model.eval()
    assert model.embed_image(torch.randn(2, 4)).dtype == torch.float32

    model.paligemma.model.proj.to(torch.bfloat16)
    with pytest.raises(ValueError, match="requires FP32 trainable parameters"):
        model.set_training_compute_dtype("float32")


def test_pi0_compute_dtype_api_does_not_cast_projection_parameters():
    model = PI0Pytorch.__new__(PI0Pytorch)
    torch.nn.Module.__init__(model)
    model.paligemma_with_expert = _tiny_gemma_wrapper()
    model.action_in_proj = torch.nn.Linear(2, 4)
    model.time_mlp_in = torch.nn.Linear(4, 4)
    model.time_mlp_out = torch.nn.Linear(4, 4)
    model.pi05 = True
    model.config = SimpleNamespace(action_horizon=3)
    model.gradient_checkpointing_enabled = False
    projection_weight = model.action_in_proj.weight

    result = model.set_training_compute_dtype("bfloat16")
    action_emb, _, _, adarms_cond = model.embed_suffix(
        state=torch.randn(2, 2),
        noisy_actions=torch.randn(2, 3, 2),
        timestep=torch.rand(2),
    )

    assert result is model
    assert model.paligemma_with_expert._training_compute_dtype == torch.bfloat16  # noqa: SLF001
    assert model.action_in_proj.weight is projection_weight
    assert model.action_in_proj.weight.dtype == torch.float32
    assert action_emb.dtype == torch.float32
    assert adarms_cond.dtype == torch.float32


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("explicit_compute", [False, True])
def test_pi05_loss_forward_precision_modes(monkeypatch, training, explicit_compute):
    replacement = _load_replacement_modeling_gemma()
    monkeypatch.setattr(gemma_pytorch, "modeling_gemma", replacement)
    model = PI0Pytorch.__new__(PI0Pytorch)
    torch.nn.Module.__init__(model)
    model.paligemma_with_expert = _tiny_joint_gemma_wrapper(replacement, use_adarms=True)
    model.action_in_proj = torch.nn.Linear(2, 16)
    model.action_out_proj = torch.nn.Linear(16, 2)
    model.time_mlp_in = torch.nn.Linear(16, 16)
    model.time_mlp_out = torch.nn.Linear(16, 16)
    model.pi05 = True
    model.config = SimpleNamespace(action_horizon=3)
    model.gradient_checkpointing_enabled = True
    if explicit_compute:
        model.set_training_compute_dtype("bfloat16")
    else:
        model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    model.train(training)

    state = torch.zeros(2, 2)
    prefix = torch.randn(2, 2, 16)
    monkeypatch.setattr(model, "_preprocess_observation", lambda observation, **kwargs: ([], [], None, None, state))
    monkeypatch.setattr(
        model,
        "embed_prefix",
        lambda *args: (prefix, torch.ones(2, 2, dtype=torch.bool), torch.zeros(2, 2, dtype=torch.bool)),
    )
    actions = torch.randn(2, 3, 2)
    loss = model(None, actions, noise=torch.zeros_like(actions), time=torch.full((2,), 0.5))
    assert loss.shape == actions.shape
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss).all()
    if training:
        loss.mean().backward()
        assert model.action_out_proj.weight.grad.dtype == torch.float32


class _TinySiglipPaliGemma(torch.nn.Module):
    def __init__(self, vision_tower):
        super().__init__()
        self.vision_tower = vision_tower
        self.language_model = torch.nn.Module()

    @property
    def model(self):
        return self

    def get_image_features(self, image):
        return self.vision_tower(image).last_hidden_state


def _tiny_siglip_policy(monkeypatch):
    from transformers.models.siglip.configuration_siglip import SiglipVisionConfig

    replacement_path = (
        pathlib.Path(gemma_pytorch.__file__).with_name("transformers_replace")
        / "models"
        / "siglip"
        / "modeling_siglip.py"
    )
    module_name = "transformers.models.siglip.modeling_siglip_openpi_precision_test"
    spec = importlib.util.spec_from_file_location(module_name, replacement_path)
    assert spec is not None
    assert spec.loader is not None
    replacement = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, replacement)
    spec.loader.exec_module(replacement)
    config = SiglipVisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        image_size=16,
        patch_size=8,
        attention_dropout=0.0,
    )
    config._attn_implementation = "eager"  # noqa: SLF001
    vision = replacement.SiglipVisionModel(config).float()
    policy = PI0Pytorch.__new__(PI0Pytorch)
    torch.nn.Module.__init__(policy)
    policy.paligemma_with_expert = _tiny_gemma_wrapper()
    policy.paligemma_with_expert.paligemma = _TinySiglipPaliGemma(vision)
    policy.paligemma_with_expert.gemma_expert = _TinyExpert(torch.nn.Module())
    policy.gradient_checkpointing_enabled = False
    return policy


@pytest.mark.parametrize("precision", ["bfloat16", "float32"])
def test_siglip_block_checkpointing_preserves_precision_and_gradients(monkeypatch, precision):
    policy = _tiny_siglip_policy(monkeypatch).train()
    policy.set_training_compute_dtype(precision)
    vision = policy.paligemma_with_expert.paligemma.vision_tower
    layers = vision.vision_model.encoder.layers
    expected_dtype = getattr(torch, precision)
    image = torch.randn(1, 3, 16, 16)
    block_dtypes = []
    patch_dtypes = []
    block_calls = [0] * len(layers)

    def count_call(index):
        def hook(_module, _inputs):
            block_calls[index] += 1

        return hook

    for index, layer in enumerate(layers):
        layer.register_forward_pre_hook(count_call(index))
        layer.register_forward_hook(lambda _module, _inputs, output: block_dtypes.append(output[0].dtype))
    vision.vision_model.embeddings.patch_embedding.register_forward_hook(
        lambda _module, _inputs, output: patch_dtypes.append(output.dtype)
    )

    reference = policy.paligemma_with_expert.embed_image(image)
    reference.float().square().mean().backward()
    reference_grads = {name: p.grad.clone() for name, p in vision.named_parameters() if p.grad is not None}
    policy.zero_grad(set_to_none=True)
    block_calls[:] = [0] * len(layers)

    policy.gradient_checkpointing_enable()
    assert all(layer.gradient_checkpointing for layer in layers)
    # Exercise the existing outer image checkpoint together with the inner blocks.
    result = policy._apply_checkpoint(policy.paligemma_with_expert.embed_image, image)  # noqa: SLF001
    result.float().square().mean().backward()

    torch.testing.assert_close(result, reference)
    assert result.dtype == expected_dtype
    assert all(dtype == expected_dtype for dtype in block_dtypes)
    assert all(dtype == torch.float32 for dtype in patch_dtypes)
    assert all(count >= 2 for count in block_calls)
    for name, param in vision.named_parameters():
        assert param.dtype == torch.float32
        if name in reference_grads:
            assert param.grad is not None
            assert param.grad.dtype == torch.float32
            assert torch.isfinite(param.grad).all()
            torch.testing.assert_close(param.grad, reference_grads[name])

    policy.gradient_checkpointing_disable()
    assert not any(layer.gradient_checkpointing for layer in layers)


def test_siglip_training_precision_does_not_change_eval(monkeypatch):
    policy = _tiny_siglip_policy(monkeypatch).eval()
    image = torch.randn(1, 3, 16, 16)
    with torch.no_grad():
        reference = policy.paligemma_with_expert.embed_image(image)
        policy.set_training_compute_dtype("bfloat16")
        result = policy.paligemma_with_expert.embed_image(image)
    assert result.dtype == torch.float32
    torch.testing.assert_close(result, reference, rtol=0, atol=0)


def test_siglip_old_replacement_fails_before_training(monkeypatch):
    policy = _tiny_siglip_policy(monkeypatch)
    vision = policy.paligemma_with_expert.paligemma.vision_tower.vision_model
    del vision._openpi_training_compute_dtype  # noqa: SLF001
    with pytest.raises(RuntimeError, match="installed SigLIP replacement"):
        policy.set_training_compute_dtype("bfloat16")
