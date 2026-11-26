# qda-quark's R1 preset must list every writer of the residual stream, including the vision merger.
# Needs the tiny audit models; CPU only.
import copy
import sys

import pytest
import torch

# The models here run on the CPU: without flash-linear-attention (Triton, GPU only) transformers uses its torch path.
sys.modules.setdefault("fla", None)
sys.modules.setdefault("causal_conv1d", None)
pytestmark = pytest.mark.skipif(
    sys.modules.get("fla") is not None, reason="flash-linear-attention is loaded: its kernels need a GPU"
)

ROOT = "/mnt/nvme1/yuzho/qda_quark_work/audit-native"
MTYPE = {"dense": "qwen3_5", "moe": "qwen3_5_moe"}


@pytest.mark.skipif(not __import__("os").path.isdir(ROOT), reason="needs the tiny audit models")
@pytest.mark.parametrize("kind", ["dense", "moe"])
def test_image_prompt_survives_r1(kind):
    from qda_quark.methods import rotation_default
    from quark.torch.algorithm.rotation.rotation import RotationProcessor
    from quark.torch.quantization.config.config import _load_quant_algo_config_from_dict
    from quark.torch.utils.llm import get_model, preprocess_for_quantization

    net, _ = get_model(f"{ROOT}/{kind}", "float32", "cpu", None, False, "eager", trust_remote_code=False)
    net.eval()
    preprocess_for_quantization(net)
    cfg, vision = net.config, net.config.vision_config
    torch.manual_seed(0)
    t, h, w = 1, 4, 4
    ids = torch.randint(0, 1000, (1, 20))
    ids[0, 6:10] = cfg.image_token_id
    inputs = dict(
        input_ids=ids,
        pixel_values=torch.randn(t * h * w, vision.in_channels * vision.temporal_patch_size * vision.patch_size**2),
        image_grid_thw=torch.tensor([[t, h, w]]),
        mm_token_type_ids=(ids == cfg.image_token_id).int(),
    )
    rotated = copy.deepcopy(net)
    rotation = _load_quant_algo_config_from_dict(rotation_default(MTYPE[kind], cfg.text_config.hidden_size))
    with torch.no_grad():
        RotationProcessor(rotated, rotation, None).apply()
        a, b = net(**inputs).logits.double(), rotated(**inputs).logits.double()
    assert ((a - b).norm() / a.norm()).item() < 1e-4
