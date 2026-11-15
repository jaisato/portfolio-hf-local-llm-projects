import pytest

from lora_domain_adapter.compat import quantize_4bit, warmup_argument


def test_transformers_4_keeps_warmup_ratio():
    assert warmup_argument(0.03, {"warmup_ratio", "warmup_steps"}) == {"warmup_ratio": 0.03}


def test_transformers_5_translates_to_fractional_warmup_steps():
    # transformers 5 ya no tiene `warmup_ratio`; warmup_steps < 1 es una proporción.
    assert warmup_argument(0.03, {"warmup_steps"}) == {"warmup_steps": 0.03}


@pytest.mark.parametrize("ratio", [-0.1, 1.0, 3.0])
def test_out_of_range_ratio_is_rejected(ratio):
    with pytest.raises(ValueError):
        warmup_argument(ratio, {"warmup_steps"})


@pytest.mark.parametrize(
    ("cfg", "cuda", "expected"),
    [
        ({"load_in_4bit": True}, True, True),
        # Sin la clave vale true, como en la carga: antes attach_lora la leía como false y
        # entrenaba el modelo cuantizado sin prepare_model_for_kbit_training.
        ({}, True, True),
        ({"load_in_4bit": False}, True, False),
        # Sin CUDA no se cuantiza, así que tampoco se prepara ni se pide paged_adamw_8bit.
        ({"load_in_4bit": True}, False, False),
        ({}, False, False),
    ],
)
def test_quantize_4bit_is_one_decision_for_loading_preparing_and_the_optimizer(cfg, cuda, expected):
    assert quantize_4bit(cfg, cuda_available=cuda) is expected
