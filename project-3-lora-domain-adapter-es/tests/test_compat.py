import pytest

from lora_domain_adapter.compat import warmup_argument


def test_transformers_4_keeps_warmup_ratio():
    assert warmup_argument(0.03, {"warmup_ratio", "warmup_steps"}) == {"warmup_ratio": 0.03}


def test_transformers_5_translates_to_fractional_warmup_steps():
    # transformers 5 ya no tiene `warmup_ratio`; warmup_steps < 1 es una proporción.
    assert warmup_argument(0.03, {"warmup_steps"}) == {"warmup_steps": 0.03}


@pytest.mark.parametrize("ratio", [-0.1, 1.0, 3.0])
def test_out_of_range_ratio_is_rejected(ratio):
    with pytest.raises(ValueError):
        warmup_argument(ratio, {"warmup_steps"})
