import pytest

from math_posttrain.training import build_dpo_adapter_kwargs


def test_dpo_adapter_kwargs_sft_mode():
    kwargs = build_dpo_adapter_kwargs("sft")
    assert kwargs == {"model_adapter_name": "policy", "ref_adapter_name": "sft_ref"}


def test_dpo_adapter_kwargs_base_mode():
    assert build_dpo_adapter_kwargs("base") == {}


def test_dpo_adapter_kwargs_invalid_mode():
    with pytest.raises(ValueError, match="unsupported ref_adapter_mode"):
        build_dpo_adapter_kwargs("invalid")
