from __future__ import annotations

from onprem_ai_kit import __version__, get_model, list_gpus, size_deployment
from onprem_ai_kit.sizing import Scenario


def test_public_api() -> None:
    assert __version__ == "0.1.0"
    assert get_model("llama-3.1-8b").layers == 32
    assert len(list_gpus()) >= 9
    result = size_deployment(Scenario(users=8, model="gemma-3-12b", gpu="rtx-5090", ha=False))
    assert result.gpu.id == "rtx-5090"
