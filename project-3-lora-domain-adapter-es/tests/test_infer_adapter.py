"""El adapter que se pide existe, o se dice; nunca un modelo base en silencio."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("peft")

from lora_domain_adapter import infer  # noqa: E402

CFG = {"model_name": "org/base", "load_in_4bit": False}


@pytest.fixture
def loads(monkeypatch):
    """Sustituye la carga real del tokenizer, el modelo base y el adapter."""
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(infer, "load_tokenizer", lambda name: calls.append(("tokenizer", name)) or "tok")
    monkeypatch.setattr(
        infer, "load_base_model", lambda name, load_in_4bit: calls.append(("base", name)) or "base"
    )

    class FakePeftModel:
        @staticmethod
        def from_pretrained(model, path):
            calls.append(("adapter", path))
            return f"{model}+lora"

    monkeypatch.setattr(infer, "PeftModel", FakePeftModel)
    return calls


def test_un_adapter_path_que_no_existe_falla_antes_de_cargar_el_modelo(tmp_path, loads):
    with pytest.raises(FileNotFoundError, match="adapter"):
        infer.load_generation_pipeline({**CFG, "output_dir": str(tmp_path)}, str(tmp_path / "errata"))

    assert loads == []


def test_el_adapter_entrenado_se_carga_sobre_el_base(tmp_path, loads):
    (tmp_path / "adapter").mkdir()

    tokenizer, model = infer.load_generation_pipeline({**CFG, "output_dir": str(tmp_path)})

    assert (tokenizer, model) == ("tok", "base+lora")
    assert ("adapter", str(tmp_path / "adapter")) in loads


def test_sin_entrenar_se_usa_el_base_pero_avisando(tmp_path, loads, capsys):
    tokenizer, model = infer.load_generation_pipeline({**CFG, "output_dir": str(tmp_path)})

    assert model == "base"
    assert "sin LoRA" in capsys.readouterr().err
