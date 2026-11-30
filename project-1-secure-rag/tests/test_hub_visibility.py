"""`--private` se aplica también a un repo del Hub que ya existía.

`create_repo(..., exist_ok=True)` no cambia la visibilidad de un repo existente: con
`--private true` (el valor por defecto) sobre uno público, el Space se publicaba en él
sin ningún aviso.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "hf_upload_space.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("hf_upload_space", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeHfApi:
    """Apunta las llamadas en vez de hablar con el Hub."""

    calls: list[tuple[str, dict]] = []

    def __init__(self, *args, **kwargs) -> None:
        pass

    def create_repo(self, **kwargs) -> None:
        self.calls.append(("create_repo", kwargs))

    def update_repo_settings(self, **kwargs) -> None:
        self.calls.append(("update_repo_settings", kwargs))

    def upload_folder(self, **kwargs) -> None:
        self.calls.append(("upload_folder", kwargs))


# Sin --private vale el valor por defecto, `true`: nunca se abre un repo por omisión.
@pytest.mark.parametrize(
    ("flag", "private"), [(["--private", "true"], True), (["--private", "false"], False), ([], True)]
)
def test_la_visibilidad_pedida_se_aplica_antes_de_subir(tmp_path, monkeypatch, capsys, flag, private):
    script = _load_script()
    FakeHfApi.calls = []
    monkeypatch.setattr(script, "HfApi", FakeHfApi)
    monkeypatch.setattr(script, "stage_space", lambda: tmp_path)
    extra: list[str] = []  # este script no tiene más argumentos obligatorios
    monkeypatch.setattr(sys, "argv", ["hf_upload_space.py", "--repo-id", "usuario/repo", *extra, *flag])

    script.main()

    names = [name for name, _ in FakeHfApi.calls]
    assert names.index("update_repo_settings") < names.index("upload_folder")
    assert dict(FakeHfApi.calls)["update_repo_settings"] == {
        "repo_id": "usuario/repo",
        "repo_type": "space",
        "private": private,
    }
    # El cambio de visibilidad de un repo que ya existía no es silencioso.
    assert f"usuario/repo: {'privado' if private else 'público'}" in capsys.readouterr().out


def test_si_no_se_puede_fijar_la_visibilidad_no_se_sube_nada(tmp_path, monkeypatch):
    # Token sin permiso sobre los ajustes o error de red: nada acaba en un repo público.
    script = _load_script()
    FakeHfApi.calls = []

    def rechaza(self, **kwargs) -> None:
        raise PermissionError("403 Forbidden")

    monkeypatch.setattr(FakeHfApi, "update_repo_settings", rechaza)
    monkeypatch.setattr(script, "HfApi", FakeHfApi)
    monkeypatch.setattr(script, "stage_space", lambda: tmp_path)
    argv = ["hf_upload_space.py", "--repo-id", "usuario/repo"]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(PermissionError):
        script.main()

    assert "upload_folder" not in [name for name, _ in FakeHfApi.calls]
