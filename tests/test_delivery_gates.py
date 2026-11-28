"""Release gate negative regressions; no compiled extension required."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("collection", [False, True])
@pytest.mark.parametrize("color", ["yes", "no"])
def test_no_skips_without_terminal_summary(tmp_path, collection, color):
    (tmp_path / "test_pass.py").write_text("def test_ok():\n    assert True\n")
    skip = "import pytest\n"
    if collection:
        skip += "pytest.skip('collection hidden skip', allow_module_level=True)\n"
    else:
        skip += "def test_skip():\n    pytest.skip('runtime hidden skip')\n"
    (tmp_path / "test_skip.py").write_text(skip)
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools/test_gate.py"), "--no-skips", str(tmp_path),
         "--pytest-arg=-rN", f"--pytest-arg=--color={color}"],
        capture_output=True, text=True,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "unexpected skips: 1" in result.stdout


def test_binary_provenance_rejects_old_same_version_wheel():
    verify = load_tool("verify_release")
    build = {"source_commit": "a" * 40, "source_dirty": False,
             "bbpe_source": "crates.io"}
    assert not verify.validate_build_info(build, "a" * 40)
    assert verify.validate_build_info(build, "c" * 40)
    assert verify.validate_build_info(dict(build, source_dirty=True), "a" * 40)
    assert verify.validate_build_info(dict(build, bbpe_source="../bbpe_rs"), "a" * 40)
    assert verify.validate_build_info(None, "a" * 40)
    assert verify.validate_build_info(build, "")


def test_release_reads_distribution_name_from_pyproject(tmp_path):
    verify = load_tool("verify_release")
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project]\nname = "megadata-rs"\nversion = "0.3.0"\n')
    assert verify._toml_project_name(str(pyproject)) == "megadata-rs"


def test_package_version_reads_distribution_name(monkeypatch):
    import runpy
    from importlib import metadata
    from types import ModuleType

    package = ModuleType("megadata")
    package.__path__ = []
    types = ModuleType("megadata._types")
    types.PTBatch = type("PTBatch", (), {})
    types.SFTBatch = type("SFTBatch", (), {})
    monkeypatch.setitem(sys.modules, "megadata", package)
    monkeypatch.setitem(sys.modules, "megadata._types", types)

    requested = []

    def version(name):
        requested.append(name)
        if name == "megadata-rs":
            return "0.3.0"
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "version", version)
    namespace = runpy.run_path(str(ROOT / "python" / "megadata" / "__init__.py"))
    assert requested == ["megadata-rs"]
    assert namespace["__version__"] == "0.3.0"


@pytest.mark.parametrize("source,expected_rc", [
    ("a" * 40, 0),
    ("c" * 40, 1),
    ("", 1),
])
def test_release_default_entry_checks_repository_head(monkeypatch, tmp_path, source, expected_rc):
    from types import ModuleType

    verify = load_tool("verify_release")
    ext_path = tmp_path / "extension.so"
    ext_path.touch()
    rust = ModuleType("megadata._rust")
    rust.__file__ = str(ext_path)
    rust.__build_info__ = {"source_commit": "a" * 40, "source_dirty": False,
                           "bbpe_source": "crates.io"}
    package = ModuleType("megadata")
    package.__version__ = "0.3.0"
    package._rust = rust
    monkeypatch.setitem(sys.modules, "megadata", package)
    monkeypatch.setitem(sys.modules, "megadata._rust", rust)
    monkeypatch.setattr(verify, "_git_head", lambda root=None: source)
    monkeypatch.setattr(verify, "_toml_version", lambda path: "0.3.0")
    monkeypatch.setattr(verify.metadata, "version", lambda name: "0.3.0")
    monkeypatch.setattr(sys, "argv", ["verify_release.py"])
    assert verify.main() == expected_rc


def test_bootstrap_requires_fixed_sha_and_clean_tree(tmp_path):
    repo = tmp_path / "upstream"
    repo.mkdir()
    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
    (repo / "input").write_text("original")
    subprocess.run(["git", "-C", str(repo), "add", "input"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=Test", "-c",
                    "user.email=test@example.invalid", "commit", "-m", "input"],
                   check=True, capture_output=True)
    sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    base = [sys.executable, str(ROOT / "tools/bootstrap_bbpe_rs.py"), "--dest", str(repo),
            "--repo", str(repo), "--ref"]
    assert subprocess.run(base + [sha], capture_output=True).returncode == 0
    assert subprocess.run(base + ["HEAD"], capture_output=True).returncode != 0
    (repo / "untracked").write_text("dirty")
    assert subprocess.run(base + [sha], capture_output=True).returncode != 0
