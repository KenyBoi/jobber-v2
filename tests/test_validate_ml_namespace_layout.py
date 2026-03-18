from pathlib import Path

from tools.validate_ml_namespace_layout import validate_ml_namespace_layout


def _write_shim(repo_root: Path) -> None:
    ai_ml_dir = repo_root / "ai_ml"
    ai_ml_dir.mkdir()
    (ai_ml_dir / "__init__.py").write_text(
        'from pathlib import Path\n'
        '_legacy_package_dir = Path(__file__).resolve().parent.parent / "ai-ml"\n'
        'if _legacy_package_dir.is_dir():\n'
        '    __path__.append(str(_legacy_package_dir))\n',
        encoding="utf-8",
    )


def test_validate_layout_accepts_shim_only_ai_ml_namespace(tmp_path: Path) -> None:
    (tmp_path / "ai-ml").mkdir()
    _write_shim(tmp_path)

    errors = validate_ml_namespace_layout(tmp_path)

    assert errors == []


def test_validate_layout_rejects_duplicate_implementation_inside_ai_ml(
    tmp_path: Path,
) -> None:
    (tmp_path / "ai-ml").mkdir()
    _write_shim(tmp_path)
    (tmp_path / "ai_ml" / "backtester").mkdir()

    errors = validate_ml_namespace_layout(tmp_path)

    assert any(
        "Duplicate ML implementation detected under ai_ml/" in error
        for error in errors
    )


def test_validate_layout_rejects_missing_shim_package(tmp_path: Path) -> None:
    (tmp_path / "ai-ml").mkdir()

    errors = validate_ml_namespace_layout(tmp_path)

    assert "ERROR: Missing required ML shim namespace: ai_ml/" in errors
