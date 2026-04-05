from pathlib import Path

from rag_cli.core import config


def test_root_dir_points_to_repo_root():
    assert config.ROOT_DIR == Path(__file__).resolve().parents[1]


def test_settings_resolve_relative_paths_from_repo_root(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test")
    monkeypatch.setenv("KB_DIR", "knowledge_base")
    monkeypatch.setenv("CHROMA_DIR", ".rag_index/test-chroma")

    settings = config.Settings.from_env()

    assert settings.docs_dir == (config.ROOT_DIR / "knowledge_base").resolve()
    assert settings.chroma_dir == (config.ROOT_DIR / ".rag_index/test-chroma").resolve()
    assert settings.chroma_dir.is_dir()
