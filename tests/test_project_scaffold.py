from pathlib import Path

def test_project_directories_exist():
    root = Path(__file__).resolve().parents[1]
    for name in ("agent", "retrieval", "tools", "app", "data", "artifacts"):
        assert (root / name).is_dir()

def test_env_example_exists():
    root = Path(__file__).resolve().parents[1]
    assert (root / ".env.example").is_file()
