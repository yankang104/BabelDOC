import tomllib
from pathlib import Path

import babeldoc
from babeldoc import const
from babeldoc import main


def test_distribution_version_matches_runtime_and_cli():
    project_file = Path(__file__).resolve().parents[1] / "pyproject.toml"
    metadata = tomllib.loads(project_file.read_text(encoding="utf-8"))
    version = metadata["project"]["version"]
    assert "+yk." in version
    assert version == metadata["bumpver"]["current_version"]
    assert version == babeldoc.__version__ == const.__version__ == main.__version__
