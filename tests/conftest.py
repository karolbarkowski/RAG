from dataclasses import replace
from pathlib import Path

import pytest

from ragdemo.pipeline import Pipeline
from ragdemo.settings import Settings

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="session")
def settings(tmp_path_factory):
    """Default config pointed at the sample corpus, with a throwaway index directory."""
    base = Settings.from_yaml(ROOT / "config" / "default.yaml")
    return replace(
        base,
        data_dir=ROOT / "data" / "raw",
        index_root=tmp_path_factory.mktemp("index"),
        gate_examples=ROOT / "config" / "gate_examples.yaml",
    )


@pytest.fixture(scope="session")
def pipeline(settings):
    """Builds every index over the sample corpus once (embedding takes ~20 s)."""
    return Pipeline.open(settings)
