import os
import pytest

os.environ.setdefault("NEURALENS_ALLOW_UNSAFE", "1")

from neuralens.synth import generate_repo  # noqa: E402


@pytest.fixture(scope="session")
def synth_repo(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("synth") / "repo")
    kinds = generate_repo(path, n_commits=14, n_modules=3, seed=3)
    return path, kinds
