from neuralens.dataset import Dataset, Sample
from neuralens.features import FEATURE_NAMES


def feats(**over):
    d = {n: 0.0 for n in FEATURE_NAMES}
    d.update(over)
    return d


def sample(commit="c1", ts=100, test="t.py::a", label=0, cutoff=None, **over):
    return Sample(commit, ts, test, feats(**over), label, ts - 1 if cutoff is None else cutoff)


def make_splits():
    """A clean train/calib/test triple with both classes."""
    tr = Dataset([sample("c1", 10, "t::a", 0, n_files=1), sample("c1", 10, "t::b", 1, n_files=3),
                  sample("c2", 20, "t::a", 0, n_files=2), sample("c2", 20, "t::b", 1, n_files=1)])
    ca = Dataset([sample("c3", 30, "t::a", 0, n_files=2), sample("c3", 30, "t::b", 1, n_files=1)])
    te = Dataset([sample("c4", 40, "t::a", 0, n_files=1), sample("c4", 40, "t::b", 1, n_files=2)])
    return tr, ca, te
