"""Core library: unit tests on toy inputs, then regression tests against the
tables saved by the original notebooks. No network, no GPU.

Run from the repo:  python -m pytest nesg_experiments/tests -p no:cacheprovider
"""

import numpy as np
import pandas as pd
import pytest

from nesg import data, metrics, paths, probes

PURPOSE = "tests: regression of nesg against the saved test-set tables"


# ----------------------------------------------------------------- unit tests
def test_auroc_basic_and_single_class():
    assert metrics.auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert metrics.auroc([0, 1], [0.5, 0.5]) == 0.5
    assert np.isnan(metrics.auroc([1, 1], [0.1, 0.2]))


def test_pairs_are_unique_when_two_families_are_shared():
    labels = np.array([1, 0, 1, 0])
    families = [{"A", "B"}, {"A", "B"}, {"C"}, set()]
    pairs = metrics.within_family_pairs(labels, families)
    assert pairs.tolist() == [[0, 1]]  # counted once although A and B are both shared


def test_pair_auroc_counts_ties_as_half():
    pairs = np.array([[0, 1], [2, 1]])
    assert metrics.pair_auroc(np.array([1.0, 0.0, 0.0]), pairs) == 0.75


def test_within_family_summary_respects_population():
    labels = np.array([1, 0, 1, 0])
    scores = np.array([0.9, 0.1, 0.2, 0.8])
    pairs = metrics.within_family_pairs(labels, [{"A"}, {"A"}, {"B"}, {"B"}])
    everything = metrics.within_family_summary(labels, scores, pairs)
    assert everything["n_pairs"] == 2 and everything["within"] == 0.5
    first_family = metrics.within_family_summary(labels, scores, pairs, np.array([1, 1, 0, 0], bool))
    assert first_family["n_pairs"] == 1 and first_family["within"] == 1.0


def test_group_bootstrap_brackets_the_point_estimate():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 300)
    scores = labels + rng.normal(0, 1, 300)
    point, low, high = metrics.group_bootstrap(labels, scores, np.arange(300) // 3, n_boot=200)
    assert low < point < high


def test_probe_separates_a_linearly_separable_problem():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    y = (X[:, 0] > 0).astype(int)
    probe = probes.fit_probe(X, y, C=1.0)
    assert metrics.auroc(y, probe.decision_function(X)) > 0.99


# ---------------------------------------------------- regression on real data
def test_development_cohort_shape():
    dev = data.load_development()
    assert len(dev) == 3052 and dev.sha256.is_unique
    assert dev.split.value_counts().to_dict() == {"train": 2361, "validation": 691}
    assert dev.groupby("homology_group").split.nunique().max() == 1  # no group spans splits
    assert dev[list(paths.PROPERTIES)].isna().sum().max() == 3     # the three X-containing sequences


def test_pfam_kinds_differ_and_cover_the_same_proteins():
    raw, resolved = data.load_pfam("raw"), data.load_pfam("resolved")
    assert (len(raw), len(resolved)) == (4895, 3580)
    assert set(raw.sha256) == set(resolved.sha256)
    with pytest.raises(ValueError):
        data.load_pfam("anything else")


def test_embeddings_align_with_cohort():
    dev = data.load_development()
    embeddings = data.load_embeddings("development")
    assert tuple(embeddings.layers) == paths.LAYERS and set(embeddings.sha256) == set(dev.sha256)
    assert embeddings.rows(dev.sha256[:5], 33).shape == (5, 1280)
    with pytest.raises(KeyError):
        embeddings.rows(["not-a-protein"], 33)


@pytest.fixture(scope="module")
def test_cohort():
    return data.load_test_cohort(PURPOSE)


def test_test_access_needs_a_purpose_and_is_logged(test_cohort):
    with pytest.raises(ValueError):
        data.load_test_cohort("  ")
    assert PURPOSE in paths.TEST_ACCESS_LOG.read_text()


def test_figure1_all_and_unseen_auroc_match_saved(test_cohort):
    saved = pd.read_csv(paths.TEST_SOL_NOVELTY, sep="\t").set_index("layer")
    unseen = test_cohort.pfam_status.eq("unseen_only")
    assert int(unseen.sum()) == 309
    for layer in paths.LAYERS:
        scores = test_cohort[f"layer_{layer}"]
        assert abs(metrics.auroc(test_cohort.label, scores) - saved.all_test_auroc[layer]) < 1e-9
        assert abs(metrics.auroc(test_cohort.label[unseen], scores[unseen]) - saved.unseen_family_auroc[layer]) < 1e-9


def test_figure3_within_family_matches_saved(test_cohort):
    saved = pd.read_csv(paths.TEST_WITHIN, sep="\t")
    support = pd.read_csv(paths.TEST_WITHIN_SUPPORT, sep="\t").set_index("population")
    pairs = metrics.within_family_pairs(test_cohort.label, test_cohort.resolved_pfams)
    populations = {
        "All test proteins": np.ones(len(test_cohort), bool),
        "Unseen-family test subset": test_cohort.pfam_status.eq("unseen_only").to_numpy(),
    }
    for name, mask in populations.items():
        for layer in paths.LAYERS:
            got = metrics.within_family_summary(test_cohort.label, test_cohort[f"layer_{layer}"], pairs, mask)
            row = saved[(saved.population == name) & (saved.layer == layer)].iloc[0]
            assert abs(got["overall"] - row.overall_auroc) < 1e-9
            assert abs(got["eligible"] - row.matched_auroc) < 1e-9
            assert abs(got["within"] - row.within_auroc) < 1e-9
        assert (got["n_proteins"], got["n_eligible"], got["n_pairs"]) == tuple(
            support.loc[name, ["n_proteins", "n_eligible", "n_pairs"]]
        )


def test_refit_probe_reproduces_saved_scores(test_cohort):
    """Cached embeddings + saved C + fit_probe give back the saved test scores."""
    dev = data.load_development()
    train = dev[dev.split == "train"]
    C = pd.read_csv(paths.TEST_SOL_AUROC, sep="\t").set_index("layer").C
    development, test = data.load_embeddings("development"), data.load_embeddings("test")
    for layer in (4, 33):
        probe = probes.fit_probe(development.rows(train.sha256, layer), train.label, C=C[layer])
        scores = probe.decision_function(test.rows(test_cohort.sha256, layer))
        assert np.abs(scores - test_cohort[f"layer_{layer}"]).max() < 1e-3


# ------------------------------------------------- cross-validated probe, test Pfam
def test_fit_probe_cv_picks_the_best_c_and_breaks_ties_low():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 6))
    y = (X[:, 0] + 0.3 * rng.normal(size=300) > 0).astype(int)
    folds = np.arange(300) % 5
    probe, C, cv_auroc = probes.fit_probe_cv(X, y, folds)
    assert C in probes.C_GRID and cv_auroc > 0.9
    assert metrics.auroc(y, probe.decision_function(X)) > 0.9
    # a grid of identical candidates is a tie, which goes to the smaller value
    _, tied, _ = probes.fit_probe_cv(X, y, folds, C_grid=(1.0, 1.0 + 1e-12))
    assert tied == 1.0


def test_test_pfam_has_no_labels_and_matches_the_cohort(test_cohort):
    purpose = "tests: test family memberships load without labels"
    resolved = data.load_test_pfam("resolved", purpose)
    assert list(resolved.columns) == ["sha256", "pfam"]
    from_cohort = {(s, f) for s, fs in zip(test_cohort.sha256, test_cohort.resolved_pfams) for f in fs}
    assert set(map(tuple, resolved.to_numpy())) == from_cohort
    raw = data.load_test_pfam("raw", purpose)
    assert from_cohort <= set(map(tuple, raw.to_numpy()))            # resolving only removes hits
    assert raw.sha256.nunique() == 654 and set(raw.sha256) <= set(test_cohort.sha256)
    with pytest.raises(ValueError):
        data.load_test_pfam("raw", "")


def test_domain_table_reproduces_the_pipeline_raw_memberships():
    """The table used for raw test memberships gives back the development ones exactly."""
    hits = pd.read_csv(paths.DOMAIN_TABLE, sep="\t", low_memory=False, usecols=["sha256", "pfam"])
    dev = data.load_development()
    in_dev = hits.loc[hits.sha256.isin(dev.sha256), ["sha256", "pfam"]]   # read_csv keeps file column order
    from_table = set(map(tuple, in_dev.drop_duplicates().to_numpy()))
    assert from_table == set(map(tuple, data.load_pfam("raw").to_numpy()))
