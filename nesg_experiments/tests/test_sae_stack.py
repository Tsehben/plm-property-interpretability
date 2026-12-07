"""SAE stack: maps, sae, features, selection, interventions.

Everything runs offline on small synthetic inputs: a fake HTTP session stands
in for Hugging Face and a random SAE for the InterProt weights.
"""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from nesg import features, interventions, maps, paths, sae, selection

WIDTH = 1280


# ------------------------------------------------------------------ helpers
def random_sae(n_features=64, k=8, width=WIDTH, seed=0):
    g = torch.Generator().manual_seed(seed)
    w_enc = torch.randn(width, n_features, generator=g) / width ** 0.5
    return sae.SAE(33, w_enc, w_enc.T.clone(), torch.zeros(n_features), torch.randn(width, generator=g) * 0.01, k=k)


def safetensors_bytes(array: np.ndarray, record_id: str) -> bytes:
    """A minimal safetensors file holding one float16 tensor named 'activations'."""
    data = array.astype(np.float16).tobytes()
    header = json.dumps({"__metadata__": {"record_id": record_id},
                         "activations": {"dtype": "F16", "shape": list(array.shape), "data_offsets": [0, len(data)]}})
    header += " " * (-len(header) % 8)
    return len(header).to_bytes(8, "little") + header.encode() + data


class FakeResponse:
    def __init__(self, status, content=b"", headers=None):
        self.status_code, self.content, self.headers = status, content, headers or {}


class FakeSession:
    """Serves byte ranges of in-memory files; can fail the first few requests."""

    def __init__(self, files, fail_with=None, fail_times=0):
        self.files, self.fail_with, self.fail_times, self.requests = files, fail_with, fail_times, 0

    def get(self, url, headers, timeout):
        self.requests += 1
        if self.fail_times > 0:
            self.fail_times -= 1
            return FakeResponse(self.fail_with)
        name = url.rsplit("/", 1)[1].removesuffix(".safetensors")
        if name not in self.files:
            return FakeResponse(404)
        first, last = map(int, headers["Range"].removeprefix("bytes=").split("-"))
        return FakeResponse(206, self.files[name][first:last + 1])


@pytest.fixture
def store(tmp_path):
    rng = np.random.default_rng(0)
    arrays = {"aaa": rng.normal(size=(33, 5, WIDTH)), "bbb": rng.normal(size=(33, 9, WIDTH))}
    files = {name: safetensors_bytes(a, f"NESG_raw:{i * 1000}") for i, (name, a) in enumerate(arrays.items())}
    session = FakeSession(files)
    return maps.MapStore(session=session, index_path=tmp_path / "map_index.json"), arrays, session


# --------------------------------------------------------------------- maps
def test_read_layer_returns_the_right_slice(store):
    map_store, arrays, _ = store
    for name, array in arrays.items():
        for layer in (1, 17, 33):
            got = map_store.read_layer(name, layer)
            assert got.dtype == np.float32
            assert np.array_equal(got, array[layer - 1].astype(np.float16).astype(np.float32))


def test_second_read_of_a_protein_is_one_request_and_index_persists(store, tmp_path):
    map_store, _, session = store
    map_store.read_layer("aaa", 33)
    assert session.requests == 2            # header + data
    map_store.read_layer("aaa", 4)
    assert session.requests == 3            # data only
    map_store.save_index()
    again = maps.MapStore(session=session, index_path=tmp_path / "map_index.json")
    again.read_layer("aaa", 8)
    assert session.requests == 4
    assert maps.MapStore(revision="other", session=session, index_path=tmp_path / "map_index.json").index == {}


def test_rate_limit_is_retried_and_errors_hide_the_url(store, monkeypatch):
    map_store, arrays, session = store
    monkeypatch.setattr(maps.time, "sleep", lambda seconds: None)
    session.fail_with, session.fail_times = 429, 2
    assert map_store.read_layer("bbb", 2).shape == (9, WIDTH)
    with pytest.raises(RuntimeError) as error:
        map_store.read_layer("missing", 2)
    assert "404" in str(error.value) and "http" not in str(error.value).lower().replace("http 404", "")
    with pytest.raises(ValueError):
        map_store.read_layer("aaa", 34)


# ---------------------------------------------------------------------- sae
def test_encode_is_sparse_and_non_negative():
    model = random_sae()
    latents, mu, std = sae.encode(model, torch.randn(20, WIDTH))
    assert latents.shape == (20, 64) and (latents >= 0).all()
    assert ((latents > 0).sum(1) <= model.k).all()
    assert mu.shape == std.shape == (20, 1)


def test_conventions_differ_only_slightly_on_real_residue_vectors():
    """Biased vs unbiased std changes the normalised input by a factor of 0.9996."""
    pilot = paths.LEGACY_RESULTS / "interplm_direct_esm_v1/pilot_diagnostics/first16_residues_esm_hidden_states.npz"
    x = torch.from_numpy(np.load(pilot)["protein0_L33"].astype(np.float32))
    model = random_sae(n_features=256, k=32)
    reference, _, std_ref = sae.encode(model, x, "reference")
    biased, _, std_biased = sae.encode(model, x, "biased")
    assert torch.allclose(std_biased / std_ref, torch.tensor((1279 / 1280) ** 0.5), atol=1e-6)
    assert (reference - biased).abs().max() / reference.abs().max() < 1e-2
    with pytest.raises(ValueError):
        sae.encode(model, x, "something else")


def test_pooled_reconstruction_identity():
    """S @ w_dec + b_pre * mean_std + mean_mu equals the residue-mean of decode(...)."""
    model = random_sae()
    x = torch.randn(30, WIDTH) * 2 + 0.3
    latents, mu, std = sae.encode(model, x)
    direct = sae.decode(model, latents, mu, std).mean(0).numpy()
    s = features.protein_stats(model, x)
    summary = s["S"] @ model.w_dec.numpy() + model.b_pre.numpy() * s["mean_std"] + s["mean_mu"]
    assert np.allclose(direct, summary, atol=1e-4)
    assert np.allclose(s["pooled"], x.mean(0).numpy(), atol=1e-6)


# ----------------------------------------------------------------- features
def test_layer_stats_computes_caches_and_reloads(store, tmp_path, monkeypatch):
    map_store, arrays, session = store
    monkeypatch.setattr(paths, "CACHE", tmp_path / "cache")
    model = random_sae()
    first = features.layer_stats(33, ["aaa", "bbb"], store=map_store, sae=model, progress=False, device="cpu")
    assert first.S.shape == (2, 64) and first.pooled.shape == (2, WIDTH)
    assert features.cache_file(33, "reference").exists()
    assert json.loads(features.cache_file(33, "reference").with_suffix(".json").read_text())["proteins"] == 2
    requests_before = session.requests
    second = features.layer_stats(33, ["aaa", "bbb"], store=map_store, sae=model, progress=False)
    assert session.requests == requests_before and np.array_equal(first.S, second.S)
    assert np.allclose(second.reconstruction(model)[0],
                       second.S[0] @ model.w_dec.numpy() + model.b_pre.numpy() * second.mean_std[0] + second.mean_mu[0],
                       atol=1e-5)
    with pytest.raises(ValueError):
        features.layer_stats(33, ["bbb", "aaa"], store=map_store, sae=model, progress=False)


# ------------------------------------------------- selection + interventions
@pytest.fixture(scope="module")
def planted():
    """A toy layer with known answers.

    feature 0  higher in soluble proteins inside every family (and it drives the label)
    feature 1  fires only in family F0
    feature 2  tracks the property 'size'
    features 3+ noise
    """
    rng = np.random.default_rng(1)
    n, n_features, width = 600, 40, 24
    family = rng.integers(0, 12, n)
    label = rng.integers(0, 2, n)
    size = rng.normal(size=n)
    activation = np.abs(rng.normal(size=(n, n_features))) * (rng.random((n, n_features)) < 0.6)
    activation[:, 0] = 0.2 + 2.0 * label + 0.3 * np.abs(rng.normal(size=n))
    activation[:, 1] = np.where(family == 0, 1.0 + rng.random(n), 0.0)
    activation[:, 2] = np.clip(size + 2.5, 0, None)
    w_dec = rng.normal(size=(n_features, width)).astype(np.float32)
    S = activation.astype(np.float32)
    pooled = (S @ w_dec + 0.05 * rng.normal(size=(n, width))).astype(np.float32)
    stats = features.FeatureStats(33, np.array([f"p{i}" for i in range(n)]), S, S.copy(), (S > 0).astype(np.float32),
                                  np.ones(n, np.float32), np.zeros(n, np.float32), pooled)
    model = sae.SAE(33, torch.zeros(width, n_features), torch.from_numpy(w_dec),
                    torch.zeros(n_features), torch.zeros(width))
    cohort = pd.DataFrame({"sha256": stats.sha256, "label": label, "size": size,
                           "split": np.where(np.arange(n) < 420, "train", "validation")})
    families = [frozenset({f"F{g}"}) for g in family]
    return stats, model, cohort, families


def test_score_table_finds_the_planted_features(planted):
    stats, _, cohort, families = planted
    table = selection.score_table(stats, cohort, families, ["size"])
    assert table.within_family.abs().idxmax() == 0 and table.within_family[0] > 0
    assert table.family.idxmax() == 1 and table.family[1] == 1.0 and table.family_best[1] == "F0"
    assert table["size"].abs().idxmax() == 2 and table["size"][2] > 0.9
    assert table.attrs["n_mixed_families"] == 12 and table.attrs["split"] == "train"


def test_selection_uses_only_the_requested_split(planted):
    stats, _, cohort, families = planted
    shuffled = cohort.copy()
    validation = shuffled.split.eq("validation").to_numpy()
    shuffled.loc[validation, "label"] = 1 - shuffled.loc[validation, "label"]  # corrupt validation labels
    a = selection.score_table(stats, cohort, families, [])
    b = selection.score_table(stats, shuffled, families, [])
    assert np.allclose(a.within_family, b.within_family)


def test_tie_handling_changes_family_scores_only_through_ties():
    Lhit = np.array([[0.0], [0.0], [0.0], [0.5], [0.0], [0.0]])     # mostly tied at zero
    families = [frozenset({"A"})] * 3 + [frozenset({"B"})] * 3
    average, _ = selection.family_selectivity(Lhit, families, ties="average")
    assert np.isclose(average[0], 4 / 6)                             # 1 of 3 B proteins fires: (3 + 6*0.5)/9
    ordinal, _ = selection.family_selectivity(Lhit, families, ties="ordinal")
    assert ordinal[0] != average[0]                                  # order-dependent answer
    with pytest.raises(ValueError):
        selection.family_selectivity(Lhit, families, ties="nope")


def test_top_features_is_deterministic_and_reports_ties():
    table = pd.DataFrame({"feature": range(6), "live": [True, True, True, True, False, True],
                          "family": [1.0, 1.0, 1.0, 0.7, 9.0, 1.0]})
    chosen, signs, tied = selection.top_features(table, "family", 2)
    assert chosen.tolist() == [0, 1] and tied == 2 and signs.tolist() == [1, 1]   # dead feature 4 never chosen
    chosen, _, tied = selection.top_features(table, "family", 5)
    assert sorted(chosen.tolist()) == [0, 1, 2, 3, 5] and tied == 0


def test_interventions_no_ops_and_planted_effect(planted):
    stats, model, cohort, families = planted
    layer = interventions.prepare(stats, model, cohort, C=1.0)
    assert layer.raw_auroc > 0.95 and abs(layer.base_auroc - layer.raw_auroc) < 0.02
    assert interventions.ablate(layer, np.array([], int)) == 0.0
    assert abs(interventions.steer(layer, np.array([0]), np.array([1.0]), eps=0.0)) < 1e-5   # float32 noise only
    assert interventions.ablate(layer, np.array([0])) > 0.3                  # the probe relies on feature 0
    assert interventions.steer(layer, np.array([0]), np.array([1.0])) > 0    # toward soluble
    assert interventions.steer(layer, np.array([0]), np.array([-1.0])) < 0


def test_compare_ranks_the_planted_feature_above_the_null(planted):
    stats, model, cohort, families = planted
    table = selection.score_table(stats, cohort, families, ["size"])
    layer = interventions.prepare(stats, model, cohort, C=1.0)
    result = interventions.compare(layer, table, ["within_family", "family", "size"], n_features=1,
                                   n_draws=100, rng=np.random.default_rng(0)).set_index("selection")
    assert result.loc["within_family", "ablation_null_fraction_below"] >= 0.97
    assert result.loc["within_family", "steer_z"] > 2
    assert {"ablation_drop", "ablation_z", "steer_shift", "steer_z", "tied_at_cutoff"} <= set(result.columns)
    same = interventions.compare(layer, table, ["within_family"], n_features=1, n_draws=100,
                                 rng=np.random.default_rng(0))
    assert same.ablation_z[0] == result.loc["within_family", "ablation_z"]   # seeded, so repeatable


def test_raw_base_applies_the_same_change_to_raw_embeddings(planted):
    stats, model, cohort, _ = planted
    layer = interventions.prepare(stats, model, cohort, C=1.0, base="raw")
    assert layer.base is stats.pooled and layer.base_auroc == layer.raw_auroc
    with pytest.raises(ValueError):
        interventions.prepare(stats, model, cohort, base="nope")
