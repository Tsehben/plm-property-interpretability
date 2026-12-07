"""Family-feature selection, per-protein ablation and experiments.family_ablation.

Offline, on a small synthetic world in which the truth is known: every family
has two detector features, solubility is carried by other features, and the
pooled vector is exactly the SAE reconstruction. Removing a protein's own
family features must then remove family and leave solubility alone.
"""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from experiments import family_ablation
from nesg import conditional, data, family_features, features, interventions, maps, paths, sae

N_FEATURES, WIDTH, PER_FAMILY = 128, 64, 30


def world(n_families=20, shared=20, seed=0):
    """Cohort, memberships, statistics and SAE. Families numbered below `shared`
    have 20 training and 10 validation members; the rest are validation only."""
    rng = np.random.default_rng(seed)
    n = n_families * PER_FAMILY
    family = np.repeat(np.arange(n_families), PER_FAMILY)
    position = np.tile(np.arange(PER_FAMILY), n_families)
    cohort = pd.DataFrame({"sha256": [f"p{i:04d}" for i in range(n)],
                           "split": np.where((family < shared) & (position < 20), "train", "validation"),
                           "label": rng.integers(0, 2, n)})
    pfam = pd.DataFrame({"sha256": cohort.sha256, "pfam": [f"F{f:02d}" for f in family]})

    Lmax = (rng.random((n, N_FEATURES)) < 0.1) * rng.lognormal(0, 0.5, (n, N_FEATURES))
    Lmax[:, :2 * n_families] = 0
    for f in range(n_families):                                    # two detectors per family
        Lmax[family == f, 2 * f] = 3 + rng.random(PER_FAMILY)
        Lmax[family == f, 2 * f + 1] = 3 + rng.random(PER_FAMILY)
    solubility = slice(2 * n_families, 2 * n_families + 10)        # ten features that carry the label
    Lmax[:, solubility] = 1.5 * cohort.label.to_numpy()[:, None] + rng.random((n, 10))
    Lmax = Lmax.astype(np.float32)

    g = torch.Generator().manual_seed(seed)
    w_enc = torch.randn(WIDTH, N_FEATURES, generator=g) / WIDTH ** 0.5
    model = sae.SAE(33, w_enc, w_enc.T.clone(), torch.zeros(N_FEATURES), torch.zeros(WIDTH), k=8)
    stats = features.FeatureStats(33, cohort.sha256.to_numpy().astype(str), Lmax, Lmax, (Lmax > 0) * 0.1,
                                  np.ones(n, np.float32), np.zeros(n, np.float32), Lmax @ model.w_dec.numpy())
    return cohort, pfam, stats, model


@pytest.fixture(scope="module")
def planted():
    cohort, pfam, stats, model = world()
    families = data.families_of(pfam, cohort.sha256)
    return cohort, families, stats, interventions.prepare(stats, model, cohort)


# ------------------------------------------------------------ family_features
def test_f1_selection_finds_exactly_the_detectors(planted):
    cohort, families, stats, _ = planted
    train = np.flatnonzero(cohort.split == "train")
    table = family_features.f1_table(stats.Lmax[train], [families[i] for i in train])
    assert sorted(zip(table.feature, table.family)) == sorted((2 * f + k, f"F{f:02d}") for f in range(20) for k in (0, 1))
    fmap = family_features.family_map(table)
    covered = family_features.coverage(fmap, families, cohort.split.eq("validation").to_numpy())
    assert covered["ablatable_fraction"] == 1.0 and covered["features_per_protein_max"] == 2


# ---------------------------------------------------------------- conditional
def test_matched_draws_keep_the_count_and_the_magnitude_bin():
    rng = np.random.default_rng(0)
    pool = np.arange(100)
    bins = {b: pool[b * 25:(b + 1) * 25] for b in range(4)}
    own = [np.arange(20), np.array([], int), np.array([3, 30, 31, 99])]   # 20 features in one bin of 25
    for _ in range(20):
        for mine, drawn in zip(own, conditional.draw_matched(own, pool, rng, bins)):
            assert len(drawn) == len(np.unique(drawn)) == len(mine)
            assert np.array_equal(np.bincount(drawn // 25, minlength=4), np.bincount(mine // 25, minlength=4))
        for mine, drawn in zip(own, conditional.draw_matched(own, pool, rng)):
            assert len(drawn) == len(np.unique(drawn)) == len(mine)


def test_in_sample_family_check_saturates_and_the_held_out_one_does_not():
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(300, 400))                            # no family information at all
    families = [frozenset({f"F{i % 10}"}) for i in range(300)]
    everyone, first, second = np.ones(300, bool), np.arange(300) < 150, np.arange(300) >= 150
    assert conditional.pfam_ap(noise, families, everyone) > 0.95
    held_out = conditional.family_readout(noise, {"noise": noise}, families, first, second)
    assert held_out["families"] == 10 and held_out["noise"] < 0.3


def test_removing_own_family_features_removes_family_and_spares_solubility(planted):
    cohort, families, stats, layer = planted
    train, validation = ~layer.validation, layer.validation
    fmap = {f"F{f:02d}": np.array([2 * f, 2 * f + 1]) for f in range(20)}
    ablated = conditional.apply(layer, conditional.protein_features(fmap, families))
    readout = conditional.family_readout(layer.base, {"base": layer.base, "frozen": ablated}, families, train, validation)
    refit = conditional.family_readout(ablated, {"refit": ablated}, families, train, validation)
    assert readout["base"] > 0.95 and readout["frozen"] < 0.5 and refit["refit"] < 0.3
    row = conditional.run(layer, fmap, families, np.arange(N_FEATURES), n_draws=5, check_family=False)
    assert row["proteins_ablated"] == len(cohort) and abs(row["pair_drop"]) < 0.05
    assert layer.base_auroc > 0.9 and abs(row["drop"]) < 0.05


def test_dose_response_with_nothing_to_report_is_an_empty_table(planted):
    _, families, _, layer = planted
    table = conditional.dose_response(layer, {}, families, np.arange(N_FEATURES))
    assert table.empty and "drop_vs_null" in table.columns


# ----------------------------------------------------------------- experiment
def test_coverage_rule_widens_only_below_the_floor(planted):
    args = family_ablation.parse_args(["--n-perm", "5"])
    cohort, families, stats, _ = planted
    train, validation = cohort.split.eq("train").to_numpy(), cohort.split.eq("validation").to_numpy()
    fmaps, _, _, summary = family_ablation.select(args, stats, families, train, validation, np.random.default_rng(0))
    f1 = [r for r in summary if r["selection"] == "f1"]
    assert [(r["anchor_top"], r["used"]) for r in f1] == [(1, True)]          # full coverage: no widening
    assert f1[0]["control_pairs"] == 0 and len(fmaps["f1"]) == 20

    cohort, pfam, stats, _ = world(shared=8)                                  # 12 families exist only in validation
    families = data.families_of(pfam, cohort.sha256)
    train, validation = cohort.split.eq("train").to_numpy(), cohort.split.eq("validation").to_numpy()
    _, _, _, summary = family_ablation.select(args, stats, families, train, validation, np.random.default_rng(0))
    f1 = [r for r in summary if r["selection"] == "f1"]
    assert [(r["anchor_top"], r["used"]) for r in f1] == [(1, False), (10, True)]
    assert f1[0]["coverage_ceiling"] == pytest.approx(80 / 440) == f1[1]["validation_ablatable_fraction"]


def test_experiment_runs_end_to_end(monkeypatch, tmp_path, capsys):
    cohort, pfam, stats, model = world()
    monkeypatch.setattr(data, "load_development", lambda: cohort.copy())
    monkeypatch.setattr(data, "load_pfam", lambda kind: pfam.copy())
    monkeypatch.setattr(features, "layer_stats", lambda layer, sha256, **_: stats)
    monkeypatch.setattr(sae, "load", lambda layer: model)
    monkeypatch.setattr(maps, "MapStore", lambda revision=None: None)
    monkeypatch.setattr(paths, "RESULTS", tmp_path)
    family_ablation.main(["--layers", "33", "--n-draws", "5", "--dose-draws", "3", "--n-perm", "5"])

    out = tmp_path / "family_ablation"
    assert {p.name for p in out.iterdir()} >= {"selection.tsv", "ablation.tsv", "dose_response.tsv", "run.json",
                                               "selected_f1_layer33.tsv", "selected_contrast_layer33.tsv",
                                               "family_ablation_layer33.png"}
    f1 = pd.read_csv(out / "ablation.tsv", sep="\t").set_index("selection").loc["f1"]
    assert f1.family_ap_base > 0.95 and f1.family_ap_refit < 0.3            # family was removed
    assert f1.n_pairs_same_removal == f1.n_pairs and abs(f1.pair_drop_same_removal) < 0.05
    settings = json.loads((out / "run.json").read_text())["settings"]
    assert settings["coverage_floor"] == 0.5 and settings["selection_split"] == "train"
    assert "anchor_top=1 is used" in capsys.readouterr().out


def test_selectivity_check_runs_and_finds_clean_detectors(monkeypatch, tmp_path, capsys):
    from experiments import selectivity_check
    cohort, pfam, stats, model = world()
    monkeypatch.setattr(data, "load_development", lambda: cohort.copy())
    monkeypatch.setattr(data, "load_pfam", lambda kind: pfam.copy())
    monkeypatch.setattr(features, "layer_stats", lambda layer, sha256, **_: stats)
    monkeypatch.setattr(sae, "load", lambda layer: model)
    monkeypatch.setattr(maps, "MapStore", lambda revision=None: None)
    monkeypatch.setattr(paths, "RESULTS", tmp_path)
    selectivity_check.main(["--layers", "33", "--n-perm", "5"])
    lk = pd.read_csv(tmp_path / "selectivity" / "leakage_f1_layer33.tsv", sep="\t")
    assert len(lk) == 40 and lk.fire_frac_out.max() == 0 and lk.waste.max() == 0     # planted detectors are silent outside
    cp = pd.read_csv(tmp_path / "selectivity" / "compare_f1_layer33.tsv", sep="\t").set_index("design")
    assert cp.loc["conditional", "norm_removed_median"] == pytest.approx(cp.loc["global", "norm_removed_median"])
    assert (tmp_path / "selectivity" / "run.json").exists()
