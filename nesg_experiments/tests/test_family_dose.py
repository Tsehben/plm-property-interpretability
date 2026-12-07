"""experiments.family_dose on the synthetic world of test_family_ablation (two detectors per family)."""

import json

import numpy as np
import pandas as pd
import pytest

from experiments import family_dose
from nesg import data, features, maps, paths, sae
from test_family_ablation import world


def test_n_rule_takes_the_largest_n_whose_controls_hold_and_ignores_solubility():
    args = family_dose.parse_args([])
    dose = pd.DataFrame({
        "n": [2, 10, 25, 50], "evaluated": [True, True, False, True],
        "family_ap_base": 0.8, "norm_removed": [0.02, 0.15, np.nan, 0.6],
        "family_ap_refit_random": [0.80, 0.78, np.nan, 0.50],          # control collapses at 50
        "global_family_ap_refit_random": [0.80, 0.79, np.nan, 0.79],
        "global_random_overlap": [0.0, 0.1, np.nan, 0.1],
        "ablated_auroc": [0.5, 0.9, np.nan, 0.1],                      # never consulted
        "family_ap_refit_random_count": 0.8, "global_family_ap_refit_random_count": 0.8,
        "global_random_overlap_count": [0.0, 0.1, np.nan, 0.3],
        "family_ap_refit_random_norm": [0.80, 0.78, np.nan, 0.50], "global_family_ap_refit_random_norm": 0.8,
        "global_random_overlap_norm": 0.1})
    n, readable, control, reason = family_dose.choose_n(dose, args)
    assert (n, readable, control) == (10, True, "norm") and "N=10" in reason
    dose.loc[1, "norm_removed"] = 0.05
    assert family_dose.choose_n(dose, args)[:3] == (10, False, "norm")
    dose["global_random_overlap_norm"] = 0.9
    assert family_dose.choose_n(dose, args)[2] == "magnitude" and "falls back" in family_dose.choose_n(dose, args)[3]
    dose["global_random_overlap"] = 0.9                                 # magnitude control is the family set itself
    n, _, control, reason = family_dose.choose_n(dose, args)
    assert (n, control) == (50, "count") and "count-matched" in reason
    dose["family_ap_refit_random_count"] = 0.1
    assert family_dose.choose_n(dose, args)[0] is None


def test_sweep_global_check_chosen_n_and_summary(monkeypatch, tmp_path, capsys):
    cohort, pfam, stats, model = world()
    monkeypatch.setattr(data, "load_development", lambda: cohort.copy())
    monkeypatch.setattr(data, "load_pfam", lambda kind: pfam.copy())
    monkeypatch.setattr(features, "layer_stats", lambda layer, sha256, **_: stats)
    monkeypatch.setattr(sae, "load", lambda layer: model)
    monkeypatch.setattr(maps, "MapStore", lambda revision=None: None)
    monkeypatch.setattr(paths, "RESULTS", tmp_path)

    family_dose.main(["--layers", "33", "--n", "1,2,10", "--n-draws", "5"])
    out = tmp_path / "family_dose" / "f1" / "layer33"
    dose = pd.read_csv(out / "dose.tsv", sep="\t").set_index("n")
    assert dose.evaluated.tolist() == [True, True, False] and dose.same_set_as_n[10] == 2   # two detectors per family
    two = dose.loc[2]
    assert two.global_features == 40 and two.family_ap_base > 0.95
    assert two.global_family_ap_refit < 0.3 and two.family_ap_refit_random > 0.9       # removal works, control keeps family
    # Here the 40 detectors are the 40 largest features, so a magnitude-matched global random set is mostly
    # the same features: the overlap column must say so, and the rule must refuse such an N.
    assert two.global_random_overlap > 0.5
    assert two.norm_removed > two.norm_removed_random * 0.5 and 0 < two.norm_removed < 1
    assert abs(two.pair_auroc_ablated_same_removal - two.pair_auroc_base_same_removal) < 0.05
    settings = json.loads((out / "run.json").read_text())["settings"]
    assert settings["chosen_n"] in (1, 2, None) and "largest N" in settings["n_reason"]
    assert settings["claim"] == family_dose.CLAIMS["f1"] and settings["report_control"] in (*family_dose.CONTROLS, None)
    assert {"family_ap_refit_random_count", "global_z_vs_null_count", "global_random_overlap_count",
            "family_ap_refit_random_norm", "global_z_vs_null_norm", "global_random_overlap_norm"} <= set(dose.columns)
    # norm matching: the random cut removes about as much as the family cut, unlike magnitude matching here
    assert abs(two.global_norm_removed_random_norm - two.global_norm_removed) < 0.1 * two.global_norm_removed + 0.02
    assert abs(two.norm_removed_random_norm - two.norm_removed) < 0.1 * two.norm_removed + 0.02
    assert two.global_random_overlap_count < two.global_random_overlap          # count-matched draws avoid the top bins
    assert (out / "dose_layer33.png").exists() and (out / "selection.tsv").exists()
    report = capsys.readouterr().out
    assert report.index("1. norm removed") < report.index("2. family AP") < report.index("3. within") < report.index("4. solubility")

    if settings["chosen_n"] is not None:
        args = family_dose.parse_args(["--layers", "33", "--n", "chosen:33"])
        assert args.n == (settings["chosen_n"],) and "layer 33" in args.n_source
        assert args.control == settings["report_control"]
    with pytest.raises(SystemExit):
        family_dose.parse_args(["--n", "chosen:24"])                                       # no sweep there

    (tmp_path / "pfam_probe").mkdir()
    pd.DataFrame({"layer": paths.LAYERS, "pfam_test_auroc": 0.99}).to_csv(tmp_path / "pfam_probe" / "summary.tsv", sep="\t", index=False)
    family_dose.main(["--layers", "33", "--n", "2", "--n-draws", "5"])                    # a fixed N, as for task 3
    assert json.loads((out / "run.json").read_text())["settings"]["report_n"] == 2
    family_dose.main(["--summarise"])
    by_layer = pd.read_csv(tmp_path / "family_dose" / "f1" / "by_layer.tsv", sep="\t")
    assert by_layer.layer.tolist() == [33] and by_layer.decodability_test_auroc[0] == 0.99
    # Norm-matched (the default) credits the detectors with removing family; the magnitude-matched control
    # is mostly the family set itself here, so it hides that, and its overlap column says so.
    assert by_layer.control[0] == "norm" and by_layer.global_removability[0] > 0.5
    assert by_layer.global_removability_magnitude[0] < 0.5 < by_layer.global_random_overlap_magnitude[0]
    assert (tmp_path / "family_dose" / "f1" / "removability_by_layer.png").exists()


def test_norm_matched_draws_remove_the_same_amount():
    from nesg import conditional, interventions
    cohort, pfam, stats, model = world()
    layer = interventions.prepare(stats, model, cohort)
    families = data.families_of(pfam, cohort.sha256)
    fmap = {f"F{f:02d}": np.array([2 * f, 2 * f + 1]) for f in range(20)}
    own = conditional.protein_features(fmap, families)
    pool = np.arange(stats.S.shape[1])
    rng = np.random.default_rng(0)
    drawn = conditional.draw_norm_matched(layer, own, pool, rng)
    for i in range(0, len(own), 37):
        target = np.linalg.norm(stats.S[i, own[i]] @ layer.w_dec[own[i]])
        got = np.linalg.norm(stats.S[i, drawn[i]] @ layer.w_dec[drawn[i]])
        assert got <= target * 1.05 + 1e-9                                   # no overshoot past the tolerance
        assert got >= target * 0.999 or len(drawn[i]) < int((stats.S[i] != 0).sum()) + 1
    union = np.unique(np.concatenate(list(fmap.values())))
    val = cohort.split.eq("validation").to_numpy()
    g = conditional.draw_norm_matched_global(layer, union, pool, rng, val)
    size = np.linalg.norm(layer.base[val], axis=1)
    share = lambda F: (np.linalg.norm(stats.S[val][:, F] @ layer.w_dec[F], axis=1) / size).mean()
    assert share(union) <= share(g) <= 1.05 * share(union) + 1e-6
