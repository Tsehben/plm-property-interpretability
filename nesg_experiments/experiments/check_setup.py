"""Preflight: is everything an experiment needs in place? Takes a few seconds.

    python -m experiments.check_setup             (from nesg_experiments/)
    python -m experiments.check_setup --offline   skip the Hugging Face checks

Checks the frozen inputs (with the pipeline's own hash validation), then, unless
--offline, that the token can read one activation map from the private dataset
and that the InterProt SAE downloads. Never prints the token. Exits non-zero if
anything fails, so a job script can stop before doing real work.
"""

from __future__ import annotations

import argparse
import sys

from nesg import auth, data, paths


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--offline", action="store_true", help="skip the Hugging Face checks")
    args = parser.parse_args(argv)
    failures = []

    print("project root:", paths.PROJECT_ROOT)
    print("cache folder:", paths.CACHE)
    if not paths.check():
        failures.append("inputs missing (see MISS above); rsync nesg_primary/ to the cluster")
    else:
        dev = data.load_development()   # runs the frozen pipeline's SHA-256 checks
        print(f"  ok   development cohort validated: {len(dev)} proteins")
        for which in ("development", "test"):
            print(f"  ok   {which} embeddings {data.load_embeddings(which).values.shape}")

    if not args.offline:
        import torch

        print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
        try:
            auth.hf_token()
            print("  ok   Hugging Face token found in the environment")
        except RuntimeError as error:
            failures.append(str(error))
        else:
            from nesg import maps, sae

            protein = data.load_development().sha256.iloc[0]
            for revision in (paths.HF_DATASET_REVISION, "main"):
                try:
                    x = maps.MapStore(revision=revision, index_path=paths.CACHE / "preflight_index.json").read_layer(protein, 33)
                    print(f"  ok   private dataset readable at revision {revision[:12]}: one map layer {x.shape}")
                    if revision != paths.HF_DATASET_REVISION:
                        print("       NOTE: the pinned revision failed; run experiments with --map-revision main")
                    break
                except RuntimeError as error:
                    print(f"  FAIL private dataset at revision {revision[:12]}: {error}")
            else:
                failures.append(f"the token cannot read {paths.HF_DATASET} (HTTP 401/403 = no access to that dataset)")
            try:
                model = sae.load(33)
                print(f"  ok   InterProt SAE layer 33: {model.n_features} features")
            except Exception as error:  # report the type only; messages can contain URLs
                failures.append(f"could not download the InterProt SAE ({type(error).__name__})")

    if failures:
        print("\nNOT READY:")
        for failure in failures:
            print("  -", failure)
        sys.exit(1)
    print("\nREADY")


if __name__ == "__main__":
    main()
