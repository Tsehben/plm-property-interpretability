"""NESG / ESM-2 solubility interpretability: the library behind `nesg_experiments`.

    paths          every file location and external pin
    data           development cohort, Pfam memberships, pooled embeddings, test cohort
    probes         the linear solubility probe
    metrics        AUROC, within-family pairs, group bootstrap
    plotting       figure style and saving
    runs           run.json provenance records
    auth           the Hugging Face token (from the environment)
    legacy         the single bridge to the frozen pipeline loaders

    maps           per-residue activation maps on Hugging Face
    sae            InterProt sparse autoencoders
    features       per-protein SAE feature statistics (cached)
    selection      per-feature score tables (the feature leaderboard)
    interventions  ablation, steering and the random-feature null
    family_features  which SAE features carry a Pfam family: InterProt's F1
                     test and a contrastive alternative
    conditional      per-protein ablation of a protein's own family features

Modules are imported on demand, e.g. `from nesg import data, metrics`; the SAE
modules need torch, the others do not.
"""

__version__ = "0.1.0"
