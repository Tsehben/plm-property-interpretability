# Blinded InterProt feature interpretation results

Method: InterProt public ordinal-bin examples, masked feature IDs and NESG gaps during discovery and held-out prediction. Stratified, grouped holdout from selected examples. No ESM inference. Sparsely populated bins remain discovery-only. This is NOT a 30%-homology split or InterPLM continuous-activation validation.

## L20/F3246
- LLM hypothesis: High activation tracks the sequence context of conserved protein domains represented by E00–E02 and E03–E05, rather than a single short motif shared by all six. The specific prediction is that activation peaks will recur at corresponding positions within each family despite divergence of the terminal regions. Whether the two families present the same structural cue is open.
- Self-reported confidence: High for the within-family sequence similarities; moderate for an association with family or domain context in this set; low for any particular activating site, shared fold, or function.
- Heldout n=12; bins=0,1,2,3 (4/4); exact accuracy=1.000; balanced accuracy=1.000; majority baseline=0.250; Spearman=1.000
- NESG discovery gap=+0.379; validation gap=+0.245

## L16/F2446
- LLM hypothesis: The feature may respond to a local change in sequence composition, such as the transition from a mixed-composition region into a polar or charge-biased segment. This predicts activation near the transition, not necessarily at the most repetitive residue. Long sequences may score highly because they offer more opportunities for such a transition; the length association is better supported than the proposed local trigger.
- Self-reported confidence: {'length_association': 'High within this reference set; generalization is untested.', 'compositional_transition_interpretation': 'Low; the proposed peak locations have not been observed.'}
- Heldout n=12; bins=0,1,2,3 (4/4); exact accuracy=0.417; balanced accuracy=0.417; majority baseline=0.250; Spearman=0.629
- NESG discovery gap=-0.407; validation gap=-0.015

## L33/F1390
- LLM hypothesis: The most specific candidate is recognition of a RING-like zinc-finger sequence pattern in context. The relative spacing of Cys/His residues and an intervening Trp is more distinctive here than cysteine abundance alone. This hypothesis accounts for a recurring subset of high scores, not every top example; it predicts a local activation peak over the aligned segment even when the flanks differ. It does not establish metal binding or enzymatic activity.
- Self-reported confidence: Moderate that a RING-like motif recurs in the upper bins; low to moderate that it is the feature's principal trigger rather than a correlate of sequence context.
- Heldout n=12; bins=0,1,2,3 (4/4); exact accuracy=0.500; balanced accuracy=0.500; majority baseline=0.250; Spearman=0.607
- NESG discovery gap=-0.569; validation gap=-0.468

## L12/F3860
- LLM hypothesis: The feature favors a particular sequence context for a Rossmann-like dinucleotide-binding loop: an aliphatic stretch leading into GxGxxG near the start of a domain. This is compatible with a subset of flavin- or pyridine-nucleotide-associated enzyme folds. The loop is a better sequence-level annotation than any particular cofactor, reaction, or substrate.
- Self-reported confidence: {'high': 'The stated N-terminal sequence pattern is shared across the supplied top bin.', 'moderate': 'The pattern marks a Rossmann-like domain context relevant to the feature.', 'low': 'The feature distinguishes any specific cofactor or enzyme activity.'}
- Heldout n=12; bins=0,1,2,3 (4/4); exact accuracy=1.000; balanced accuracy=1.000; majority baseline=0.250; Spearman=1.000
- NESG discovery gap=-0.432; validation gap=-0.651

## L33/F2140
- LLM hypothesis: The feature may respond to extended arrays of short, recurring sequence elements in compositionally biased tails or inter-domain spacers. The best candidate signal is the local arrangement of the repeats and their spacers, rather than any one amino acid or the presence of repeats anywhere in a protein. Such segments are compatible with flexible linkers, but flexibility is not observed here.
- Self-reported confidence: Moderate for enrichment of repeat-and-spacer architectures in this set; low for the precise activating element or its biological role.
- Heldout n=12; bins=0,1,2,3 (4/4); exact accuracy=0.417; balanced accuracy=0.417; majority baseline=0.250; Spearman=0.667
- NESG discovery gap=+0.442; validation gap=+0.353

## L12/F3636
- LLM hypothesis: The feature may respond to a sustained local tract in which a small set of residues recurs in similar short combinations. The candidate signal is the tract, not the composition of the whole protein. Imperfect repeats could qualify; neither a fixed repeat period nor one particular residue appears necessary.
- Self-reported confidence: Moderate for an association with locally repetitive, compositionally biased sequence; lower for a preference for repeat order over composition, and low for any structural or functional interpretation.
- Heldout n=12; bins=0,1,2,3 (4/4); exact accuracy=0.833; balanced accuracy=0.833; majority baseline=0.250; Spearman=0.944
- NESG discovery gap=+0.371; validation gap=+0.313

## L33/F2539
- LLM hypothesis: The feature preferentially responds to local tracts of recurrent lysine in a restricted, charged sequence vocabulary. Interspersion with glutamate is a common version of this pattern, not an obligatory alternating motif. This interpretation concerns local residue density and spacing rather than whole-protein net charge: the E03/E04 tract is E-heavy, whereas the E05 cluster is strongly basic.
- Self-reported confidence: Moderate for an association with local K-rich charged tracts; low for a specific spacing rule, structural interpretation or mechanism.
- Heldout n=11; bins=0,1,2,3 (4/4); exact accuracy=0.636; balanced accuracy=0.667; majority baseline=0.273; Spearman=0.910
- NESG discovery gap=+0.724; validation gap=+0.676

## L33/F2274
- LLM hypothesis: The feature may favor local runs or clusters of bulky hydrophobic residues in an otherwise compositionally varied sequence. Membrane-like spans are one strong instance of that pattern, but shorter hydrophobic patches could account for activation in E02, E03 and E05. This interpretation predicts activation at particular subsequences rather than a common function for the proteins.
- Self-reported confidence: Moderate that hydrophobic clustering is a useful correlate in this set; low that it is the defining trigger or supports a specific biological annotation.
- Heldout n=8; bins=1,2,3 (3/4); exact accuracy=0.375; balanced accuracy=0.389; majority baseline=0.375; Spearman=0.848
- NESG discovery gap=-0.464; validation gap=-0.408

## L20/F3536
- LLM hypothesis: The feature preferentially responds to sequence context characteristic of a folded P-loop NTPase domain. The evidence favors an association across several kinds of nucleotide-binding proteins over recognition of one exact loop sequence, one nucleotide specificity, or one protein function. It does not yet identify which residues drive activation.
- Self-reported confidence: Moderate for an association with P-loop NTPase-like sequence in this set; low for localization to the loop or assignment to a particular biochemical activity.
- Heldout n=12; bins=0,1,2,3 (4/4); exact accuracy=0.583; balanced accuracy=0.583; majority baseline=0.250; Spearman=0.846
- NESG discovery gap=+0.413; validation gap=+0.344

## L24/F2087
- LLM hypothesis: The feature preferentially detects a local sequence context exemplified by the conserved EAIRL-containing core of the bin-3 family, rather than net positive charge. A candidate commonality with the bin-2 homeodomain-like blocks is the spacing of hydrophobic and charged residues within a short helical domain; this is a weaker inference than the association with the bin-3 family itself.
- Self-reported confidence: High for the repeated sequence architecture in the selected top examples; moderate for a family-associated signal; low for its precise location or a shared structural explanation across families.
- Heldout n=12; bins=0,1,2,3 (4/4); exact accuracy=1.000; balanced accuracy=1.000; majority baseline=0.250; Spearman=1.000
- NESG discovery gap=+0.364; validation gap=+0.202


**Limitations:** InterProt preselects reference sequences. Bin values are ordinal and not precise SAE magnitudes. The low-activation bin may be sparse or incompletely extracted. The current scraper does not reliably pair protein descriptions with every sequence or capture residue-level scores. Near-duplicate grouping is only a quick heuristic. Confirm biological hypotheses with independent annotations and model-derived activations before causal claims.