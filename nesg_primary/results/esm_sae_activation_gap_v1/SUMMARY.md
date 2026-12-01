# NESG ESM/SAE differential activation discovery

- Frozen NESG development only: 2361 training and 691 validation proteins.
- Signed gap = mean soluble − mean insoluble; equal weight per protein; primary ranking = absolute raw training gap.
- ESM: 33 residual-stream layers × 1,280 dimensions. SAE: nine InterProt layers × 4,096 features.
- No gradients, test access, representation normalization for ranking, fitting, or interventions.
- Private HF source revision: `52f597b21344bbcc37d9b61b054b11ca78c1bfa2`.
- InterProt weights revision: `3ded2e51641df84d6b89f25430874e3a8eb42c24`.

## Top 10 raw ESM coordinates (train selection)

|   layer |   esm_dim |      gap |   validation_gap |
|--------:|----------:|---------:|-----------------:|
|      32 |       234 |  7.59785 |          4.89752 |
|      31 |       234 |  4.76199 |          2.61926 |
|      30 |       234 |  3.43951 |          1.08962 |
|      29 |       234 |  2.57659 |          0.61109 |
|      17 |      1160 | -2.47485 |         -0.919   |
|      17 |       234 |  2.379   |          0.91294 |
|      18 |      1160 | -2.37187 |         -0.98245 |
|      20 |       234 |  2.30932 |          0.66613 |
|      18 |       234 |  2.30729 |          0.99053 |
|      16 |       234 |  2.30203 |          0.75699 |

## Top 10 SAE features (train selection)

|   layer |   feature_id |      gap |   validation_gap |
|--------:|-------------:|---------:|-----------------:|
|      33 |         2539 |  0.72439 |          0.67556 |
|      33 |         1390 | -0.56913 |         -0.46753 |
|      33 |         2274 | -0.46392 |         -0.40764 |
|      33 |         2140 |  0.44179 |          0.35257 |
|      12 |         3860 | -0.43202 |         -0.65132 |
|      20 |         3536 |  0.41315 |          0.34411 |
|      16 |         2446 | -0.4075  |         -0.0152  |
|      20 |         3246 |  0.37897 |          0.24549 |
|      12 |         3636 |  0.37146 |          0.31319 |
|      24 |         2087 |  0.36382 |          0.20202 |

## Interpretation

- ESM residual-stream coordinates are not MLP neurons and may mix multiple features.
- SAE links are decoder-weighted *candidate contributions in normalized representation space*, not unique correspondences.
- High differential activation is correlational. Protein family and experimental outcomes may be confounded.
- Inspect feature semantics in https://interprot.com and later test selectivity with controlled interventions.
