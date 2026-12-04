# chiralNN — data preparation and conformer pipeline

Two scripts, run in order. Both are non-destructive: they read from `--data-dir`
and write only to `--out-dir`. No input CSV is ever modified.

## Layout assumed

```
literature_databases/
  chiralNN/                      <- these scripts
    outputs/                     <- everything written here
  lit_databases_outputs/
    ml_ready/
      ml_A_resolved_heuristic_experiments.csv
      ml_A_labels_and_split_groups.csv
      eluent_solvent_properties_verified.csv
```

Put `eluent_solvent_properties_verified.csv` next to the two ml_A files, or
pass `--solvents` with its path.

## 1. Prepare data and splits

```
python 01_prepare_data_and_splits.py ^
    --data-dir "../lit_databases_outputs/ml_ready" ^
    --out-dir  "./outputs"
```

Runtime about 1 minute. Writes:

| file | what |
| --- | --- |
| `dataset_clean.parquet` | every surviving row with y, z, features, set flags, fold |
| `csp_descriptors_by_column.csv` | all 26 column codes, their chemistry_group and descriptors |
| `csp_descriptors_by_key.csv` | one row per csp_key — the 10 model inputs |
| `eluent_pair_scores.csv` | PCA scores per solvent pair |
| `eluent_pca_loadings.csv` | loadings and explained variance |
| `setC_structures.csv` | unique structures for script 02 |
| `splits_manifest.json` | config, input hashes, counts, **split lock hash** |
| `01_report.txt` | the console log |

Record the `SPLIT LOCK` hash. Any later run that changes it has changed the split.

## 2. Conformers and signed volumes

Parity gate first — it should pass before you spend hours on the full job:

```
python 02_generate_conformers.py --in-dir ./outputs --self-test 40
```

Then the full run:

```
python 02_generate_conformers.py --in-dir ./outputs --out-dir ./outputs/conformers --workers 22
```

Measured: 3,000 structures in 1,082 s on 16 workers (2.8 structures/s), so all
38,447 Set C structures take about **3.9 h on 16 cores or 2.8 h on 22**.
Sharded and resumable — re-running skips completed shards, so it is safe to
interrupt and restart.

To cut it roughly in half: `--n-confs 5 --mmff-iters 200`.

### GFN2-xTB tier

Only the atropisomer-flagged structures are refined, and only if you pass a
command. From Windows with xtb installed in WSL:

```
python 02_generate_conformers.py --in-dir ./outputs --xtb-cmd "wsl xtb" --workers 22
```

Leave `--xtb-cmd` empty to run MMFF only. The run still completes; the axial
geometries are just less accurate.

### Outputs

`chiral_centers.parquet` — one row per stereocentre:
`structure_id, center_rank, center_type, atom_idx, cip, element, coordination,
nbrs, chi_mean, chi_hat, chi_abs, chi_sd_over_confs, sign_determinate,
sign_flips_across_confs`.

`chi_hat` is what feeds the pseudoscalar channel: the sign for point centres,
the normalised value for axes. `atom_idx` indexes the molecule **after
`Chem.AddHs`** on `SMILES_canonical`, which is how the GNN must build its graph
for the per-centre embeddings to line up.

## Repairing a run made with schema 1.0.0

Version 1.0.0 perceived stereocentres **after** embedding. `MMFFGetMoleculeProperties`
kekulises the molecule in place, which clears the aromatic flags the biaryl axis
test depends on, so about a quarter of all axes were silently lost. Point centres
were unaffected. Version 1.1.0 perceives before embedding.

You do not have to redo the whole run. Only atropisomer-flagged structures were
affected, and there are 2,390 of them:

```
python 02_generate_conformers.py --in-dir ./outputs ^
    --out-dir ./outputs/conformers_fix ^
    --only-flagged --merge-with ./outputs/conformers ^
    --workers 22 --xtb-cmd "wsl xtb"
```

`--merge-with` carries forward every row of the previous run for structures it
does not reprocess, and replaces the rows for those it does. The merged
`chiral_centers.parquet` and `conformer_meta.parquet` land in the new directory;
the old one is left untouched. Expect 20 to 30 minutes, most of it xTB.

Afterwards the axial centre count should rise from 2,055 to about 2,647, and
`no_usable_centre` should fall from 1,012 to 579.

## 3. Featurise

```
python 03_featurise.py --in-dir ./outputs --conformers ./outputs/conformers_fix --self-test
python 03_featurise.py --in-dir ./outputs --conformers ./outputs/conformers_fix
```

Run the self-test first. It checks the two things the architecture rests on:
that a molecule and its mirror image featurise to byte-identical graphs (if not,
the backbone can see chirality and the parity argument is void), and that a
centre's atom index from the AddHs molecule indexes the heavy-atom graph.

The main run takes about 90 seconds and writes `features/graphs.npz`,
`features/structure_index.csv` and `features/features_manifest.json`.

Atom features carry no chiral tag of any kind. E/Z bond stereo is kept, because
a C=C geometric isomer is not a mirror image of its partner and so is
reflection-even; only tetrahedral and axial chirality are reflection-odd, and
they enter solely through the pseudoscalar channel. Any centre whose chi sign is
unstable across conformers is masked to zero here.

## 4. Train

Parity gate first. It negates every chi and asserts mu and sigma are unchanged,
then checks the channel is actually live:

```
python 04_train.py --self-test
```

Then the real run:

```
python 04_train.py --all-folds
python 04_train.py --all-folds --no-chiral --out-dir ./outputs/train_nochiral
```

The second is the ablation that matters most: if a model with no chirality
information gets most of the way there, separation magnitude in this corpus is
mostly achiral retention behaviour, and that result matters more than the
architecture.

Every metric is reported against its measured ceiling: Spearman against 0.861,
RMSE against the 0.106 noise floor, accuracy against 94.85% and the majority
baseline. **A Spearman materially above 0.861 is a leak alarm, not a result** --
the script warns.

Calibration is cross-fitted: for each fold the isotonic map is fitted on the
other folds' out-of-fold predictions. Fitting and reporting on halves of the
same fold would reuse the same rows for both.

Outputs land in `outputs/train/`: `model_fold*.pt`, `predictions.parquet`
(y, z, mu, sigma, p_raw, p_cal per row), `train_manifest.json` and
`04_report.txt`.

## 5 and 6. Ladder, held-out sets, and error bars

```
python 05_baselines_and_holdout.py --rescore --stratify
python 05_baselines_and_holdout.py --baselines --holdout

python 04_train.py --all-folds --seed 2 --out-dir ./outputs/train_s2
python 04_train.py --all-folds --seed 3 --out-dir ./outputs/train_s3
python 04_train.py --all-folds --no-chiral --seed 2 --out-dir ./outputs/train_nochiral_s2
python 04_train.py --all-folds --no-chiral --seed 3 --out-dir ./outputs/train_nochiral_s3

python 06_aggregate_seeds.py ^
    --chiral   ./outputs/train ./outputs/train_s2 ./outputs/train_s3 ^
    --ablation ./outputs/train_nochiral ./outputs/train_nochiral_s2 ^
               ./outputs/train_nochiral_s3 ^
    --ladder   ./outputs/ladder/ladder_manifest.json
```

Script 06 splits the variance into a fold part (which rows were held out) and a
seed part (which initialisation). Only the seed part is the model's own noise,
and only that belongs in an error bar on "this architecture". The chiral
comparison is paired on (seed, fold), which removes the fold part entirely and
is much more sensitive than comparing pooled numbers.

It also checks whether the model's CI clears the best non-neural rung. If it
overlaps, the architecture is not demonstrably better than a fingerprint and a
boosted tree, and the paper should say so.

## Why axial chi is computed from the dominant well

A biaryl axis has two energy wells, and those two wells **are** the two
atropisomers. No SMILES in this corpus records which one a row is, so ETKDG
samples both -- in testing, 100% of axial centres show a sign flip across
conformers. That is normal, not pathological.

Two consequences, both handled:

Script 02 does not take a signed Boltzmann average over such an ensemble,
because it cancels between the wells and the magnitude it returns reflects how
the sampling happened to split. It takes the dominant well's sign with a
Boltzmann mean of |chi|. On 400 atropisomers that moved the median |chi| from
0.372 to 0.988 and rescued 79 of 441 centres that cancellation had crushed
below 0.1 -- near-perpendicular biaryls that looked almost planar.

Script 03 masks sign-unstable **point** centres only. For a point centre ETKDG
enforces the assigned configuration, so a flip means a pyramidal N, P or S
inverting under MMFF and the centre is not trustworthy. Masking axial centres
on the same rule would delete the entire atropisomer channel.

The per-structure axial sign remains arbitrary, but it is now *consistent*
within a structure, which is the global flip that the quadratic form vv^T
annihilates.

## Two things worth knowing

**Pyramidal stereocentres.** Phosphorus(III) and sulfoxide centres have three
substituents and a lone pair. They are handled with the volume about the centre
itself rather than about a fourth substituent. A 4-neighbour-only rule silently
drops every phosphine and sulfoxide, which in an asymmetric-catalysis corpus is
a chemically important class.

**The 579 structures with no centre at all.** These sit in Set C with the class
`all_detected_chiral_elements_specified` and an empty CIP field, i.e. vacuously
"all specified" because there are none. They are not achiral: they separate at
61% against 53.5% for Set C overall. Screening them finds anilide and
aryl-carbonyl axes in a third, and nothing recognisable in half, which points at
planar and helical chirality and non-biaryl atropisomerism. Neither RDKit's
tetrahedral perception nor the dataset's biaryl flag covers those. They are 1.5%
of Set C rows and the chiral channel is masked for them.

**Axial signs.** No SMILES in this corpus carries an axial configuration, so an
axis's sign comes from whichever well the embedding fell into. In Set C no
atropisomer-flagged structure also carries an assigned point centre, so that
arbitrary sign is a *global* flip of p, which the quadratic form annihilates —
`--axial-sign auto` detects this and keeps the sign. Should that overlap ever
become non-zero, auto switches to masking, because then the relative sign
between the axis and the point centres would be corrupted.
