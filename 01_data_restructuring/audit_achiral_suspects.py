
from pathlib import Path
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw

HERE = Path(__file__).resolve().parent
CHIRSEP_PATH = HERE / "ChirSepDB"
out = CHIRSEP_PATH / "chirsep_outputs"
df = pd.read_csv(out / "ChirSepDB_cleaned.csv")

# Compare chromatographic behavior
print(pd.crosstab(
    df["achiral_candidate_flag"],
    df["resolved_heuristic"],
    normalize="index",
    margins=True
).round(3))

# Isolate potentially achiral compounds
a = df.loc[df["achiral_candidate_flag"] == True].copy()

# Save all candidates, ranked by retention difference
a = a.sort_values("normalized_ret_diff", ascending=False)
a.to_csv(out / "achiral_candidates_review.csv", index=False)

# Check whether suspicious compounds cluster by publication
print(
    a.groupby("DOI", dropna=False)
    .agg(
        n=("record_id", "size"),
        median_difference=("normalized_ret_diff", "median")
    )
    .sort_values("n", ascending=False)
    .head(20)
)

# Visual inspection: 24 examples with the largest differences
sample = a.head(24)
mols = [Chem.MolFromSmiles(s)
        for s in sample["SMILES_canonical"]]

labels = [
    f"{rid} | d={d:.3f}"
    for rid, d in zip(
        sample["record_id"],
        sample["normalized_ret_diff"]
    )
]

img = Draw.MolsToGridImage(
    mols,
    legends=labels,
    molsPerRow=4,
    subImgSize=(320, 260),
    returnPNG=False
)
img.save(out / "achiral_candidates_montage.png")
