"""Leaderboard file format: image, superclass_index, subclass_index (one row per test image)."""
import pandas as pd

COLUMNS = ["image", "superclass_index", "subclass_index"]


def check_submission(df, novel_super, novel_sub, expected_rows=None, expected_images=None):
    """Return a list of problems with a leaderboard file (empty list = ready to upload).

    Known superclasses are 0..novel_super-1 and known subclasses 0..novel_sub-1; the novel labels are
    novel_super and novel_sub. A row that predicts the novel superclass must also predict the novel
    subclass (an image that is not a bird, dog or reptile cannot belong to a known subclass)."""
    problems = []
    if list(df.columns) != COLUMNS:
        return [f"columns are {list(df.columns)}, expected exactly {COLUMNS}"]
    if expected_rows is not None and len(df) != expected_rows:
        problems.append(f"{len(df)} rows, expected {expected_rows}")
    if df["image"].duplicated().any():
        problems.append(f"{int(df['image'].duplicated().sum())} duplicated image names")
    if expected_images is not None:
        have, want = set(df["image"].astype(str)), set(map(str, expected_images))
        if have != want:
            problems.append(f"{len(want - have)} test images have no row and {len(have - want)} rows "
                            f"are not test images")
    for col, hi in (("superclass_index", novel_super), ("subclass_index", novel_sub)):
        v = pd.to_numeric(df[col], errors="coerce")
        if v.isna().any() or (v != v.round()).any():
            problems.append(f"{col} has non-integer values")
        elif ((v < 0) | (v > hi)).any():
            problems.append(f"{col} has values outside 0..{hi}")
    if not problems:
        bad = (df["superclass_index"] == novel_super) & (df["subclass_index"] != novel_sub)
        if bad.any():
            problems.append(f"{int(bad.sum())} rows predict the novel superclass ({novel_super}) with a "
                            f"known subclass; they should use subclass {novel_sub}")
    return problems
