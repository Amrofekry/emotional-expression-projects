"""Tables: which clip shows what, who is in it, and which split it belongs to."""
from pathlib import Path

import numpy as np
import pandas as pd

EMOTIONS = ["anger", "disgust", "fear", "happy", "neutral", "sad"]
CODE = {"ANG": 0, "DIS": 1, "FEA": 2, "HAP": 3, "NEU": 4, "SAD": 5}
VOTE = {"A": 0, "D": 1, "F": 2, "H": 3, "N": 4, "S": 5}
# Listed as damaged in the CREMA-D README
DAMAGED = {"1076_MTI_NEU_XX", "1076_MTI_SAD_XX", "1064_TIE_SAD_XX", "1064_IEO_DIS_MD"}


def read_clips(raw):
    """One row per usable clip, with actor details and the face-only votes of human raters."""
    raw = Path(raw)
    rows = []
    for f in sorted((raw / "video").glob("*.flv")):
        actor, sentence, emotion, level = f.stem.split("_")
        if f.stem not in DAMAGED:
            rows.append((f.stem, int(actor), sentence, CODE[emotion], level))
    df = pd.DataFrame(rows, columns=["clip", "actor", "sentence", "label", "level"])
    people = pd.read_csv(raw / "repo/VideoDemographics.csv").rename(columns=str.lower)
    df = df.merge(people, left_on="actor", right_on="actorid", how="left", validate="m:1").drop(columns="actorid")

    votes = pd.read_csv(raw / "repo/finishedResponses.csv", low_memory=False)
    votes = votes[votes["queryType"] == 2]  # 2 = face shown without sound
    votes = votes.assign(vote=votes["respEmo"].astype(str).str[0].map(VOTE)).dropna(subset=["vote"])
    table = votes.groupby(["clipName", "vote"]).size().unstack(fill_value=0).reindex(columns=range(6), fill_value=0)
    table.columns = [f"votes_{e}" for e in EMOTIONS]
    return df.merge(table, left_on="clip", right_index=True, how="left")


def split_actors(df, n_val=14, n_test=18, seed=2027):
    """Assign whole actors to train, val or test, keeping the shares of sex and race similar."""
    actors = df.drop_duplicates("actor").sort_values("actor")
    race = actors["race"].where(actors["race"].isin(["Caucasian", "African American"]), "other")
    group = (actors["sex"].astype(str) + "/" + race).to_numpy()
    rng, names = np.random.default_rng(seed), {a: "train" for a in actors["actor"]}
    left = {g: list(rng.permutation(actors["actor"][group == g].to_numpy())) for g in sorted(set(group))}
    for part, wanted in (("test", n_test), ("val", n_val)):
        share = {g: wanted * (group == g).sum() / len(group) for g in left}
        take = {g: int(share[g]) for g in left}
        for g in sorted(left, key=lambda g: take[g] - share[g])[: wanted - sum(take.values())]:
            take[g] += 1  # the groups with the largest remainders get the places that are left
        for g, k in take.items():
            for _ in range(k):
                names[left[g].pop()] = part
    return df["actor"].map(names)
