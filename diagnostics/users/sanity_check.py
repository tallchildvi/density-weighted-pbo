from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from users import LikedArtistsUser


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sanity check for LikedArtistsUser on a cleaned catalog." 
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data",
        help="Directory containing the metadata parquet and embeddings npy files.",
    )
    parser.add_argument(
        "--metadata",
        type=str,
        default="catalog_metadata_clean.parquet",
        help="Metadata parquet filename inside --data-dir.",
    )
    parser.add_argument(
        "--embeddings",
        type=str,
        default="embeddings_8d_clean.npy",
        help="Embeddings .npy filename inside --data-dir.",
    )
    parser.add_argument(
        "--artists",
        type=str,
        nargs="+",
        required=True,
        help="One or more primary artist names (case-insensitive match on artist_0).",
    )
    parser.add_argument("--gamma", type=float, default=4.0)
    parser.add_argument("--noise-std", type=float, default=0.1)
    parser.add_argument("--top-k", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    meta_path = args.data_dir / args.metadata
    emb_path = args.data_dir / args.embeddings

    if not meta_path.exists() or not emb_path.exists():
        raise FileNotFoundError(
            f"Expected data files not found:\n  {meta_path}\n  {emb_path}\n"
            "Place your cleaned catalog files in the gitignored data/ directory "
            "or pass --data-dir."
        )

    meta = pd.read_parquet(meta_path)
    embeddings = np.load(emb_path, allow_pickle=False)
    if len(embeddings) != len(meta):
        raise ValueError(
            f"Row mismatch: embeddings={len(embeddings)}, metadata={len(meta)}"
        )

    artists_norm = meta["artist_0"].fillna("").astype(str).str.strip().str.lower()
    fav_norm = {name.strip().lower() for name in args.artists}
    liked_mask = artists_norm.isin(fav_norm).to_numpy()
    liked_indices = np.flatnonzero(liked_mask)

    matched_artists = int(artists_norm[liked_mask].nunique())
    print(f"Found {len(liked_indices)} tracks across {matched_artists} matched artists.")
    if liked_indices.size == 0:
        raise ValueError(f"No tracks matched --artists: {args.artists}")

    user = LikedArtistsUser(
        embeddings,
        liked_indices,
        gamma=args.gamma,
        noise_std=args.noise_std,
    )
    print("User config:", user.describe())

    all_scores = user.utility(np.arange(len(meta)))
    qs = np.quantile(all_scores, [0.0, 0.25, 0.50, 0.75, 0.95, 0.99, 1.0])
    print("Score quantiles [0, 25, 50, 75, 95, 99, 100%]:", np.round(qs, 4))

    # Show top-K new tracks (excluding tracks already in L) — local check only.
    non_liked_idx = np.flatnonzero(~liked_mask)
    k = min(args.top_k, len(non_liked_idx))
    top_order = np.argsort(all_scores[non_liked_idx])[::-1][:k]
    top_idx = non_liked_idx[top_order]

    preview_cols = [
        col
        for col in ["track_name", "artist_0", "genre_0", "energy", "acousticness"]
        if col in meta.columns
    ]
    preview = meta.iloc[top_idx][preview_cols].copy()
    preview["utility"] = np.round(all_scores[top_idx], 4)
    print(f"\nTop-{k} new tracks:")
    print(preview.to_string(index=False))


if __name__ == "__main__":
    main()