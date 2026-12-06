"""Create an hourly ETTh1 file from the official 15-minute ETT1_forward_fill.csv."""

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=str, default=".")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    repo = Path(args.repo).resolve()
    src = repo / "dataset" / "ETT1_forward_fill.csv"
    dst = repo / "dataset" / "ETTh1.csv"
    if dst.exists() and not args.force:
        print(f"exists: {dst}")
        return
    df = pd.read_csv(src)
    df = df.iloc[::4].reset_index(drop=True)
    df.to_csv(dst, index=False)
    print(f"wrote {dst}: {df.shape}, columns={list(df.columns)}")


if __name__ == "__main__":
    main()
