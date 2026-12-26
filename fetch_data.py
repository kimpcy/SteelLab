"""Fetch the experimental dataset through matminer (internet required)."""
from pathlib import Path
from matminer.datasets import load_dataset

if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    load_dataset("steel_strength").to_csv("data/steel_strength.csv", index=False)
