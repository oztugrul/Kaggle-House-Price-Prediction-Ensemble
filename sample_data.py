"""Generate fictional records for testing the workflow without downloading competition records."""
from pathlib import Path
import numpy as np
import pandas as pd


def generate():
    rng = np.random.default_rng(42)
    n = 400
    year = rng.integers(1920, 2008, n)
    grade = rng.integers(2, 10, n)
    first = rng.integers(600, 2200, n)
    second = rng.integers(300, 1100, n) * rng.integers(0, 2, n)
    garage = rng.integers(0, 4, n)
    area = rng.choice(["North", "West", "Central", "East"], n)
    df = pd.DataFrame({
        "Id": np.arange(1, n + 1), "Neighborhood": area, "OverallQual": grade,
        "OverallCond": rng.integers(3, 10, n), "YearBuilt": year,
        "YearRemodAdd": np.maximum(year, rng.integers(1920, 2009, n)),
        "YrSold": rng.integers(2009, 2012, n), "MoSold": rng.integers(1, 13, n),
        "1stFlrSF": first, "2ndFlrSF": second, "GrLivArea": first + second,
        "TotalBsmtSF": (first * rng.uniform(0, 1, n)).astype(int),
        "GarageCars": garage, "GarageArea": garage * 240,
        "GarageYrBlt": np.where(garage, year, np.nan),
        "LotFrontage": rng.integers(38, 140, n), "FullBath": rng.integers(1, 4, n),
        "HalfBath": rng.integers(0, 2, n), "KitchenQual": rng.choice(["TA","Gd","Fa"], n),
        "SaleType": rng.choice(["New", "WD"], n), "CentralAir": rng.choice(["Y","N"], n),
        "Fireplaces": rng.integers(0, 3, n), "OpenPorchSF": rng.integers(0, 201, n),
    })
    df.loc[::7, "LotFrontage"] = np.nan
    price = (5000 + 13000*grade + 50*(first+second) + 700*(year-1920)
             + 8000*garage + 20000*(area=="West")) * rng.lognormal(0, .10, n)
    folder = Path(__file__).parent / "data" / "demo"
    folder.mkdir(parents=True, exist_ok=True)
    df.iloc[:320].assign(SalePrice=price[:320].round()).to_csv(folder/"train.csv", index=False)
    df.iloc[320:].to_csv(folder/"test.csv", index=False)


if __name__ == "__main__":
    generate()
