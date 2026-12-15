"""Housing features for sale price estimation."""
import pandas as pd
import numpy as np


def _safe_col(df, col, default=0):
    if col in df.columns:
        return df[col]
    return pd.Series(default, index=df.index)


def remove_house_price_outliers(X, y):
    """Filter unusually large, low-priced homes from labeled training data."""
    X = X.copy()
    y = pd.Series(y).copy()

    if "GrLivArea" in X.columns:
        mask = ~((X["GrLivArea"] > 4000) & (y < 300000))
        X = X.loc[mask].reset_index(drop=True)
        y = y.loc[mask].reset_index(drop=True)

    return X, y


def fill_house_domain_missing(train_df, test_df):
    """Use training medians and modes to fill unknown values and flag absent amenities."""
    train_df = train_df.copy()
    test_df = test_df.copy()

    none_cols = [
        "PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu",
        "GarageType", "GarageFinish", "GarageQual", "GarageCond",
        "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
        "MasVnrType"
    ]

    zero_cols = [
        "GarageYrBlt", "GarageArea", "GarageCars",
        "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",
        "BsmtFullBath", "BsmtHalfBath", "MasVnrArea"
    ]

    for df in [train_df, test_df]:
        for c in none_cols:
            if c in df.columns:
                df[c] = df[c].fillna("None")

        for c in zero_cols:
            if c in df.columns:
                df[c] = df[c].fillna(0)

    if "LotFrontage" in train_df.columns and "Neighborhood" in train_df.columns:
        med_map = train_df.groupby("Neighborhood")["LotFrontage"].median()
        global_med = train_df["LotFrontage"].median()

        train_df["LotFrontage"] = train_df["LotFrontage"].fillna(train_df["Neighborhood"].map(med_map))
        test_df["LotFrontage"] = test_df["LotFrontage"].fillna(test_df["Neighborhood"].map(med_map))

        train_df["LotFrontage"] = train_df["LotFrontage"].fillna(global_med)
        test_df["LotFrontage"] = test_df["LotFrontage"].fillna(global_med)

    mode_cols = [
        "MSZoning", "Electrical", "KitchenQual", "Exterior1st",
        "Exterior2nd", "SaleType", "Functional", "Utilities"
    ]

    for c in mode_cols:
        if c in train_df.columns:
            mode_val = train_df[c].mode(dropna=True)
            mode_val = mode_val.iloc[0] if len(mode_val) else "None"
            train_df[c] = train_df[c].fillna(mode_val)
            if c in test_df.columns:
                test_df[c] = test_df[c].fillna(mode_val)

    return train_df, test_df


def encode_house_ordinals(train_df, test_df):
    """Map ordered quality ratings to numeric scores for both input tables."""
    train_df = train_df.copy()
    test_df = test_df.copy()

    qual_map = {
        "Ex": 5,
        "Gd": 4,
        "TA": 3,
        "Fa": 2,
        "Po": 1,
        "None": 0,
        np.nan: 0,
    }

    qual_cols = [
        "ExterQual", "ExterCond", "BsmtQual", "BsmtCond",
        "HeatingQC", "KitchenQual", "FireplaceQu",
        "GarageQual", "GarageCond", "PoolQC"
    ]

    bsmt_exposure_map = {"Gd": 4, "Av": 3, "Mn": 2, "No": 1, "None": 0, np.nan: 0}
    bsmt_fin_map = {"GLQ": 6, "ALQ": 5, "BLQ": 4, "Rec": 3, "LwQ": 2, "Unf": 1, "None": 0, np.nan: 0}
    garage_finish_map = {"Fin": 3, "RFn": 2, "Unf": 1, "None": 0, np.nan: 0}
    functional_map = {"Typ": 7, "Min1": 6, "Min2": 5, "Mod": 4, "Maj1": 3, "Maj2": 2, "Sev": 1, "Sal": 0, np.nan: 7}
    paved_drive_map = {"Y": 2, "P": 1, "N": 0, np.nan: 0}
    central_air_map = {"Y": 1, "N": 0, np.nan: 0}

    for df in [train_df, test_df]:
        for c in qual_cols:
            if c in df.columns:
                df[c] = df[c].map(qual_map).fillna(0).astype(float)

        if "BsmtExposure" in df.columns:
            df["BsmtExposure"] = df["BsmtExposure"].map(bsmt_exposure_map).fillna(0).astype(float)

        for c in ["BsmtFinType1", "BsmtFinType2"]:
            if c in df.columns:
                df[c] = df[c].map(bsmt_fin_map).fillna(0).astype(float)

        if "GarageFinish" in df.columns:
            df["GarageFinish"] = df["GarageFinish"].map(garage_finish_map).fillna(0).astype(float)

        if "Functional" in df.columns:
            df["Functional"] = df["Functional"].map(functional_map).fillna(7).astype(float)

        if "PavedDrive" in df.columns:
            df["PavedDrive"] = df["PavedDrive"].map(paved_drive_map).fillna(0).astype(float)

        if "CentralAir" in df.columns:
            df["CentralAir"] = df["CentralAir"].map(central_air_map).fillna(0).astype(float)

    return train_df, test_df


def add_house_price_features(df):
    """Combine floor areas, amenities, property ages and quality interactions."""
    df = df.copy()

    df["TotalSF"] = (
        _safe_col(df, "TotalBsmtSF", 0).fillna(0)
        + _safe_col(df, "1stFlrSF", 0).fillna(0)
        + _safe_col(df, "2ndFlrSF", 0).fillna(0)
    )

    df["TotalBathrooms"] = (
        _safe_col(df, "FullBath", 0).fillna(0)
        + 0.5 * _safe_col(df, "HalfBath", 0).fillna(0)
        + _safe_col(df, "BsmtFullBath", 0).fillna(0)
        + 0.5 * _safe_col(df, "BsmtHalfBath", 0).fillna(0)
    )

    df["TotalPorchSF"] = (
        _safe_col(df, "OpenPorchSF", 0).fillna(0)
        + _safe_col(df, "EnclosedPorch", 0).fillna(0)
        + _safe_col(df, "3SsnPorch", 0).fillna(0)
        + _safe_col(df, "ScreenPorch", 0).fillna(0)
        + _safe_col(df, "WoodDeckSF", 0).fillna(0)
    )

    if "YrSold" in df.columns and "YearBuilt" in df.columns:
        df["HouseAge"] = df["YrSold"] - df["YearBuilt"]

    if "YrSold" in df.columns and "YearRemodAdd" in df.columns:
        df["RemodAge"] = df["YrSold"] - df["YearRemodAdd"]
        df["IsRemodeled"] = (df["YearRemodAdd"] != df["YearBuilt"]).astype(int)

    if "YrSold" in df.columns and "GarageYrBlt" in df.columns:
        df["GarageAge"] = (df["YrSold"] - df["GarageYrBlt"]).where(df["GarageYrBlt"] > 0, 0)
        df["GarageAge"] = df["GarageAge"].replace([np.inf, -np.inf], np.nan).fillna(0)

    df["HasPool"] = (_safe_col(df, "PoolArea", 0).fillna(0) > 0).astype(int)
    df["HasGarage"] = (_safe_col(df, "GarageArea", 0).fillna(0) > 0).astype(int)
    df["HasBsmt"] = (_safe_col(df, "TotalBsmtSF", 0).fillna(0) > 0).astype(int)
    df["HasFireplace"] = (_safe_col(df, "Fireplaces", 0).fillna(0) > 0).astype(int)
    df["Has2ndFloor"] = (_safe_col(df, "2ndFlrSF", 0).fillna(0) > 0).astype(int)
    df["HasMasVnr"] = (_safe_col(df, "MasVnrArea", 0).fillna(0) > 0).astype(int)

    if "OverallQual" in df.columns:
        df["OverallQual_TotalSF"] = df["OverallQual"] * df["TotalSF"]
        if "GrLivArea" in df.columns:
            df["OverallQual_GrLivArea"] = df["OverallQual"] * df["GrLivArea"]

    if "OverallQual" in df.columns and "OverallCond" in df.columns:
        df["TotalQual"] = df["OverallQual"] + df["OverallCond"]
        df["QualCondInteraction"] = df["OverallQual"] * df["OverallCond"]

    for c in ["MSSubClass", "MoSold"]:
        if c in df.columns:
            df[c] = df[c].astype(str)

    return df


