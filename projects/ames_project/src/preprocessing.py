from PIL.ImageChops import constant
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.data import SPECIAL_NA_COLS, STRUCTURAL_NA_COLS

QUALITY_SCALE = ["None", "Po", "Fa", "TA", "Gd", "Ex"]

ORDINAL_CATEGORIES = {
    "ExterQual": QUALITY_SCALE,
    "ExterCond": QUALITY_SCALE,
    "BsmtQual": QUALITY_SCALE,
    "BsmtCond": QUALITY_SCALE,
    "HeatingQC": QUALITY_SCALE,
    "KitchenQual": QUALITY_SCALE,
    "FireplaceQu": QUALITY_SCALE,
    "GarageQual": QUALITY_SCALE,
    "GarageCond": QUALITY_SCALE,
    "PoolQC": QUALITY_SCALE,
    "BsmtExposure": ["None", "No", "Mn", "Av", "Gd"],
    "BsmtFinType1": ["None", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"],
    "BsmtFinType2": ["None", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"],
    "GarageFinish": ["None", "Unf", "RFn", "Fin"],
}
ORDINAL_COLS = list(ORDINAL_CATEGORIES)

NOMINAL_NONE_COLS = [c for c in STRUCTURAL_NA_COLS if c not in ORDINAL_CATEGORIES]

# Liczby, które są kodami kategorii, a nie ilościami
NUMERIC_CODES_AS_CATEGORY = ["MSSubClass"]

# Kolumny, których nie podajemy modelowi
DROP_COLS = SPECIAL_NA_COLS  # GarageYrBlt: brak garażu i tak widać w GarageType_None

def remove_outliers(X_train, y_train):
    mask = (X_train["GrLivArea"] > 4000) & (y_train < 300_000)
    print(f"Usuwam outliery z train: {X_train.index[mask].tolist()}")
    return X_train[~mask], y_train[~mask]

def split_columns(X):
    special = set(ORDINAL_COLS + NOMINAL_NONE_COLS + NUMERIC_CODES_AS_CATEGORY + DROP_COLS)
    numeric = [c for c in X.select_dtypes(include="number").columns if c not in special]
    nominal = [c for c in X.select_dtypes(exclude="number").columns if c not in special]
    nominal += NUMERIC_CODES_AS_CATEGORY
    return numeric, ORDINAL_COLS, NOMINAL_NONE_COLS, nominal

def build_preprocessor(X):
    numeric, ordinal, nominal_none, nominal = split_columns(X)

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    ordinal_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="None")),
        ("encoder", OrdinalEncoder(
            categories=[ORDINAL_CATEGORIES[c] for c in ordinal],
            handle_unknown="use_encoded_value", unknown_value=-1
        )),
        ("scaler", StandardScaler())
    ])
    nominal_none_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="None")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    nominal_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("ord", ordinal_pipe, ordinal),
        ("nom_none", nominal_none_pipe, nominal_none),
        ("nom", nominal_pipe, nominal)
    ], remainder="drop")

    return  preprocessor.set_output(transform="pandas")