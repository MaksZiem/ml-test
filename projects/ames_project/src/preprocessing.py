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
