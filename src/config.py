from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_DIR = ARTIFACTS_DIR / "model"
REPORTS_DIR = ARTIFACTS_DIR / "reports"

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

SECOM_DATA_PATH = RAW_DATA_DIR / "secom.data"
SECOM_LABELS_PATH = RAW_DATA_DIR / "secom_labels.data"
SECOM_NAMES_PATH = RAW_DATA_DIR / "secom.names"

INTERIM_CLEAN_DATA_PATH = (
    INTERIM_DATA_DIR / "secom_clean_v1.csv"
)

MODEL_PATH = (
    MODEL_DIR / "secom_logistic_pipeline_v1.joblib"
)

MODEL_COLUMNS_PATH = (
    MODEL_DIR / "secom_logistic_pipeline_v1_columns.json"
)

MODEL_METADATA_PATH = (
    MODEL_DIR / "secom_logistic_pipeline_v1_metadata.json"
)