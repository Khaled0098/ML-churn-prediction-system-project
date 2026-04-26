import pandas as pd
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)


def load_raw_data(path: str = "data/raw/telco_churn.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    logger.info(f"Loaded data: {df.shape[0]} rows, {df.shape[1]} columns")
    logger.info(f"Columns: {df.columns.tolist()}")
    null_counts = df.isnull().sum()
    if null_counts.any():
        logger.info(f"Null counts:\n{null_counts[null_counts > 0]}")
    else:
        logger.info("No null values found")
    logger.info(f"Churn distribution:\n{df['Churn'].value_counts(normalize=True).round(3)}")
    return df


if __name__ == "__main__":
    df = load_raw_data()
    print(df.head())
