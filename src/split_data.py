from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


def main(seed: int = 42, test_size: float = 0.20) -> None:
    raw_path = Path("data/raw/cargolink_accounts.csv")
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path)
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df["churned"],
    )

    train_path = out_dir / "train.csv"
    test_path = out_dir / "test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"Saved train split: {train_df.shape} -> {train_path} (churn rate: {train_df['churned'].mean():.2%})")
    print(f"Saved test split:  {test_df.shape} -> {test_path} (churn rate: {test_df['churned'].mean():.2%})")


if __name__ == "__main__":
    main()