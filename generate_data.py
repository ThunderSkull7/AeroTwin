from pathlib import Path
from src.data_preprocessing import generate_manufactured_dataset

if __name__ == "__main__":
    output = Path("dataset/raw/manufactured_flow.csv")
    df = generate_manufactured_dataset(output, n_samples=6000, seed=42)
    print(f"Created {output} with {len(df)} rows.")
    print(df.head())
