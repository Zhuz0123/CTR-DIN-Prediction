import pandas as pd
import argparse
import os


def convert(input_path, output_path):
    print("Reading raw Criteo data (no header, tab separated)...")
    df = pd.read_csv(input_path, sep="\t", header=None)

    # 前 1 列：label
    label_col = ["label"]

    # 第 2 ~ 14 列（13 列）：连续特征 I1~I13
    dense_cols = [f"I{i}" for i in range(1, 14)]

    # 第 15 列 ~ 最后（26 列）：离散特征 C1~C26
    sparse_cols = [f"C{i}" for i in range(1, 27)]

    expected_cols = label_col + dense_cols + sparse_cols
    df.columns = expected_cols

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Converted CSV saved to: {output_path}")
    print("Rows:", len(df))
    print("Columns:", df.columns.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    convert(args.input, args.output)
