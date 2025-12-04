import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import argparse
import os


def preprocess(input_path, output_dir):
    print("Loading data from:", input_path)
    df = pd.read_csv(input_path)

    # 假设第一列是 label
    label_col = df.columns[0]
    df.rename(columns={label_col: "label"}, inplace=True)

    # Criteo 风格：I1-I13 连续特征，C1-C26 离散特征
    sparse_cols = [c for c in df.columns if c.startswith("C")]
    dense_cols = [c for c in df.columns if c.startswith("I")]

    print("Sparse cols:", sparse_cols)
    print("Dense cols:", dense_cols)

    # 缺失值处理
    df[sparse_cols] = df[sparse_cols].fillna("-1")
    df[dense_cols] = df[dense_cols].fillna(0)

    # 离散特征 LabelEncode
    for col in sparse_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

    # 连续特征归一化
    mms = MinMaxScaler()
    df[dense_cols] = mms.fit_transform(df[dense_cols])

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "train.csv")
    df.to_csv(out_path, index=False)
    print("Preprocessed data saved to:", out_path)
    print("Total samples:", len(df))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    preprocess(args.input, args.output)
