from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


RANDOM_STATE = 42
DATASET_CANDIDATES = ("Online Retail.xlsx", "OnlineRetail.xlsx")


def resolve_dataset_path() -> Path:
    for name in DATASET_CANDIDATES:
        candidate = Path(name)
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not find dataset file. Expected one of: "
        + ", ".join(DATASET_CANDIDATES)
    )


def load_and_clean_data(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_excel(path)
    except PermissionError as exc:
        raise PermissionError(
            f"Cannot read '{path}'. Close the file if it is open in Excel, then retry."
        ) from exc

    required_cols = {
        "InvoiceNo",
        "Quantity",
        "InvoiceDate",
        "UnitPrice",
        "CustomerID",
    }
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    df["CustomerID"] = pd.to_numeric(df["CustomerID"], errors="coerce")

    df = df.dropna(subset=["InvoiceDate", "Quantity", "UnitPrice", "CustomerID"])
    df["CustomerID"] = df["CustomerID"].astype("int64")
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)

    # Remove cancellations/returns and non-positive transactions.
    df = df[~df["InvoiceNo"].str.startswith("C", na=False)]
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

    df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]
    return df


def split_history_future(df: pd.DataFrame, split_quantile: float = 0.8) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    cutoff = df["InvoiceDate"].quantile(split_quantile)
    history = df[df["InvoiceDate"] < cutoff].copy()
    future = df[df["InvoiceDate"] >= cutoff].copy()
    if history.empty or future.empty:
        raise ValueError(
            "History/Future split failed. Try using a different split_quantile."
        )
    return history, future, cutoff


def build_rfm(history: pd.DataFrame, snapshot_date: pd.Timestamp) -> pd.DataFrame:
    rfm = (
        history.groupby("CustomerID")
        .agg(
            Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("TotalAmount", "sum"),
        )
        .reset_index()
    )
    return rfm


def build_target(history_customers: pd.Series, future: pd.DataFrame) -> pd.DataFrame:
    future_spend = future.groupby("CustomerID")["TotalAmount"].sum()
    target = pd.DataFrame({"CustomerID": history_customers})
    target["FutureMonetary"] = target["CustomerID"].map(future_spend).fillna(0.0)

    positives = target.loc[target["FutureMonetary"] > 0, "FutureMonetary"]
    if positives.empty:
        raise ValueError(
            "No customers with future purchases after split; cannot build target."
        )

    threshold = positives.quantile(0.75)
    target["HighValue"] = (
        (target["FutureMonetary"] >= threshold) & (target["FutureMonetary"] > 0)
    ).astype(int)

    # Fallback if split is too skewed.
    if target["HighValue"].nunique() < 2:
        threshold = positives.quantile(0.5)
        target["HighValue"] = (
            (target["FutureMonetary"] >= threshold) & (target["FutureMonetary"] > 0)
        ).astype(int)

    if target["HighValue"].nunique() < 2:
        raise ValueError(
            "Target has one class only after fallback thresholding; cannot train classifier."
        )

    return target


def choose_kmeans_k(x_scaled: np.ndarray, min_k: int = 2, max_k: int = 8) -> int:
    n_samples = x_scaled.shape[0]
    max_k = min(max_k, n_samples - 1)
    if max_k < min_k:
        raise ValueError("Not enough customers to form multiple clusters.")

    scores: Dict[int, float] = {}
    for k in range(min_k, max_k + 1):
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init="auto")
        labels = model.fit_predict(x_scaled)
        score = silhouette_score(x_scaled, labels)
        scores[k] = score

    best_k = max(scores, key=scores.get)
    return best_k


def label_clusters(cluster_summary: pd.DataFrame) -> Dict[int, str]:
    med_rec = cluster_summary["Recency"].median()
    q75_rec = cluster_summary["Recency"].quantile(0.75)
    med_freq = cluster_summary["Frequency"].median()
    med_mon = cluster_summary["Monetary"].median()

    labels: Dict[int, str] = {}
    for _, row in cluster_summary.iterrows():
        cluster_id = int(row["Cluster"])
        is_high_value = row["Frequency"] >= med_freq and row["Monetary"] >= med_mon
        is_recent = row["Recency"] <= med_rec
        is_stale = row["Recency"] >= q75_rec

        if is_high_value and is_recent:
            labels[cluster_id] = "Loyal"
        elif is_stale and not is_high_value:
            labels[cluster_id] = "Inactive"
        elif is_high_value and not is_recent:
            labels[cluster_id] = "At-Risk"
        else:
            labels[cluster_id] = "Occasional"
    return labels


def cluster_customers(rfm: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    features = rfm[["Recency", "Frequency", "Monetary"]].copy()
    features_log = np.log1p(features)
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(features_log)

    best_k = choose_kmeans_k(x_scaled)
    kmeans = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init="auto")
    rfm = rfm.copy()
    rfm["Cluster"] = kmeans.fit_predict(x_scaled)

    cluster_summary = (
        rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]]
        .mean()
        .reset_index()
        .sort_values("Cluster")
    )
    cluster_labels = label_clusters(cluster_summary)
    rfm["ClusterLabel"] = rfm["Cluster"].map(cluster_labels)
    cluster_summary["ClusterLabel"] = cluster_summary["Cluster"].map(cluster_labels)

    return rfm, cluster_summary, x_scaled


def save_cluster_plot(rfm: pd.DataFrame, x_scaled: np.ndarray, out_path: Path) -> None:
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    comps = pca.fit_transform(x_scaled)

    plot_df = pd.DataFrame(
        {
            "PC1": comps[:, 0],
            "PC2": comps[:, 1],
            "ClusterLabel": rfm["ClusterLabel"].values,
        }
    )

    plt.figure(figsize=(10, 7))
    for label, sub_df in plot_df.groupby("ClusterLabel"):
        plt.scatter(sub_df["PC1"], sub_df["PC2"], s=18, alpha=0.75, label=label)
    plt.title("Customer Segments (PCA Projection)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def train_and_evaluate(df: pd.DataFrame, use_cluster_feature: bool) -> Dict[str, float]:
    base_features = ["Recency", "Frequency", "Monetary"]
    feature_cols = base_features + (["Cluster"] if use_cluster_feature else [])

    x = df[feature_cols].copy()
    y = df["HighValue"].astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    if use_cluster_feature:
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), base_features),
                ("cat", OneHotEncoder(handle_unknown="ignore"), ["Cluster"]),
            ]
        )
    else:
        preprocessor = ColumnTransformer(
            transformers=[("num", StandardScaler(), base_features)]
        )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "clf",
                SVC(
                    kernel="rbf",
                    C=2.0,
                    gamma="scale",
                    class_weight="balanced",
                    probability=True,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    y_prob = model.predict_proba(x_test)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, y_prob),
    }
    return metrics


def main() -> None:
    dataset_path = resolve_dataset_path()
    print(f"Using dataset: {dataset_path}")

    df = load_and_clean_data(dataset_path)
    history, future, cutoff = split_history_future(df)
    snapshot_date = history["InvoiceDate"].max() + pd.Timedelta(days=1)
    print(
        f"Cleaned rows: {len(df):,} | History rows: {len(history):,} | "
        f"Future rows: {len(future):,} | Cutoff: {cutoff}"
    )

    rfm = build_rfm(history, snapshot_date=snapshot_date)
    target = build_target(rfm["CustomerID"], future)
    modeling_df = rfm.merge(target[["CustomerID", "HighValue"]], on="CustomerID")

    segmented_df, cluster_summary, x_scaled = cluster_customers(modeling_df)
    save_cluster_plot(segmented_df, x_scaled, Path("cluster_pca.png"))

    base_metrics = train_and_evaluate(segmented_df, use_cluster_feature=False)
    cluster_metrics = train_and_evaluate(segmented_df, use_cluster_feature=True)

    comparison = pd.DataFrame([base_metrics, cluster_metrics], index=["NoCluster", "WithCluster"])
    comparison.index.name = "ModelVariant"

    segmented_df.sort_values("CustomerID").to_csv("customer_segments.csv", index=False)
    cluster_summary.to_csv("cluster_summary.csv", index=False)
    comparison.to_csv("model_comparison.csv")

    print("\nCluster Summary:")
    print(cluster_summary.to_string(index=False))
    print("\nModel Performance Comparison:")
    print(comparison.to_string())
    print("\nArtifacts saved:")
    print("- customer_segments.csv")
    print("- cluster_summary.csv")
    print("- model_comparison.csv")
    print("- cluster_pca.png")


if __name__ == "__main__":
    main()
