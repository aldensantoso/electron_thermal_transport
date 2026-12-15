import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, r2_score, mean_squared_error
from sklearn.ensemble import RandomForestRegressor



CSV_PATH = "/Users/aldensantoso/Documents/plasma_research/ML Project/combined_plasma_data_clean_clean.csv"

def _norm(s):
    return "".join(ch for ch in str(s).lower() if ch.isalnum())

def find_target_col(df):
    for alt in ("etau", "taue", "tau_e", "eta_u"):
        match = next((c for c in df.columns if _norm(c) == _norm(alt)), None)
        if match is not None:
            return match
    return None

def load_and_prepare_data(csv_path=CSV_PATH, feature_cols=None, target_col=None):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip().str.replace("\ufeff", "")

    if target_col is None:
        target_col = "ETAU"
        if target_col not in df.columns:
            target_col = "tau_e"
        if target_col not in df.columns:
            target_col = find_target_col(df)

    if target_col is None or target_col not in df.columns:
        raise ValueError(f"No ETAU / tau_e target column found. Available columns: {list(df.columns)}")

    if feature_cols is None:
        feature_cols = [
            "BZXR",
            "PBEAM_A",
            "PBEAM_B",
            "PBEAM_C",
            "PBEAM_TOT",
            "PTRANSP",
            "NES",
        ]

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing feature columns: {missing}")

    work = df[feature_cols + [target_col]].copy()
    work = work.replace([np.inf, -np.inf], np.nan).dropna()
    work = work[work[target_col].notna() & (work[target_col] > 0)].copy()

    # Remove extreme target outliers: 1st to 99th percentile
    low, high = work[target_col].quantile(0.01), work[target_col].quantile(0.99)
    work = work[(work[target_col] >= low) & (work[target_col] <= high)].copy()

    return work, target_col, feature_cols

def _cluster_summary_table(work, target_col, selected_features):
    summary_cols = selected_features + ([target_col] if target_col in work.columns else [])
    sort_by = target_col if target_col in work.columns else selected_features[0]
    cluster_summary = (
        work.groupby("Cluster_Label")[summary_cols]
        .mean()
        .sort_values(by=sort_by, ascending=False)
    )
    return cluster_summary

def run_analysis(
    feature_cols=None,
    regime_name="controlled",
    csv_path=CSV_PATH,
    n_clusters=4,
    include_cluster_label=False,
):
    if feature_cols is None:
        feature_cols = [
            "BZXR",
            "PBEAM_A",
            "PBEAM_B",
            "PBEAM_C",
            "PBEAM_TOT",
            "PTRANSP",
            "NES",
        ]

    work, target_col, selected_features = load_and_prepare_data(
        csv_path=csv_path,
        feature_cols=feature_cols,
        target_col="ETAU",
    )

    # 70/30 split first: no leakage
    train_idx, test_idx = train_test_split(
        np.arange(len(work)),
        test_size=0.3,
        random_state=42,
    )

    X = work[selected_features].copy()
    y = work[target_col].astype(float).copy()

    X_train = X.iloc[train_idx].copy()
    X_test = X.iloc[test_idx].copy()
    y_train = y.iloc[train_idx].copy()
    y_test = y.iloc[test_idx].copy()

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # fit KMeans only on training set
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=25)
    train_clusters = kmeans.fit_predict(X_train_scaled) + 1
    test_clusters = kmeans.predict(X_test_scaled) + 1

    # apply learned cluster labels to full dataset for plotting/reporting
    work = work.copy()
    work["Cluster_Label"] = np.nan
    work.iloc[train_idx, work.columns.get_loc("Cluster_Label")] = train_clusters
    work.iloc[test_idx, work.columns.get_loc("Cluster_Label")] = test_clusters

    sil_score = silhouette_score(X_train_scaled, train_clusters)
    cluster_counts = work["Cluster_Label"].value_counts().sort_index()

    print("================ CLUSTERING SANITY CHECK ================")
    print(f"Regime: {regime_name}")
    print(f"Features used: {selected_features}")
    print(f"Silhouette Score (train set only): {sil_score:.3f}")
    if sil_score > 0.5:
        print(" -> Assessment: Strong, well-separated cluster structure.")
    elif sil_score > 0.25:
        print(" -> Assessment: Fair structure; expected overlap across continuous plasma regimes.")
    else:
        print(" -> Assessment: Low separation; consider adjusting n_clusters or feature selection.")

    print("\nCluster Size Balance:")
    for label, count in cluster_counts.items():
        pct = (count / len(work)) * 100
        print(f"  Cluster {label}: {count} shots ({pct:.1f}%)")
    print("=========================================================")

    cluster_summary = _cluster_summary_table(work, target_col, selected_features)
    print("\n--- Cluster Means ---")
    print(cluster_summary.to_string())

    # Plot 1: target by cluster
    if target_col in work.columns:
        plt.figure(figsize=(9, 4.5))
        sns.boxplot(data=work, x="Cluster_Label", y=target_col, palette="viridis")
        sns.stripplot(data=work, x="Cluster_Label", y=target_col, color="black", alpha=0.15, size=2)
        plt.title(f"{regime_name}: {target_col} Distribution by Cluster")
        plt.xlabel("Cluster Label")
        plt.ylabel(target_col)
        plt.tight_layout()
        plt.show()

    # Plot 2: RF prediction of target
    if target_col in work.columns:
        X_model_train = X_train.copy()
        X_model_test = X_test.copy()

        if include_cluster_label:
            X_model_train["Cluster_Label"] = train_clusters
            X_model_test["Cluster_Label"] = test_clusters

        rf = RandomForestRegressor(
            n_estimators=400,
            random_state=42,
            max_depth=12,
            min_samples_leaf=2,
            n_jobs=-1,
        )
        rf.fit(X_model_train, y_train)

    y_pred = rf.predict(X_model_test)
    eta_r2 = r2_score(y_test, y_pred)
    eta_rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    # OLS fit line through the actual-vs-predicted scatter
    slope, intercept = np.polyfit(y_test, y_pred, 1)
    fit_x = np.linspace(y_test.min(), y_test.max(), 200)
    fit_y = slope * fit_x + intercept

    # adjusted R²
    n = len(y_test)
    k = X_model_train.shape[1]
    if n - k - 1 > 0:
        adjusted_r2 = 1 - ((1 - eta_r2) * (n - 1) / (n - k - 1))
    else:
        adjusted_r2 = np.nan

    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, y_pred, s=40, alpha=0.7, color="tab:blue", label="Predictions")

    # perfect prediction line
    min_v = min(y_test.min(), y_pred.min())
    max_v = max(y_test.max(), y_pred.max())
    plt.plot([min_v, max_v], [min_v, max_v], "r--", lw=1.5, label="1:1 line")

    # best-fit regression line through points
    plt.plot(fit_x, fit_y, "tab:green", lw=2, label=f"Fit line: y = {slope:.3f}x + {intercept:.3f}")

    plt.xlabel(f"Actual {target_col}", fontsize=14)
    plt.ylabel(f"Predicted {target_col}", fontsize=14)
    plt.title(f"{regime_name}: {target_col} predicted vs actual", fontsize=16)
    plt.grid(alpha=0.25)
    plt.legend(fontsize=11)
    plt.xticks(fontsize=11)
    plt.yticks(fontsize=11)

    plt.text(
        0.02, 0.98,
        f"R² = {eta_r2:.3f}\nAdj-R² = {adjusted_r2:.3f}\nRMSE = {eta_rmse:.3f}\nSlope = {slope:.3f}",
        transform=plt.gca().transAxes,
        va="top",
        ha="left",
        fontsize=11,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.9),
    )

    plt.tight_layout()
    plt.show()

    # PCA uses the same train-only clustering logic, but applied to the full dataframe
    X_full_scaled = scaler.transform(X)
    pca = PCA(n_components=3)
    pca_coords = pca.fit_transform(X_full_scaled)
    explained = pca.explained_variance_ratio_ * 100
    total_var = explained.sum()

    # Pairwise PCA scatter plots: PC1-PC2, PC1-PC3, PC2-PC3
    pairings = [(0, 1), (0, 2), (1, 2)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (i, j) in zip(axes, pairings):
        for cl in sorted(work["Cluster_Label"].unique()):
            mask = (work["Cluster_Label"] == cl).values
            ax.scatter(
                pca_coords[mask, i],
                pca_coords[mask, j],
                s=30,
                alpha=0.7,
                label=f"Cluster {cl}",
            )
        ax.set_xlabel(f"PC {i + 1} ({explained[i]:.1f}% var)")
        ax.set_ylabel(f"PC {j + 1} ({explained[j]:.1f}% var)")
        ax.set_title(f"PCA {i + 1} vs PCA {j + 1}")
        ax.grid(alpha=0.2)

    axes[0].legend()
    plt.tight_layout()
    plt.show()

    # 2D PCA plot with 3rd component as continuous color scale
    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(
        pca_coords[:, 0],
        pca_coords[:, 1],
        c=pca_coords[:, 2],
        cmap="viridis",
        s=35,
        alpha=0.8,
    )
    plt.colorbar(sc, ax=ax, label="PC3")
    ax.set_xlabel(f"PC 1 ({explained[0]:.1f}% variance)")
    ax.set_ylabel(f"PC 2 ({explained[1]:.1f}% variance)")
    ax.set_title(f"{regime_name}: PCA1 vs PCA2, colored by PC3 ({total_var:.1f}% total variance preserved)")
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.show()

    # PCA plot with shapes as the 3rd component
    fig, ax = plt.subplots(figsize=(8, 6))
    marker_cycle = ["s", "o", "D", "^"]
    cluster_labels = sorted(work["Cluster_Label"].unique())
    marker_map = {
        label: marker_cycle[i % len(marker_cycle)]
        for i, label in enumerate(cluster_labels)
    }

    for cl in cluster_labels:
        mask = work["Cluster_Label"].eq(cl).to_numpy()
        ax.scatter(
            pca_coords[mask, 0],
            pca_coords[mask, 1],
            s=30,
            c=pca_coords[mask, 2],
            cmap="viridis",
            marker=marker_map[cl],
            alpha=0.7,
            label=f"Cluster {cl}",
            vmin=pca_coords[:, 2].min(),
            vmax=pca_coords[:, 2].max(),
        )

    ax.set_xlabel(f"PC 1 ({explained[0]:.1f}% variance)")
    ax.set_ylabel(f"PC 2 ({explained[1]:.1f}% variance)")
    ax.set_title(f"{regime_name}: PCA1 vs PCA2, colored by PC3 ({total_var:.1f}% total variance preserved)")
    ax.grid(alpha=0.2)
    plt.colorbar(ax.collections[0], ax=ax, label=f"PC3 ({pca.explained_variance_ratio_[2] * 100:.1f}% variance)")
    plt.tight_layout()
    plt.legend()
    plt.show()

    pca_table = pd.DataFrame(
        pca.components_,
        columns=selected_features,
        index=["PC1", "PC2", "PC3"],
    )
    print("\nPCA component loadings:")
    print(pca_table.to_string())

    report = {
        "regime_name": regime_name,
        "target_col": target_col,
        "selected_features": selected_features,
        "n_clusters": n_clusters,
        "silhouette_score": sil_score,
        "cluster_counts": cluster_counts.to_dict(),
        "cluster_summary": cluster_summary,
    }

    return {
        "report": report,
        "cluster_summary": cluster_summary,
        "target_col": target_col,
        "selected_features": selected_features,
        "cluster_labels": work["Cluster_Label"].values,
        "include_cluster_label": include_cluster_label,
    }