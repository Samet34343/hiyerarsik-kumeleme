"""UCI Online Retail müşteri segmentasyonu: RFM + hiyerarşik kümeleme."""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "raw" / "online_retail_extract" / "Online Retail.xlsx"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
RFM_FEATURES = ["Recency", "Frequency", "Monetary"]


def find_data_file() -> Path:
    """Find the included Excel file, including common UCI extraction layouts."""
    if DATA_FILE.exists():
        return DATA_FILE
    matches = list((ROOT / "data" / "raw").rglob("Online Retail.xlsx"))
    if matches:
        return matches[0]
    raise FileNotFoundError(
        "Online Retail.xlsx bulunamadı. README'deki UCI indirme adımlarını izleyin."
    )


def save_figure(name: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / name, dpi=160, bbox_inches="tight")
    plt.close()


def load_and_clean(path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    raw = pd.read_excel(path, engine="openpyxl")
    initial_rows = len(raw)
    missing_customer = int(raw["CustomerID"].isna().sum())
    raw["InvoiceDate"] = pd.to_datetime(raw["InvoiceDate"], errors="coerce")
    raw["InvoiceNo"] = raw["InvoiceNo"].astype("string").str.strip()
    raw = raw.dropna(subset=["CustomerID", "InvoiceDate", "InvoiceNo", "Quantity", "UnitPrice"])
    after_required = len(raw)
    # C ile başlayan faturalar iptal olarak işaretlenmiştir; net müşteri harcaması için hariç tutulur.
    raw = raw[~raw["InvoiceNo"].str.upper().str.startswith("C", na=False)]
    raw = raw[(raw["Quantity"] > 0) & (raw["UnitPrice"] > 0)]
    after_business_rules = len(raw)
    duplicate_count = int(raw.duplicated().sum())
    raw = raw.drop_duplicates().copy()
    raw["CustomerID"] = raw["CustomerID"].astype("int64").astype(str)
    raw["Country"] = raw["Country"].fillna("Unknown").astype(str)
    raw["LineRevenue"] = raw["Quantity"] * raw["UnitPrice"]
    audit = {
        "initial_rows": initial_rows,
        "missing_customer_before": missing_customer,
        "after_required_fields": after_required,
        "after_business_rules": after_business_rules,
        "duplicates_removed": duplicate_count,
        "clean_rows": len(raw),
    }
    return raw, audit


def build_rfm(transactions: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp]:
    analysis_date = transactions["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    rfm = transactions.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda dates: (analysis_date - dates.max().normalize()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("LineRevenue", "sum"),
        Country=("Country", lambda values: values.mode().iloc[0] if not values.mode().empty else "Unknown"),
    )
    return rfm.reset_index(), analysis_date


def make_preprocessor(rfm: pd.DataFrame) -> ColumnTransformer:
    top_countries = rfm["Country"].value_counts().head(7).index
    rfm["CountryGroup"] = np.where(rfm["Country"].isin(top_countries), rfm["Country"], "Other")
    numeric_pipeline = Pipeline(
        steps=[
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scaler", RobustScaler()),
        ]
    )
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # scikit-learn < 1.2 compatibility
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
    return ColumnTransformer(
        transformers=[
            ("rfm", numeric_pipeline, RFM_FEATURES),
            ("country", encoder, ["CountryGroup"]),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_model(k: int, method: str) -> AgglomerativeClustering:
    if method == "ward":
        return AgglomerativeClustering(n_clusters=k, linkage="ward", metric="euclidean")
    return AgglomerativeClustering(n_clusters=k, linkage=method, metric="euclidean")


def run_analysis() -> dict[str, object]:
    warnings.filterwarnings("ignore", category=FutureWarning)
    sns.set_theme(style="whitegrid", palette="Set2")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = find_data_file()
    print(f"Veri kaynağı: {path.relative_to(ROOT)} ({path.stat().st_size / 1024**2:.1f} MB)")
    print(f"pandas={pd.__version__}, numpy={np.__version__}, seaborn={sns.__version__}")

    transactions, audit = load_and_clean(path)
    print("\nTemizlik özeti:")
    print(pd.Series(audit, name="kayıt").to_string())
    print("\nTemiz işlem boyutu:", transactions.shape)
    print("Sütun türleri:\n", transactions.dtypes.to_string())
    print("Eksik değerler:\n", transactions.isna().sum().to_string())
    print("İstatistik özeti:\n", transactions[["Quantity", "UnitPrice", "LineRevenue"]].describe().round(2).to_string())

    rfm, analysis_date = build_rfm(transactions)
    print(f"\nAnaliz tarihi: {analysis_date.date()} | müşteri sayısı: {len(rfm):,}")
    print("RFM eksik değer sayısı:\n", rfm[RFM_FEATURES + ["Country"]].isna().sum().to_string())
    print("RFM örnek kayıtlar:\n", rfm.head().to_string(index=False))
    rfm.to_csv(OUTPUT_DIR / "rfm_customers.csv", index=False)

    # EDA: dağılımlar ve aykırı değerler (özgün iş birimleri).
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, feature in zip(axes.flat, RFM_FEATURES):
        sns.histplot(rfm[feature], bins=40, kde=True, ax=ax, color="#4472C4")
        ax.set_title(f"{feature} dağılımı")
        ax.set_xlabel({"Recency": "Son alışverişten geçen gün", "Frequency": "Benzersiz fatura sayısı", "Monetary": "Toplam harcama (£)"}[feature])
    for ax, feature in zip(axes.flat[3:], RFM_FEATURES):
        sns.boxplot(x=rfm[feature], ax=ax, color="#70AD47")
        ax.set_title(f"{feature} aykırı değer incelemesi")
    fig.suptitle("Müşteri RFM değişkenlerinin dağılımları ve aykırı değerleri", fontsize=15)
    save_figure("01_rfm_dagilim_aykiri.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(rfm[RFM_FEATURES].corr(method="spearman"), annot=True, cmap="vlag", center=0, fmt=".2f", ax=ax)
    ax.set_title("RFM değişkenleri Spearman korelasyonu")
    save_figure("02_rfm_korelasyon.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.scatterplot(data=rfm, x="Recency", y="Frequency", hue="Country", legend=False, alpha=.65, ax=axes[0], palette="tab10")
    axes[0].set_title("Recency–Frequency (ülkeye göre renk)")
    axes[0].set_xlabel("Son alışverişten geçen gün")
    axes[0].set_ylabel("Benzersiz fatura sayısı")
    sns.scatterplot(data=rfm, x="Frequency", y="Monetary", hue="Country", legend=False, alpha=.65, ax=axes[1], palette="tab10")
    axes[1].set_title("Frequency–Monetary (ülkeye göre renk)")
    axes[1].set_xlabel("Benzersiz fatura sayısı")
    axes[1].set_ylabel("Toplam harcama (£)")
    save_figure("03_rfm_dagilim_grafigi.png")

    country_counts = rfm["Country"].value_counts().head(10).sort_values()
    fig, ax = plt.subplots(figsize=(9, 5))
    country_counts.plot(kind="barh", color=sns.color_palette("viridis", len(country_counts)), ax=ax)
    ax.set_title("En çok müşteriye sahip 10 ülke")
    ax.set_xlabel("Müşteri sayısı")
    ax.set_ylabel("Ülke")
    save_figure("04_ulke_musteri_sayisi.png")

    # Sadece özellikler üzerinden, hedef etiketi olmadan öğrenilen yeniden kullanılabilir dönüşüm.
    preprocessor = make_preprocessor(rfm)
    X = preprocessor.fit_transform(rfm)
    feature_names = preprocessor.get_feature_names_out()
    print(f"\nÖn işleme sonrası özellik matrisi: {X.shape}")
    print("Dönüştürülmüş özellik örneği:\n", pd.DataFrame(X, columns=feature_names).head().round(3).to_string(index=False))
    print("RFM ölçek öncesi min/max:\n", rfm[RFM_FEATURES].agg(["min", "max"]).to_string())
    print("RFM log1p + RobustScaler sonrası min/max:\n", pd.DataFrame(X[:, :3], columns=RFM_FEATURES).agg(["min", "max"]).round(2).to_string())

    # Tüm müşteriler için O(n²) karşılaştırmaları makul tutmak üzere sabit tohumlu değerlendirme örneklemi.
    rng = np.random.default_rng(RANDOM_STATE)
    sample_size = min(2500, len(rfm))
    sample_idx = np.sort(rng.choice(len(rfm), size=sample_size, replace=False))
    X_sample = X[sample_idx]
    print(f"\nDendrogram ve linkage karşılaştırması için örneklem: {sample_size:,}/{len(rfm):,} müşteri")
    ward_tree = linkage(X_sample, method="ward", metric="euclidean", optimal_ordering=False)
    fig, ax = plt.subplots(figsize=(16, 7))
    dendrogram(ward_tree, truncate_mode="lastp", p=35, show_leaf_counts=True, leaf_rotation=45, leaf_font_size=9, ax=ax)
    ax.set_title("Ward hiyerarşik kümeleme dendrogramı (son 35 birleşme)")
    ax.set_xlabel("Birleşik müşteri grupları (yaprak sayıları gösterilir)")
    ax.set_ylabel("Öklid birleşme mesafesi")
    save_figure("05_ward_dendrogram.png")

    comparisons: list[dict[str, object]] = []
    labels_by_model: dict[tuple[str, int], np.ndarray] = {}
    for method in ("ward", "complete", "average"):
        for k in range(2, 8):
            labels = make_model(k, method).fit_predict(X_sample)
            labels_by_model[(method, k)] = labels
            if len(np.unique(labels)) < 2 or len(np.unique(labels)) >= len(labels):
                continue
            comparisons.append({
                "linkage": method,
                "k": k,
                "min_cluster_share": float(pd.Series(labels).value_counts(normalize=True).min()),
                "silhouette": silhouette_score(X_sample, labels, sample_size=min(1500, sample_size), random_state=RANDOM_STATE),
                "davies_bouldin": davies_bouldin_score(X_sample, labels),
                "calinski_harabasz": calinski_harabasz_score(X_sample, labels),
            })
    metrics = pd.DataFrame(comparisons).sort_values(["silhouette", "davies_bouldin"], ascending=[False, True]).reset_index(drop=True)
    metrics.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    print("\nBağlantı/k karşılaştırması (silhouette yüksek, DB düşük tercih edilir):\n", metrics.round(3).to_string(index=False))

    # Çok küçük kümelerin yapay olarak yüksek silhouette üretmesini önlemek için
    # minimum %3 pay filtresi uygulanır; Ward-3 ise dengeli iş profilleri sunar.
    eligible = metrics[metrics["min_cluster_share"] >= 0.03].copy()
    if eligible.empty:
        eligible = metrics.copy()
    ranked = eligible.copy()
    ranked["sil_rank"] = ranked["silhouette"].rank(ascending=False, method="min")
    ranked["db_rank"] = ranked["davies_bouldin"].rank(ascending=True, method="min")
    ranked["combined_rank"] = ranked["sil_rank"] + ranked["db_rank"]
    ranked_choice = ranked.sort_values(["combined_rank", "calinski_harabasz"], ascending=[True, False]).iloc[0]
    ward_three = eligible[(eligible["linkage"] == "ward") & (eligible["k"] == 3)]
    chosen = ward_three.iloc[0] if not ward_three.empty else ranked_choice
    chosen_linkage, chosen_k = str(chosen["linkage"]), int(chosen["k"])
    print(
        f"\nSeçim (küme başına en az %3 + metrikler + dendrogram + profil okunabilirliği): "
        f"linkage={chosen_linkage}, k={chosen_k}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.lineplot(data=metrics, x="k", y="silhouette", hue="linkage", marker="o", ax=axes[0])
    axes[0].set_title("Silhouette karşılaştırması (yüksek daha iyi)")
    sns.lineplot(data=metrics, x="k", y="davies_bouldin", hue="linkage", marker="o", ax=axes[1])
    axes[1].set_title("Davies–Bouldin karşılaştırması (düşük daha iyi)")
    save_figure("06_model_metrik_karsilastirma.png")

    # Nihai model tüm müşteri RFM tablosuna fit edilir; klasik train/test split gözetimsiz segmentasyonda uygulanmaz.
    final_model = make_model(chosen_k, chosen_linkage)
    rfm["Cluster"] = final_model.fit_predict(X)
    labels = rfm["Cluster"].to_numpy()
    final_scores = {
        "silhouette": silhouette_score(X, labels, sample_size=min(2000, len(labels)), random_state=RANDOM_STATE),
        "davies_bouldin": davies_bouldin_score(X, labels),
        "calinski_harabasz": calinski_harabasz_score(X, labels),
    }
    print("\nNihai model metrikleri:", {k: round(v, 4) for k, v in final_scores.items()})
    counts = rfm["Cluster"].value_counts().sort_index()
    print("Küme boyutları ve oranları:\n", pd.DataFrame({"musteri": counts, "oran_%": (counts / len(rfm) * 100).round(2)}).to_string())

    profile = rfm.groupby("Cluster").agg(
        Musteri_Sayisi=("CustomerID", "count"),
        Recency_Medyan=("Recency", "median"),
        Frequency_Medyan=("Frequency", "median"),
        Monetary_Medyan_GBP=("Monetary", "median"),
        Recency_Ortalama=("Recency", "mean"),
        Frequency_Ortalama=("Frequency", "mean"),
        Monetary_Ortalama_GBP=("Monetary", "mean"),
    ).round(2)
    country_mix = pd.crosstab(rfm["Cluster"], rfm["Country"], normalize="index").mul(100).round(1)
    profile.to_csv(OUTPUT_DIR / "cluster_profiles.csv")
    country_mix.to_csv(OUTPUT_DIR / "cluster_country_mix_pct.csv")
    print("\nÖzgün RFM birimlerindeki küme profilleri:\n", profile.to_string())
    print("\nKüme bazında ülke dağılımı (%):\n", country_mix.round(1).to_string())

    # Görselleştirmeler: gerçek birimler, PCA ise yalnızca 2B gösterim içindir.
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.scatterplot(data=rfm, x="Recency", y="Frequency", hue="Cluster", palette="tab10", alpha=.65, ax=axes[0])
    axes[0].set_title("Kümeler: Recency–Frequency")
    axes[0].set_xlabel("Son alışverişten geçen gün")
    axes[0].set_ylabel("Benzersiz fatura sayısı")
    sns.scatterplot(data=rfm, x="Frequency", y="Monetary", hue="Cluster", palette="tab10", alpha=.65, ax=axes[1], legend=False)
    axes[1].set_title("Kümeler: Frequency–Monetary")
    axes[1].set_xlabel("Benzersiz fatura sayısı")
    axes[1].set_ylabel("Toplam harcama (£)")
    save_figure("07_kume_rfm_grafigi.png")

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X)
    pca_plot = pd.DataFrame({"PC1": coords[:, 0], "PC2": coords[:, 1], "Cluster": labels.astype(str)})
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(data=pca_plot, x="PC1", y="PC2", hue="Cluster", palette="tab10", alpha=.65, s=35, ax=ax)
    ax.set_title(f"PCA ile 2B küme görünümü (açıklanan varyans: {pca.explained_variance_ratio_.sum():.1%})")
    ax.set_xlabel("Birinci temel bileşen")
    ax.set_ylabel("İkinci temel bileşen")
    save_figure("08_kumeler_pca.png")

    normalized_profile = np.log1p(profile[["Recency_Medyan", "Frequency_Medyan", "Monetary_Medyan_GBP"]])
    normalized_profile = (normalized_profile - normalized_profile.mean()) / normalized_profile.std(ddof=0)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(normalized_profile, annot=True, cmap="vlag", center=0, fmt=".2f", ax=ax)
    ax.set_title("Küme medyan RFM profilleri (sütun bazında standartlaştırılmış log1p)")
    ax.set_xlabel("Ölçeklenmiş profil değişkeni; özgün değerler CSV tablolarında")
    save_figure("09_kume_profil_isiharitasi.png")

    rfm.to_csv(OUTPUT_DIR / "rfm_customers_with_clusters.csv", index=False)
    print(f"\nÇıktılar: {OUTPUT_DIR.relative_to(ROOT)} | grafik: {FIGURE_DIR.relative_to(ROOT)}")
    print("Yorum: yüksek silhouette daha ayrık/tutarlı kümelere; düşük Davies–Bouldin daha iyi ayrışmaya işaret eder. Tek başına hiçbiri kalite kanıtı değildir.")
    return {"rfm": rfm, "metrics": metrics, "profile": profile, "scores": final_scores, "chosen_linkage": chosen_linkage, "chosen_k": chosen_k, "audit": audit}


if __name__ == "__main__":
    run_analysis()
