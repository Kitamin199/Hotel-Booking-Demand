import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Dashboard Pembatalan Hotel", layout="wide")
sns.set_theme(style="whitegrid")

DATA_FILE = "hotel_bookings_clean.csv"
FITUR_ML = [
    "lead_time", "adr", "total_guests", "total_of_special_requests",
    "booking_changes", "is_repeated_guest", "previous_cancellations",
    "stays_in_week_nights", "stays_in_weekend_nights",
]


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_FILE)
    df["total_nights"] = df["stays_in_week_nights"] + df["stays_in_weekend_nights"]
    df["revenue"] = df["adr"] * df["total_nights"]
    return df


@st.cache_resource
def train_model(df):
    X, y = df[FITUR_ML], df["is_canceled"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = DecisionTreeClassifier(max_depth=5, random_state=42).fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    imp = pd.Series(model.feature_importances_, index=FITUR_ML).sort_values()
    return acc, imp


df_all = load_data()

st.sidebar.header("Filter")
hotels = st.sidebar.multiselect(
    "Tipe hotel", sorted(df_all["hotel"].unique()), default=sorted(df_all["hotel"].unique())
)
segments = st.sidebar.multiselect(
    "Segmen pasar",
    sorted(df_all["market_segment"].unique()),
    default=sorted(df_all["market_segment"].unique()),
)
pakai_parkir = st.sidebar.checkbox(
    "Sertakan permintaan parkir di skor keterlibatan",
    value=True,
    help="Parkir berpotensi bias karena kemungkinan hanya tercatat untuk tamu yang benar-benar datang.",
)

df = df_all[df_all["hotel"].isin(hotels) & df_all["market_segment"].isin(segments)]
if df.empty:
    st.warning("Tidak ada data untuk filter yang dipilih.")
    st.stop()

st.title("Analisis Pembatalan Pemesanan Hotel")
st.caption("Dataset: Hotel Booking Demand (setelah cleaning). Gunakan filter di sidebar untuk menelusuri data.")

lost_total = df.loc[df["is_canceled"] == 1, "revenue"].sum()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total pemesanan", f"{len(df):,}")
c2.metric("Tingkat pembatalan", f"{df['is_canceled'].mean() * 100:.1f}%")
c3.metric("Potensi revenue hilang", f"{lost_total / 1e6:.2f} juta")
c4.metric("Rata-rata lead time", f"{df['lead_time'].mean():.0f} hari")

tab1, tab2, tab3 = st.tabs(
    ["1. Keterlibatan Tamu", "2. Revenue Hilang per Segmen", "3. Machine Learning (Opsional)"]
)

with tab1:
    st.subheader("Apakah semakin aktif tamu berinteraksi dengan hotel, semakin kecil peluang mereka membatalkan?")
    skor = (df["total_of_special_requests"] > 0).astype(int) + (df["booking_changes"] > 0).astype(int)
    if pakai_parkir:
        skor = skor + (df["required_car_parking_spaces"] > 0).astype(int)
    eng = (
        df.assign(skor=skor)
        .groupby("skor")["is_canceled"]
        .agg(cancel_rate="mean", jumlah="count")
        .reset_index()
    )
    eng["cancel_rate"] *= 100
    avg = df["is_canceled"].mean() * 100

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=eng, x="skor", y="cancel_rate", color="#4C72B0", ax=ax)
    ax.axhline(avg, color="red", ls="--", label=f"Rata-rata ({avg:.1f}%)")
    for i, r in enumerate(eng.itertuples()):
        ax.text(i, r.cancel_rate + 0.8, f"{r.cancel_rate:.1f}%\n(n={r.jumlah:,})", ha="center")
    ax.set_xlabel("Skor keterlibatan")
    ax.set_ylabel("Tingkat pembatalan (%)")
    ax.set_ylim(0, max(eng["cancel_rate"].max() + 10, avg + 10))
    ax.legend()
    st.pyplot(fig)

    st.markdown(
        """
Ringkasan insight (seluruh data):
- Cancel rate turun dari 39,7% (skor 0) ke 22,8% (skor 1) dan 10,7% (skor 2), dibanding rata-rata 27,5%.
- Tamu yang berinteraksi dengan hotel (special request, ubah pesanan) lebih berkomitmen untuk datang.
- Rekomendasi: dorong tamu mengisi special request sejak booking dan beri pengingat khusus untuk tamu tanpa interaksi.
- Catatan: ini hubungan, bukan sebab-akibat.
"""
    )

with tab2:
    st.subheader("Segmen pasar mana yang menyebabkan potensi kehilangan pendapatan terbesar akibat pembatalan?")
    lost = df[df["is_canceled"] == 1].groupby("market_segment")["revenue"].sum()
    rate = df.groupby("market_segment")["is_canceled"].mean() * 100
    seg = (
        pd.DataFrame({"revenue_lost": lost, "cancel_rate": rate})
        .fillna(0)
        .sort_values("revenue_lost", ascending=False)
    )
    seg["share_lost_%"] = seg["revenue_lost"] / max(seg["revenue_lost"].sum(), 1) * 100

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    sns.barplot(x=seg["revenue_lost"] / 1e6, y=seg.index, color="#C44E52", ax=axes[0])
    axes[0].set_title("Potensi pendapatan hilang (juta)")
    axes[0].set_xlabel("Revenue hilang (juta)")
    axes[0].set_ylabel("Segmen pasar")
    sns.barplot(x=seg["cancel_rate"], y=seg.index, color="#4C72B0", ax=axes[1])
    axes[1].set_title("Tingkat pembatalan (%)")
    axes[1].set_xlabel("Cancel rate (%)")
    plt.tight_layout()
    st.pyplot(fig)

    with st.expander("Lihat tabel"):
        st.dataframe(seg.round(1))

    st.markdown(
        """
**Ringkasan insight (seluruh data):**
- Online TA menyumbang 81,0% dari total potensi revenue hilang dengan cancel rate 35,4%, lebih dari dua kali Direct (14,7%) dan Offline TA/TO (14,8%).
- Cancel rate tinggi belum tentu paling merugikan: Groups (27,1%) hanya menyumbang 2,7% karena volumenya kecil.
- Rekomendasi: fokuskan pencegahan pembatalan (deposit, pengingat) di kanal Online TA dan perkuat pemesanan langsung.
"""
    )

with tab3:
    st.subheader("Faktor apa yang paling berpengaruh terhadap pembatalan?")
    acc, imp = train_model(df_all)
    st.metric("Akurasi Decision Tree (max_depth=5)", f"{acc * 100:.1f}%")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    imp.plot(kind="barh", color="#55A868", ax=ax)
    ax.set_xlabel("Feature importance")
    st.pyplot(fig)

    st.markdown(
        """
**Interpretasi:** model hanya dipakai untuk mendukung insight. Lead time menjadi faktor terpenting,
diikuti special request, ADR, riwayat pembatalan, dan perubahan pesanan. Lama menginap hampir tidak berpengaruh.
"""
    )
