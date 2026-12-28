"""Mengubah artefak pickle hasil pelatihan menjadi format yang dipakai aplikasi.

Pickle terikat pada versi scikit-learn dan XGBoost yang membuatnya, dan bisa
menjalankan kode saat dibuka. Hasil konversi hanya berisi angka: model dalam
format UBJSON bawaan XGBoost dan pusat zona dalam JSON.

Jalankan hanya setelah melatih ulang model:

    uv run --no-project --python 3.13 --with numpy==2.1.3 \
        --with scikit-learn==1.7.2 --with xgboost==3.0.5 \
        python scripts/konversi_model.py
"""

import json
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "riset" / "artefak-asli"
TARGET = ROOT / "artifacts"


def main() -> None:
    with open(SOURCE / "XGBoost_model.pkl", "rb") as file:
        booster = pickle.load(file).get_booster()
    with open(SOURCE / "kmeans_model.pkl", "rb") as file:
        kmeans = pickle.load(file)

    booster.save_model(TARGET / "duration_model.ubj")
    centers = [[float(lat), float(lon)] for lat, lon in kmeans.cluster_centers_]
    (TARGET / "zone_centers.json").write_text(
        json.dumps({"columns": ["latitude", "longitude"], "centers": centers}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"{booster.num_boosted_rounds()} pohon dan {len(centers)} zona disimpan di {TARGET}")
    print(f"Jumlah baris saat pelatihan zona: {len(kmeans.labels_) // 2:,}")


if __name__ == "__main__":
    main()
