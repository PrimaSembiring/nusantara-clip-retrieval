import hashlib
import numpy as np
import pandas as pd
from .config import DEV_PERSEN, HASIL_M2
from .data import _kolom_norm

def hash_mod100(c):
    return int(hashlib.md5(c.encode("utf-8")).hexdigest()[:8], 16) % 100

# M4: aturan dev split murni (= buat_dev_split di pipeline.py resmi). Tanpa berkas, tanpa bilangan acak.
def aturan_dev_split(d, persen=DEV_PERSEN):
    """kunci = norm(caption_id); h = int(md5(kunci)[:8], 16) % 100; h < persen -> dev, selain itu latih.
    Caption ID identik (setelah norm) selalu jatuh di bagian yang sama."""
    split = pd.DataFrame({"image_id": d["image_id"].values,
                          "hash_mod_100": _kolom_norm(d, "caption_id").map(hash_mod100).values})
    split["bagian"] = np.where(split["hash_mod_100"] < persen, "dev", "latih")
    return split

# dev splitnya (M2): aturan + tulis/cocokkan berkas
def buat_dev_split(train, p_split, dev_persen=DEV_PERSEN):
    """Mengembalikan (split, idx_latih, idx_dev, tumpang).
    p_split ditulis sekali lalu dikunci: run berikutnya hanya mencocokkan dengan aturan."""
    split = aturan_dev_split(train, dev_persen)

    if p_split.exists():
        lama = pd.read_csv(p_split)
        assert lama[["image_id", "bagian"]].equals(split[["image_id", "bagian"]]), "dev_split.csv berbeda dari aturan"
        print("dev_split.csv cocok dengan aturan")
    else:
        split.to_csv(p_split, index=False)
        print("dev_split.csv ditulis")

    is_dev = (split["bagian"] == "dev").values
    idx_latih, idx_dev = np.where(~is_dev)[0], np.where(is_dev)[0]

    tumpang = set(train["cap_id_n"].values[idx_latih]) & set(train["cap_id_n"].values[idx_dev])
    assert not tumpang, "ada caption ID identik di latih dan dev"
    return split, idx_latih, idx_dev, tumpang

# M4: dev split M2 dari berkas tetap, dicocokkan lagi dengan aturannya (= muat_dev_split_m2 resmi)
def muat_dev_split_m2(train):
    split = pd.read_csv(HASIL_M2 / "dev_split.csv")
    aturan = aturan_dev_split(train)
    assert (split["image_id"].values == train["image_id"].values).all(), "urutan image_id dev_split.csv beda dengan train.csv"
    assert (split["bagian"].values == aturan["bagian"].values).all(), "dev_split.csv berbeda dari aturan"
    is_dev = (aturan["bagian"] == "dev").values
    idx_latih, idx_dev = np.where(~is_dev)[0], np.where(is_dev)[0]
    cap = _kolom_norm(train, "caption_id").values
    assert not set(cap[idx_latih]) & set(cap[idx_dev]), "ada caption ID identik di latih dan dev"
    return idx_latih, idx_dev
