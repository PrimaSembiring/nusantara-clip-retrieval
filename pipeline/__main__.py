# Perintah terminal M4: python -m pipeline <perintah>
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # sebelum torch ter-import (determinisme encoder di GPU)

import argparse
import json

from .config import ATRIBUSI


def main(argv=None) -> int:
    from . import prediksi as pr
    p = argparse.ArgumentParser(prog="python -m pipeline", description="Pipeline M4 (V3 seed 0). Atribusi data: " + ATRIBUSI)
    sub = p.add_subparsers(dest="perintah", required=True)
    sub.add_parser("info", help="lingkungan dan sidik bobot V3")
    v = sub.add_parser("verifikasi", help="bukti identik (a)-(d) -> results/m4/verifikasi_identik.json")
    v.add_argument("--bagian", nargs="+", choices=["a", "b", "c", "d"], default=["a", "b", "c", "d"])
    sub.add_parser("split", help="random vs grouped split (rencana harus sudah dibekukan) -> results/m4/split_*.csv")
    sub.add_parser("leakage", help="pemeriksaan leakage akhir (aturan harus sudah dibekukan) -> results/m4/leakage_*")
    sub.add_parser("dryrun", help="dry-run skrip prediksi di DEV, 4 arah (test tidak disentuh) -> results/m4/dryrun_dev.json")
    q = sub.add_parser("prediksi", help="SATU KALI: prediksi test privat (TIDAK dijalankan di repo)")
    q.add_argument("--test-dir", required=True, help="folder bundle test (wajib; repo tidak memuatnya)")
    q.add_argument("--k", type=int, default=pr.K_TEST)
    q.add_argument("--kolom", default=",".join(pr.KOLOM_PENGAJUAN), help="4 nama kolom, urut: arah,query,rank,hasil")
    q.add_argument("--nama", default=pr.NAMA_PENGAJUAN)
    q.add_argument("--arah", nargs="+", default=["teks_ID->gambar"], choices=list(pr.ARAH_DIDUKUNG))
    ah = sub.add_parser("audit-hash-test", help="hash gambar train/val <-> test, HANYA sesudah prediksi dibekukan")
    ah.add_argument("--test-dir", required=True)
    args = p.parse_args(argv)

    from .verifikasi import siapkan_data, jalankan_verifikasi
    if args.perintah == "info":
        from .sistem import info_lingkungan, sidik_bobot, muat_konfig_v3, skala_v3
        print(json.dumps({"lingkungan": info_lingkungan(), "sidik_bobot": sidik_bobot(),
                          "konfigurasi_V3": muat_konfig_v3()["V3"], "skala_softmax": skala_v3()},
                         indent=2, ensure_ascii=False))
        return 0
    if args.perintah == "verifikasi":
        lap = jalankan_verifikasi(tuple(args.bagian))
        print("SEMUA LOLOS" if lap["semua_lolos"] else "ADA YANG TIDAK IDENTIK: lihat results/m4/verifikasi_identik.json")
        return 0 if lap["semua_lolos"] else 1
    if args.perintah == "split":
        from .protokol import jalankan_random_vs_grouped
        jalankan_random_vs_grouped(siapkan_data())
        return 0
    if args.perintah == "leakage":
        from .leakage import audit_leakage, bandingkan_dengan_peran1
        audit_leakage(siapkan_data())
        bandingkan_dengan_peran1()
        return 0
    if args.perintah == "dryrun":
        return 0 if pr.dry_run_dev(siapkan_data())["laporan"]["lolos"] else 1
    if args.perintah == "prediksi":
        kolom = tuple(args.kolom.split(","))
        assert len(kolom) == 4, "--kolom harus 4 nama"
        pr.prediksi_test(args.test_dir, args.k, kolom, args.nama, tuple(args.arah))
        return 0
    if args.perintah == "audit-hash-test":
        pr.audit_hash_test(args.test_dir)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
