#!/usr/bin/env python3
"""
Benchmark Format File: CSV vs Parquet vs ORC vs Avro
Membandingkan ukuran file, kecepatan tulis, kecepatan baca (full & column pruning),
serta kecepatan operasi filter + agregasi.
"""

import json
import os
import time
from pathlib import Path

try:
    import tzdata
    os.environ.setdefault("TZDIR", str(Path(tzdata.__file__).parent / "zoneinfo"))
except ImportError:
    pass

import fastavro
import matplotlib.pyplot as plt
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pa_csv
import pyarrow.orc as pa_orc
import pyarrow.parquet as pa_pq

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
SOURCE_DIR = BASE_DIR.parent / "2_DuckDB_CSV_vs_Parquet"

AVRO_SCHEMA = {
    "type": "record",
    "name": "EmployeeRecord",
    "fields": [
        {"name": "id", "type": "long"},
        {"name": "name", "type": "string"},
        {"name": "email", "type": "string"},
        {"name": "age", "type": "int"},
        {"name": "salary", "type": "double"},
        {"name": "department", "type": "string"},
        {"name": "join_date", "type": "string"},
        {"name": "is_active", "type": "string"},
        {"name": "rating", "type": "double"},
        {"name": "description", "type": "string"},
    ],
}
PARSED_AVRO_SCHEMA = fastavro.parse_schema(AVRO_SCHEMA)


def format_size_mb(num_bytes: int) -> float:
    return round(num_bytes / (1024 * 1024), 2)


def load_source_table(csv_path: Path) -> tuple[pa.Table, pd.DataFrame, list[dict]]:
    table = pa_csv.read_csv(csv_path)
    df = table.to_pandas()
    # Ensure string types match Avro schema cleanly
    df["is_active"] = df["is_active"].astype(str).str.lower()
    df["join_date"] = df["join_date"].astype(str)
    records = df.to_dict(orient="records")
    # Rebuild Arrow table with consistent schema
    arrow_schema = pa.schema([
        ("id", pa.int64()),
        ("name", pa.string()),
        ("email", pa.string()),
        ("age", pa.int32()),
        ("salary", pa.float64()),
        ("department", pa.string()),
        ("join_date", pa.string()),
        ("is_active", pa.string()),
        ("rating", pa.float64()),
        ("description", pa.string()),
    ])
    table = pa.Table.from_pandas(df, schema=arrow_schema, preserve_index=False)
    return table, df, records


def benchmark_write(df: pd.DataFrame, table: pa.Table, records: list[dict], out_prefix: Path) -> dict[str, dict]:
    paths = {
        "CSV": Path(f"{out_prefix}.csv"),
        "Parquet": Path(f"{out_prefix}.parquet"),
        "ORC": Path(f"{out_prefix}.orc"),
        "Avro": Path(f"{out_prefix}.avro"),
    }
    timings = {}

    # CSV
    t0 = time.perf_counter()
    pa_csv.write_csv(table, paths["CSV"])
    timings["CSV"] = time.perf_counter() - t0

    # Parquet (ZSTD)
    t0 = time.perf_counter()
    pa_pq.write_table(table, paths["Parquet"], compression="zstd")
    timings["Parquet"] = time.perf_counter() - t0

    # ORC (ZSTD)
    t0 = time.perf_counter()
    pa_orc.write_table(table, paths["ORC"], compression="zstd")
    timings["ORC"] = time.perf_counter() - t0

    # Avro (deflate)
    t0 = time.perf_counter()
    with open(paths["Avro"], "wb") as f:
        fastavro.writer(f, PARSED_AVRO_SCHEMA, records, codec="deflate")
    timings["Avro"] = time.perf_counter() - t0

    results = {}
    csv_size = paths["CSV"].stat().st_size
    for fmt, p in paths.items():
        sz = p.stat().st_size
        results[fmt] = {
            "path": str(p),
            "size_bytes": sz,
            "size_mb": format_size_mb(sz),
            "compression_vs_csv": round(csv_size / sz, 2) if sz else 0,
            "write_sec": round(timings[fmt], 4),
        }
    return results


def benchmark_reads(paths: dict[str, str]) -> dict[str, dict]:
    res = {}

    # 1. CSV
    t0 = time.perf_counter()
    df_full = pa_csv.read_csv(paths["CSV"]).to_pandas()
    full_t = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = pa_csv.read_csv(
        paths["CSV"],
        convert_options=pa_csv.ConvertOptions(include_columns=["department", "salary"]),
    ).to_pandas()
    pruned_t = time.perf_counter() - t0

    t0 = time.perf_counter()
    df_q = pa_csv.read_csv(
        paths["CSV"],
        convert_options=pa_csv.ConvertOptions(include_columns=["age", "is_active", "department", "salary"]),
    ).to_pandas()
    _ = df_q[(df_q["age"] > 30) & (df_q["is_active"] == "true")].groupby("department")["salary"].agg(["mean", "count"])
    agg_t = time.perf_counter() - t0
    res["CSV"] = {"full_read_sec": round(full_t, 4), "pruned_read_sec": round(pruned_t, 4), "filter_agg_sec": round(agg_t, 4), "rows": len(df_full)}

    # 2. Parquet
    t0 = time.perf_counter()
    df_full = pa_pq.read_table(paths["Parquet"]).to_pandas()
    full_t = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = pa_pq.read_table(paths["Parquet"], columns=["department", "salary"]).to_pandas()
    pruned_t = time.perf_counter() - t0

    t0 = time.perf_counter()
    df_q = pa_pq.read_table(
        paths["Parquet"],
        columns=["age", "is_active", "department", "salary"],
        filters=[("age", ">", 30), ("is_active", "==", "true")],
    ).to_pandas()
    _ = df_q.groupby("department")["salary"].agg(["mean", "count"])
    agg_t = time.perf_counter() - t0
    res["Parquet"] = {"full_read_sec": round(full_t, 4), "pruned_read_sec": round(pruned_t, 4), "filter_agg_sec": round(agg_t, 4), "rows": len(df_full)}

    # 3. ORC
    t0 = time.perf_counter()
    df_full = pa_orc.read_table(paths["ORC"]).to_pandas()
    full_t = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = pa_orc.read_table(paths["ORC"], columns=["department", "salary"]).to_pandas()
    pruned_t = time.perf_counter() - t0

    t0 = time.perf_counter()
    df_q = pa_orc.read_table(paths["ORC"], columns=["age", "is_active", "department", "salary"]).to_pandas()
    _ = df_q[(df_q["age"] > 30) & (df_q["is_active"] == "true")].groupby("department")["salary"].agg(["mean", "count"])
    agg_t = time.perf_counter() - t0
    res["ORC"] = {"full_read_sec": round(full_t, 4), "pruned_read_sec": round(pruned_t, 4), "filter_agg_sec": round(agg_t, 4), "rows": len(df_full)}

    # 4. Avro (row-oriented, must decode records)
    t0 = time.perf_counter()
    with open(paths["Avro"], "rb") as f:
        df_full = pd.DataFrame.from_records(fastavro.reader(f))
    full_t = time.perf_counter() - t0

    t0 = time.perf_counter()
    with open(paths["Avro"], "rb") as f:
        _ = pd.DataFrame.from_records(
            ({"department": r["department"], "salary": r["salary"]} for r in fastavro.reader(f))
        )
    pruned_t = time.perf_counter() - t0

    t0 = time.perf_counter()
    with open(paths["Avro"], "rb") as f:
        filtered = (
            {"department": r["department"], "salary": r["salary"]}
            for r in fastavro.reader(f)
            if r["age"] > 30 and r["is_active"] == "true"
        )
        df_q = pd.DataFrame.from_records(filtered)
        _ = df_q.groupby("department")["salary"].agg(["mean", "count"])
    agg_t = time.perf_counter() - t0
    res["Avro"] = {"full_read_sec": round(full_t, 4), "pruned_read_sec": round(pruned_t, 4), "filter_agg_sec": round(agg_t, 4), "rows": len(df_full)}

    return res


def generate_charts(summary: dict, out_png: Path) -> None:
    formats = ["CSV", "Parquet", "ORC", "Avro"]
    colors = ["#ef4444", "#3b82f6", "#10b981", "#f59e0b"]

    # Plot using the largest dataset available (e.g. 500k)
    ds_key = "500k" if "500k" in summary else list(summary.keys())[-1]
    data = summary[ds_key]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(f"Benchmark Format File: CSV vs Parquet vs ORC vs Avro ({ds_key} rows)", fontsize=14, fontweight="bold")

    metrics = [
        ("size_mb", "Ukuran File (MB) - Lebih Kecil Lebih Baik", "MB", axes[0, 0]),
        ("write_sec", "Waktu Tulis / Write (detik)", "Detik", axes[0, 1]),
        ("pruned_read_sec", "Column Pruning Read (2 kolom) (detik)", "Detik", axes[1, 0]),
        ("filter_agg_sec", "Filter + GroupBy Aggregation (detik)", "Detik", axes[1, 1]),
    ]

    for key, title, ylabel, ax in metrics:
        vals = [data[f][key] for f in formats]
        bars = ax.bar(formats, vals, color=colors, edgecolor="#1f2937", linewidth=0.8)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{val:.3f}" if isinstance(val, float) and val < 10 else f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def generate_html_report(summary: dict, out_html: Path) -> None:
    ds_sections = []
    for ds_name, fmts in summary.items():
        rows_html = ""
        for fmt in ["CSV", "Parquet", "ORC", "Avro"]:
            m = fmts[fmt]
            rows_html += f"""
            <tr>
                <td><strong>{fmt}</strong></td>
                <td>{m['size_mb']:.2f} MB</td>
                <td>{m['compression_vs_csv']:.2f}x</td>
                <td>{m['write_sec']:.4f} s</td>
                <td>{m['full_read_sec']:.4f} s</td>
                <td>{m['pruned_read_sec']:.4f} s</td>
                <td>{m['filter_agg_sec']:.4f} s</td>
            </tr>"""
        ds_sections.append(f"""
        <div class="card">
            <h2>Dataset: {ds_name} ({fmts['CSV']['rows']:,} baris)</h2>
            <table>
                <thead>
                    <tr>
                        <th>Format</th>
                        <th>Ukuran File</th>
                        <th>Rasio Kompresi</th>
                        <th>Write Time</th>
                        <th>Full Read</th>
                        <th>Column Pruning (2 Kolom)</th>
                        <th>Filter + GroupBy</th>
                    </tr>
                </thead>
                <tbody>{rows_html}</tbody>
            </table>
        </div>""")

    html = f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8">
<title>Benchmark Format File: CSV vs Parquet vs ORC vs Avro</title>
<style>
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 32px; }}
  .container {{ max-width: 1100px; margin: 0 auto; }}
  h1 {{ color: #38bdf8; margin-bottom: 6px; }}
  .subtitle {{ color: #94a3b8; margin-bottom: 24px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 20px; margin-bottom: 24px; }}
  h2 {{ color: #f8fafc; font-size: 1.15rem; margin-top: 0; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 12px; }}
  th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid #334155; }}
  th {{ color: #38bdf8; font-size: 0.9rem; background: #0f172a; }}
  tr:hover {{ background: #263348; }}
  img {{ width: 100%; border-radius: 8px; border: 1px solid #334155; }}
</style>
</head>
<body>
  <div class="container">
    <h1>Benchmark Format File: CSV vs Parquet vs ORC vs Avro</h1>
    <p class="subtitle">Tugas DABD — Perbandingan Efisiensi Penyimpanan, Kecepatan Tulis, Column Pruning, dan Query Analitik</p>
    {''.join(ds_sections)}
    <div class="card">
      <h2>Visualisasi Perbandingan</h2>
      <img src="benchmark_comparison.png" alt="Benchmark Chart">
    </div>
  </div>
</body>
</html>"""
    out_html.write_text(html, encoding="utf-8")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    datasets = [
        ("100k", SOURCE_DIR / "data_100k.csv"),
        ("500k", SOURCE_DIR / "data_500k.csv"),
    ]

    summary = {}
    report_lines = [
        "=" * 76,
        "BENCHMARK FORMAT FILE: CSV vs PARQUET vs ORC vs AVRO",
        "=" * 76,
        "",
    ]

    for ds_name, csv_src in datasets:
        if not csv_src.exists():
            raise FileNotFoundError(f"Source CSV tidak ditemukan: {csv_src}")

        print(f"[{ds_name}] Loading {csv_src.name}...")
        table, df, records = load_source_table(csv_src)

        print(f"[{ds_name}] Writing CSV, Parquet, ORC, Avro...")
        write_res = benchmark_write(df, table, records, DATA_DIR / f"data_{ds_name}")

        paths = {fmt: write_res[fmt]["path"] for fmt in write_res}
        print(f"[{ds_name}] Benchmarking Reads & Filter+Aggregation...")
        read_res = benchmark_reads(paths)

        merged = {}
        for fmt in ["CSV", "Parquet", "ORC", "Avro"]:
            merged[fmt] = {**write_res[fmt], **read_res[fmt]}
        summary[ds_name] = merged

        report_lines.append(f"DATASET: {ds_name} ({merged['CSV']['rows']:,} baris)")
        report_lines.append("-" * 76)
        report_lines.append(
            f"{'Format':<10} {'Size(MB)':<10} {'Ratio':<8} {'Write(s)':<10} {'FullRd(s)':<11} {'Pruned(s)':<11} {'FiltAgg(s)':<10}"
        )
        for fmt in ["CSV", "Parquet", "ORC", "Avro"]:
            m = merged[fmt]
            report_lines.append(
                f"{fmt:<10} {m['size_mb']:<10.2f} {m['compression_vs_csv']:<8.2f} {m['write_sec']:<10.4f} {m['full_read_sec']:<11.4f} {m['pruned_read_sec']:<11.4f} {m['filter_agg_sec']:<10.4f}"
            )
        report_lines.append("")

    (RESULTS_DIR / "benchmark_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (RESULTS_DIR / "benchmark_report.txt").write_text("\n".join(report_lines), encoding="utf-8")
    generate_charts(summary, RESULTS_DIR / "benchmark_comparison.png")
    generate_html_report(summary, RESULTS_DIR / "report.html")

    print("\n".join(report_lines))
    print(f"Results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
