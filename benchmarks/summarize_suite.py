#!/usr/bin/env python3
"""Summarize a tagged benchmark.py suite run (results/<TAG>/*.json) into SUITE.md and plots.

    python benchmarks/summarize_suite.py results/vajra-search-0.3

Writes <dir>/SUITE.md (per-dataset tables, Wikipedia scaling tables, vajra-search A/B
check) and, if matplotlib is installed, <dir>/wiki_scaling.png. Reads only the lexical
benchmark.py outputs (beir-*.json, wiki-*.json, and any other benchmark.py JSON); hybrid-*.json
files from benchmark_hybrid.py are skipped.
"""
import argparse
import json
import math
import re
from pathlib import Path

ENGINE_ORDER = ["vajra-search", "vajra-search-parallel", "vajra-search-legacy", "vajra", "vajra-parallel",
                "bm25s", "bm25s-parallel", "tantivy", "pyserini", "rank-bm25"]


def load(dirpath: Path):
    datasets = []
    for f in sorted(dirpath.glob("*.json")):
        if f.name.startswith("hybrid-") or f.name == "environment.json":
            continue
        try:
            data = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        for d in data.get("datasets", []):
            d["_file"] = f.name
            datasets.append(d)
    return datasets


def engine_key(name):
    return (ENGINE_ORDER.index(name) if name in ENGINE_ORDER else len(ENGINE_ORDER), name)


def fmt(x, digits=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:,.{digits}f}"


def build_cell(r):
    if r.get("index_loaded"):
        return "(cached)"
    d = r.get("build_detail") or {}
    s = fmt(r["build_time_s"])
    if "index_s" in d:
        s += f" ({fmt(d['index_s'])} index, {d.get('threads', '?')} thr)"
    return s


def wiki_size(name):
    m = re.match(r"Wikipedia/(\d+)([KM])", name)
    if not m:
        return None
    return int(m.group(1)) * (1_000 if m.group(2) == "K" else 1_000_000)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    a = ap.parse_args()
    datasets = load(a.dir)
    if not datasets:
        raise SystemExit(f"no benchmark.py results in {a.dir}")

    env = {}
    if (a.dir / "environment.json").exists():
        env = json.loads((a.dir / "environment.json").read_text())

    md = [f"# Lexical suite: {a.dir.name}", ""]
    if env:
        pk = env.get("packages", {})
        md.append(f"git {env.get('git_sha', '?')[:9]} ({env.get('git_branch', '?')}), Python {env.get('python', '?')}, "
                  f"{env.get('machine', '?')}, {env.get('cpu_count', '?')} CPUs, workers {env.get('workers', '?')}, "
                  f"vajra-search threads {env.get('vajra_search_threads') or 'all'}. Packages: "
                  + ", ".join(f"{k} {v}" for k, v in pk.items() if v) + ".")
        md.append("")
    md += ["Build = seconds to build the index from the loaded corpus (for vajra-search: Python lists to Rust "
           "strings plus the Rust index build, shown separately). Single = mean latency of one query; "
           "Batch QPS = all queries in one batch call. nDCG/recall/MRR at 10, binary relevance.", ""]

    # ---- per-dataset tables
    for d in sorted(datasets, key=lambda d: (wiki_size(d["dataset"]) or 0, d["dataset"])):
        md += [f"## {d['dataset']}  ({d['corpus_size']:,} docs, {d['num_queries']} queries)", "",
               "| Engine | Build s | Single ms (p50 / p95) | QPS | Batch QPS | nDCG@10 | Recall@10 | MRR |",
               "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for r in sorted(d["results"], key=lambda r: engine_key(r["engine"])):
            md.append(f"| {r['engine']} | {build_cell(r)} | {fmt(r['avg_latency_ms'], 3)} "
                      f"({fmt(r['p50_latency_ms'], 3)} / {fmt(r['p95_latency_ms'], 3)}) | {fmt(r['queries_per_sec'], 0)} "
                      f"| {fmt(r.get('batch_qps'), 0)} | {fmt(r['ndcg_at_10'], 1)} | {fmt(r['recall_at_10'], 1)} "
                      f"| {fmt(r['mrr'], 1)} |")
        # A/B: new vs legacy engine should rank the same (up to tie order)
        by = {r["engine"]: r for r in d["results"]}
        if "vajra-search" in by and "vajra-search-legacy" in by:
            n, l = by["vajra-search"], by["vajra-search-legacy"]
            dn = n["ndcg_at_10"] - l["ndcg_at_10"]
            speed_b = l["build_time_s"] / n["build_time_s"] if n["build_time_s"] else float("nan")
            speed_q = l["avg_latency_ms"] / n["avg_latency_ms"] if n["avg_latency_ms"] else float("nan")
            md += ["", f"A/B vajra-search vs legacy: build {speed_b:.1f}x faster, single query {speed_q:.1f}x faster, "
                   f"nDCG@10 difference {dn:+.2f} (expected ~0: same scores, only tie order may differ)."]
        md.append("")

    # ---- Wikipedia scaling
    wiki = sorted([d for d in datasets if wiki_size(d["dataset"])], key=lambda d: wiki_size(d["dataset"]))
    if len(wiki) > 1:
        sizes = [wiki_size(d["dataset"]) for d in wiki]
        engines = sorted({r["engine"] for d in wiki for r in d["results"]}, key=engine_key)
        cell = {(r["engine"], wiki_size(d["dataset"])): r for d in wiki for r in d["results"]}
        head = "| Engine | " + " | ".join(f"{s // 1000:,}k" if s < 1_000_000 else f"{s // 1_000_000}M" for s in sizes) + " |"
        sep = "|---|" + "---:|" * len(sizes)
        for title, key, digits in [("Build time (s)", "build_time_s", 1), ("Single-query mean latency (ms)", "avg_latency_ms", 3),
                                   ("Batch QPS", "batch_qps", 0), ("Recall@10 (title/fragment queries)", "recall_at_10", 1)]:
            md += [f"## Wikipedia: {title}", "", head, sep]
            for e in engines:
                md.append(f"| {e} | " + " | ".join(fmt(cell[(e, s)].get(key), digits) if (e, s) in cell else "-" for s in sizes) + " |")
            md.append("")

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#8e6ad8", "#666666", "#1a64b8", "#bd4a10", "#0e7a5f"]
            fig, axes = plt.subplots(1, 3, figsize=(18, 5.4), facecolor="#ffffff")
            fig.subplots_adjust(wspace=0.28, left=0.05, right=0.98, top=0.85, bottom=0.14)
            fig.suptitle(f"Wikipedia scaling, lexical engines ({a.dir.name})", x=0.05, ha="left", fontsize=13)
            for ax, (title, key, log) in zip(axes, [("Build time (s)", "build_time_s", True),
                                                    ("Single-query mean latency (ms)", "avg_latency_ms", True),
                                                    ("Batch QPS", "batch_qps", True)]):
                for i, e in enumerate(engines):
                    xs = [s for s in sizes if (e, s) in cell and cell[(e, s)].get(key)]
                    if not xs:
                        continue
                    ax.plot(xs, [cell[(e, s)][key] for s in xs], marker="o", lw=2, ms=5,
                            color=palette[i % len(palette)], label=e,
                            ls="--" if e in ("vajra-search-legacy", "vajra", "vajra-parallel") else "-")
                ax.set_xscale("log")
                if log:
                    ax.set_yscale("log")
                ax.set_title(title, loc="left", fontsize=11)
                ax.set_xlabel("documents (log)")
                ax.grid(True, color="#e6e6e6")
                for sp in ("top", "right"):
                    ax.spines[sp].set_visible(False)
                ax.legend(fontsize=7, frameon=False)
            png = a.dir / "wiki_scaling.png"
            fig.savefig(png, dpi=140)
            md += [f"![Wikipedia scaling]({png.name})", ""]
        except ImportError:
            md += ["(install matplotlib for wiki_scaling.png)", ""]

    out = a.dir / "SUITE.md"
    out.write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
