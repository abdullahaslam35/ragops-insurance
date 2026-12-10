"""Generate comparison graphs from Locust CSV and Ragas evaluation CSV results."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def plot_locust_results(results_dir: Path, out_dir: Path) -> None:
    files = sorted(results_dir.glob("r*_u*_stats.csv"))
    if not files:
        print(f"No Locust stats CSVs found in {results_dir}")
        return
    rows = []
    for f in files:
        parts = f.stem.split("_")
        replicas = int(parts[0].lstrip("r"))
        users = int(parts[1].lstrip("u"))
        df = pd.read_csv(f)
        agg = df[df["Name"] == "Aggregated"]
        if agg.empty:
            continue
        r = agg.iloc[0]
        rows.append({
            "replicas": replicas,
            "users": users,
            "rps": float(r.get("Requests/s", 0)),
            "avg_ms": float(r.get("Average Response Time", 0)),
            "p95_ms": float(r.get("95%", 0)),
        })
    if not rows:
        return
    summary = pd.DataFrame(rows).sort_values(["replicas", "users"])
    out_dir.mkdir(parents=True, exist_ok=True)

    for metric, ylabel, fname in [
        ("rps", "Throughput (Requests/s)", "locust_throughput.png"),
        ("p95_ms", "P95 Latency (ms)", "locust_p95_latency.png"),
    ]:
        plt.figure(figsize=(8, 5))
        for rep, grp in summary.groupby("replicas"):
            plt.plot(grp["users"], grp[metric], marker="o", label=f"{rep} replica(s)")
        plt.xlabel("Concurrent Users")
        plt.ylabel(ylabel)
        plt.title(f"Horizontal Scaling: {ylabel}")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / fname, dpi=150)
        plt.close()
        print(f"Saved {out_dir / fname}")


def plot_eval_results(eval_csv: Path, out_dir: Path) -> None:
    if not eval_csv.exists():
        print(f"No evaluation CSV found at {eval_csv}")
        return
    df = pd.read_csv(eval_csv)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    df.groupby("category")["latency_s"].mean().plot(kind="bar", color="#1D4ED8")
    plt.ylabel("Avg Latency (s)")
    plt.title("Average Query Latency by Question Category")
    plt.tight_layout()
    plt.savefig(out_dir / "eval_latency_by_category.png", dpi=150)
    plt.close()
    print(f"Saved {out_dir / 'eval_latency_by_category.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--locust-dir", default="tests/load/results")
    parser.add_argument("--eval-csv", default="datasets/evaluation/results.csv")
    parser.add_argument("--out-dir", default="docs/graphs")
    args = parser.parse_args()
    plot_locust_results(Path(args.locust_dir), Path(args.out_dir))
    plot_eval_results(Path(args.eval_csv), Path(args.out_dir))
