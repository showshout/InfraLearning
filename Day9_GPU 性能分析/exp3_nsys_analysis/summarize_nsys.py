#!/usr/bin/env python
"""解析 nsys 导出的 sqlite，按 NVTX range 统计 GPU kernel 时间与 launch API 开销。"""

from __future__ import annotations

import argparse
import pathlib
import sqlite3
import statistics

import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from _common import format_markdown_table, save_csv  # noqa: E402


def table_exists(conn: sqlite3.Connection, name: str) -> bool:
    cur = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name=?", (name,)
    )
    return cur.fetchone() is not None


def columns(conn: sqlite3.Connection, table: str) -> list[str]:
    return [r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sqlite", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()

    conn = sqlite3.connect(args.sqlite)

    # ---- KERNEL 表 ----
    ker_cols = columns(conn, "CUPTI_ACTIVITY_KIND_KERNEL")
    # 不同版本列名略有差异，做兼容处理
    start_col = "start" if "start" in ker_cols else "start_ns"
    end_col = "end" if "end" in ker_cols else "end_ns"
    dur_col = "end" if "end" in ker_cols else "end_ns"
    name_col = "shortName" if "shortName" in ker_cols else "demangledName"
    assert {"start", "end", "demangledName"} & set(ker_cols), ker_cols

    kernel_rows = conn.execute(
        f"""
        SELECT k.{start_col}, k.{end_col}, s.value AS name
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON k.{name_col} = s.id
        ORDER BY k.{start_col}
        """
    ).fetchall()
    # 时间单位：ns
    kernels = [
        {"start_ns": r[0], "end_ns": r[1], "name": r[2], "dur_us": (r[1] - r[0]) / 1e3}
        for r in kernel_rows
    ]

    # ---- launch API（runtime / driver 表） ----
    launch_events: list[dict] = []
    for tbl, key in [
        ("CUPTI_ACTIVITY_KIND_RUNTIME", "runtime"),
        ("CUPTI_ACTIVITY_KIND_DRIVER", "driver"),
    ]:
        if not table_exists(conn, tbl):
            continue
        cols = columns(conn, tbl)
        if "start" not in cols or "end" not in cols:
            continue
        rows = conn.execute(
            f"""
            SELECT a.start, a.end, s.value AS name
            FROM {tbl} a JOIN StringIds s ON a.nameId = s.id
            WHERE s.value LIKE '%Launch%' OR s.value LIKE '%cudaLaunch%'
            ORDER BY a.start
            """
        ).fetchall()
        for start, end, name in rows:
            launch_events.append(
                {"start_ns": start, "end_ns": end, "name": name, "dur_us": (end - start) / 1e3}
            )

    def pct(values: list[float], p: float) -> float:
        vals = sorted(values)
        if not vals:
            return 0.0
        idx = min(len(vals) - 1, max(0, int(round(p * (len(vals) - 1)))))
        return vals[idx]

    api_by_name: dict[str, list[float]] = {}
    for ev in launch_events:
        api_by_name.setdefault(ev["name"], []).append(ev["dur_us"])
    api_rows = []
    for name, durs in sorted(api_by_name.items()):
        api_rows.append(
            {
                "api": name,
                "count": len(durs),
                "median_us": round(statistics.median(durs), 2),
                "p90_us": round(pct(durs, 0.9), 2),
                "max_us": round(max(durs), 2),
            }
        )

    # ---- NVTX 表 ----
    nvtx_ranges: list[dict] = []
    if table_exists(conn, "NVTX_EVENTS"):
        # NVTX range 的文本直接存储在 NVTX_EVENTS.text 字段
        rows = conn.execute(
            """
            SELECT start, end, text
            FROM NVTX_EVENTS
            WHERE end IS NOT NULL AND text IS NOT NULL
            ORDER BY start
            """
        ).fetchall()
        for start, end, text in rows:
            inside = [k for k in kernels if k["start_ns"] >= start and k["end_ns"] <= end]
            total_us = sum(k["dur_us"] for k in inside)
            dur_us = (end - start) / 1e3
            launches = [e for e in launch_events if e["start_ns"] >= start and e["end_ns"] <= end]
            launch_us = [e["dur_us"] for e in launches]
            nvtx_ranges.append(
                {
                    "range": text,
                    "h_range_us": round(dur_us, 2),
                    "kernel_count": len(inside),
                    "kernel_us_total": round(total_us, 2),
                    "kernel_us_avg": round(total_us / len(inside), 2) if inside else 0.0,
                    "gpu_busy_pct": round(100.0 * total_us / dur_us, 1) if dur_us > 0 else 0.0,
                    "cpu_launch_median_us": round(statistics.median(launch_us), 2) if launch_us else 0.0,
                    "cpu_launch_sum_us": round(sum(launch_us), 2),
                }
            )

    # ---- kernel 汇总（按名字） ----
    by_name: dict[str, list[float]] = {}
    for k in kernels:
        by_name.setdefault(k["name"], []).append(k["dur_us"])
    kern_summary = []
    for name, durs in sorted(by_name.items(), key=lambda kv: -sum(kv[1])):
        short = name if len(name) <= 80 else name[:77] + "..."
        kern_summary.append(
            {
                "kernel": short,
                "count": len(durs),
                "total_us": round(sum(durs), 2),
                "avg_us": round(statistics.mean(durs), 2),
                "median_us": round(statistics.median(durs), 2),
                "min_us": round(min(durs), 2),
                "max_us": round(max(durs), 2),
            }
        )

    md = ["# Nsight Systems 分析摘要\n"]
    md.append(f"- 采集到的 GPU kernel 总数：{len(kernels)}（warmup 与正式实验均包含）\n")
    md.append("## 1. 按 NVTX Range 统计\n\n")
    md.append(format_markdown_table(nvtx_ranges))
    md.append("\n> `h_range_us`：NVTX range 的墙钟时长；`gpu_busy_pct`：range 内 kernel 累计时间 / range 时长。\n")
    md.append("\n## 2. 按 Kernel 名称汇总\n\n")
    md.append(format_markdown_table(kern_summary))
    md.append("\n## 3. Launch API 开销（CPU 侧）\n\n")
    md.append(format_markdown_table(api_rows))
    md.append(
        "\n> 注意：`cudaLaunchKernel` 的 max 包含首次调用时的库/模块懒加载（Warmup 中可达毫秒级），"
        "稳态开销看 `median_us`。CPU 侧 Python wrapper（参数处理、torch.empty 分配等）的开销"
        "不在这张表里，但会体现在 NVTX range 的墙钟时间与 `gpu_busy_pct` 上。\n"
    )

    (args.out / "nsys_summary.md").write_text("\n".join(md), encoding="utf-8")
    save_csv(args.out / "nsys_nvtx_ranges.csv", nvtx_ranges)
    save_csv(args.out / "nsys_kernel_summary.csv", kern_summary)
    save_csv(args.out / "nsys_api_summary.csv", api_rows)

    print("\n".join(md))
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
