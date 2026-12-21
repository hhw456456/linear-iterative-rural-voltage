import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator
import numpy as np

from problem_data import get_problems
from solvers import gaussian_elimination, solve_iterative, spectral_radius


TOLERANCES = (1e-3, 1e-4, 1e-5)
INITIAL_VALUES = (("全零", 0.0), ("全一", 1.0))
MAX_ITER = 20000

# 期刊数据图配色（MATLAB 经典科研色系）
COLORS = {
    "blue": "#0072BD",
    "steel": "#2E75B6",
    "orange": "#D95319",
    "amber": "#C68200",
    "purple": "#7E2F8E",
    "green": "#5E9B22",
    "cyan": "#2B8CBE",
    "red": "#A2142F",
    "limit_red": "#C00000",
    "dark": "#1A1A1A",
}

_FONTS_LOADED = False


def cm_to_inch(w_cm, h_cm):
    return (w_cm / 2.54, h_cm / 2.54)


def apply_journal_style(font_size=9.0):
    """配置中文学术期刊绘图样式：四边盒框、朝内刻度、Times New Roman + 宋体。"""
    global _FONTS_LOADED
    if not _FONTS_LOADED:
        font_dir = Path("C:/Windows/Fonts")
        for fname in ("times.ttf", "timesbd.ttf", "timesi.ttf", "simsun.ttc", "simhei.ttf"):
            fpath = font_dir / fname
            if fpath.exists():
                try:
                    fm.fontManager.addfont(str(fpath))
                except Exception:
                    pass
        _FONTS_LOADED = True

    plt.rcParams.update({
        "font.family": ["Times New Roman", "SimSun", "SimHei", "DejaVu Serif"],
        "font.serif": ["Times New Roman", "SimSun", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "font.size": font_size,
        "axes.labelsize": font_size + 0.5,
        "axes.titlesize": font_size + 0.5,
        "xtick.labelsize": font_size - 0.5,
        "ytick.labelsize": font_size - 0.5,
        "legend.fontsize": font_size - 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.minor.size": 1.8,
        "ytick.minor.size": 1.8,
        "xtick.minor.width": 0.55,
        "ytick.minor.width": 0.55,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#000000",
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 320,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_journal_fig(fig, out_path):
    """同时导出高分辨率 PNG 与矢量 PDF。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".png"), dpi=320, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def write_csv(path, fieldnames, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def method_specs(problem):
    specs = [("Jacobi", None), ("GS", None)]
    for w in problem["omegas"]:
        specs.append(("SOR", w))
    return specs


def omega_text(omega):
    return "—" if omega is None else f"{omega:.1f}"


def vector_text(vec):
    return "(" + ", ".join(f"{v:.12g}" for v in vec) + ")"


def _curve_style(method, omega):
    if method == "Jacobi":
        return {"color": "#A61C1C", "ls": "--", "lw": 1.05, "marker": "^", "mfc": "white", "ms": 3.8}
    if method == "GS":
        return {"color": "#1F4E79", "ls": "-", "lw": 1.15, "marker": "s", "mfc": "#1F4E79", "ms": 3.3}
    table = {
        0.8: {"color": "#2E6B34", "ls": "-.", "lw": 1.0, "marker": "v", "mfc": "white", "ms": 3.7},
        0.9: {"color": "#7A5812", "ls": "-", "lw": 1.0, "marker": "d", "mfc": "white", "ms": 3.7},
        1.0: {"color": "#000000", "ls": ":", "lw": 1.0, "marker": "o", "mfc": "none", "ms": 4.4},
        1.1: {"color": "#B03A2E", "ls": "-", "lw": 1.05, "marker": "^", "mfc": "#B03A2E", "ms": 3.5},
        1.2: {"color": "#4A357A", "ls": "--", "lw": 1.05, "marker": "D", "mfc": "white", "ms": 3.4},
    }
    return table[round(float(omega), 1)]


def _method_label(method, omega):
    if omega is None:
        return method
    return f"SOR (ω={omega:.1f})"


def _matlab_grid(ax, axis="both"):
    ax.grid(True, which="major", axis=axis, linestyle=":", linewidth=0.45, color="#CCCCCC", zorder=0)
    ax.set_axisbelow(True)


def _matlab_legend(target, *args, **kwargs):
    leg = target.legend(*args, fancybox=False, frameon=True, facecolor="white",
                        edgecolor="#000000", framealpha=1.0, **kwargs)
    leg.get_frame().set_linewidth(0.6)
    return leg


def _plot_group2_residuals(problem, results, spectral_rows, figure_dir):
    apply_journal_style(8.8)
    specs = method_specs(problem)
    fig, axes = plt.subplots(1, 2, figsize=cm_to_inch(16.0, 6.6))
    fig.subplots_adjust(wspace=0.24, top=0.82, bottom=0.22)

    ax0 = axes[0]
    _matlab_grid(ax0)
    for method, omega in specs:
        res = np.asarray(results[(2, "全零", 1e-5, method, omega)]["residuals"])
        k = np.arange(len(res))
        valid = np.isfinite(res) & (res > 0)
        st = _curve_style(method, omega)
        ax0.plot(
            k[valid], np.log10(res[valid]),
            label=_method_label(method, omega),
            color=st["color"], linestyle=st["ls"], linewidth=st["lw"],
            marker=st["marker"], markevery=180, markersize=st["ms"],
            markerfacecolor=st["mfc"], markeredgecolor=st["color"], markeredgewidth=0.75,
        )
    ax0.set_xlabel("迭代步数")
    ax0.set_ylabel("残差无穷范数")
    ax0.set_xlim(-25, 1130)
    ax0.set_xticks([0, 200, 400, 600, 800, 1000])
    ax0.set_yticks([0, 50, 100, 150, 200, 250, 300])
    ax0.yaxis.set_major_formatter(FuncFormatter(lambda v, _: rf"$10^{{{int(v)}}}$"))
    ax0.text(0.5, -0.24, "(a) 全部方法全局残差轨迹", transform=ax0.transAxes,
             ha="center", va="top", fontsize=9.2)

    ax1 = axes[1]
    _matlab_grid(ax1)
    rho_map = {(r["算法"], r["omega"]): r["谱半径"] for r in spectral_rows if r["组号"] == 2}
    for method, omega in specs:
        if rho_map[(method, omega)] >= 1.0:
            continue
        res = np.asarray(results[(2, "全零", 1e-5, method, omega)]["residuals"])
        k = np.arange(len(res))
        valid = np.isfinite(res) & (res > 0)
        st = _curve_style(method, omega)
        ax1.semilogy(
            k[valid], res[valid],
            label=_method_label(method, omega),
            color=st["color"], linestyle=st["ls"], linewidth=st["lw"],
            marker=st["marker"], markevery=160, markersize=st["ms"],
            markerfacecolor=st["mfc"], markeredgecolor=st["color"], markeredgewidth=0.75,
        )
    ax1.set_xlabel("迭代步数")
    ax1.set_ylabel("残差无穷范数")
    ax1.set_xlim(-25, 1130)
    ax1.set_xticks([0, 200, 400, 600, 800, 1000])
    ax1.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
    ax1.text(0.5, -0.24, "(b) 收敛方法残差衰减放大", transform=ax1.transAxes,
             ha="center", va="top", fontsize=9.2)

    handles, labels = ax0.get_legend_handles_labels()
    _matlab_legend(fig, handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99),
                   ncol=4, columnspacing=1.3, handlelength=2.2)
    save_journal_fig(fig, figure_dir / "01_第2组半对数残差")


def _plot_group3_residuals(problem, results, figure_dir):
    apply_journal_style(8.8)
    specs = method_specs(problem)
    fig, axes = plt.subplots(1, 2, figsize=cm_to_inch(16.0, 6.6), sharey=True)
    fig.subplots_adjust(wspace=0.12, top=0.82, bottom=0.22)

    sub_tags = [("(a) 全零初值", "全零"), ("(b) 全一初值", "全一")]
    for idx, (ax, (sub_title, init_label)) in enumerate(zip(axes, sub_tags)):
        _matlab_grid(ax)
        for method, omega in specs:
            res = np.asarray(results[(3, init_label, 1e-5, method, omega)]["residuals"])
            k = np.arange(len(res))
            valid = np.isfinite(res) & (res > 0)
            st = _curve_style(method, omega)
            ax.semilogy(
                k[valid], res[valid],
                label=_method_label(method, omega),
                color=st["color"], linestyle=st["ls"], linewidth=st["lw"],
                marker=st["marker"], markevery=2, markersize=st["ms"],
                markerfacecolor=st["mfc"], markeredgecolor=st["color"], markeredgewidth=0.75,
            )
        ax.set_xlabel("迭代步数")
        ax.set_xlim(-0.5, 18.8)
        ax.set_xticks([0, 3, 6, 9, 12, 15, 18])
        ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
        if idx == 0:
            ax.set_ylabel("残差无穷范数")
        ax.text(0.5, -0.24, sub_title, transform=ax.transAxes,
                ha="center", va="top", fontsize=9.2)

    handles, labels = axes[0].get_legend_handles_labels()
    _matlab_legend(fig, handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99),
                   ncol=4, columnspacing=1.3, handlelength=2.2)
    save_journal_fig(fig, figure_dir / "02_第3组半对数残差")


def _plot_spectral_and_steps(problems, results, spectral_rows, figure_dir):
    apply_journal_style(8.6)
    fig, axes = plt.subplots(2, 2, figsize=cm_to_inch(15.6, 10.2))
    fig.subplots_adjust(wspace=0.24, hspace=0.42)

    panel_caps = [
        ("(a) 第2组 SOR 迭代矩阵谱半径", "(b) 第2组 SOR 迭代步数 (ε = 10⁻⁵)"),
        ("(c) 第3组 SOR 迭代矩阵谱半径", "(d) 第3组 SOR 迭代步数 (ε = 10⁻⁵)"),
    ]

    for row_idx, group in enumerate((2, 3)):
        problem = problems[group - 1]
        omegas = list(problem["omegas"])
        rho_by_w = {
            r["omega"]: r["谱半径"] for r in spectral_rows
            if r["组号"] == group and r["算法"] == "SOR"
        }
        rho_vals = [rho_by_w[w] for w in omegas]

        ax_rho = axes[row_idx, 0]
        _matlab_grid(ax_rho)
        ax_rho.plot(omegas, rho_vals, "o-", color="#000000", linewidth=1.05,
                    markersize=4.2, markerfacecolor="white", markeredgewidth=0.9, zorder=3)
        min_idx = int(np.argmin(rho_vals))
        ax_rho.plot(omegas[min_idx], rho_vals[min_idx], "o", color="#000000",
                    markersize=4.4, markerfacecolor="#000000", zorder=4)
        ax_rho.set_xticks(omegas)
        ax_rho.set_xlim(0.74, 1.26)
        ax_rho.set_xlabel("松弛因子")
        ax_rho.set_ylabel("迭代矩阵谱半径")
        if group == 2:
            ax_rho.set_ylim(0.9915, 0.9975)
            ax_rho.set_yticks([0.992, 0.993, 0.994, 0.995, 0.996, 0.997])
        else:
            ax_rho.set_ylim(0.04, 0.52)
            ax_rho.set_yticks([0.1, 0.2, 0.3, 0.4, 0.5])
        ax_rho.text(0.5, -0.26, panel_caps[row_idx][0], transform=ax_rho.transAxes,
                    ha="center", va="top", fontsize=9.0)

        ax_step = axes[row_idx, 1]
        _matlab_grid(ax_step, axis="y")
        steps = [results[(group, "全零", 1e-5, "SOR", w)]["steps"] for w in omegas]
        bars = ax_step.bar([f"{w:.1f}" for w in omegas], steps, width=0.38,
                           facecolor="#D9E2EC", edgecolor="#000000", linewidth=0.75, zorder=3)
        for bar, s in zip(bars, steps):
            ax_step.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(steps) * 0.02,
                         f"{s}", ha="center", va="bottom", fontsize=7.8)
        ax_step.set_xlabel("松弛因子")
        ax_step.set_ylabel("迭代步数")
        ax_step.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax_step.set_ylim(0, max(steps) * 1.18)
        ax_step.text(0.5, -0.26, panel_caps[row_idx][1], transform=ax_step.transAxes,
                     ha="center", va="top", fontsize=9.0)

    save_journal_fig(fig, figure_dir / "03_SOR谱半径与迭代步数")


def _plot_increment_error(results, figure_dir):
    apply_journal_style(8.8)
    tol_sup = {1e-3: "10⁻³", 1e-4: "10⁻⁴", 1e-5: "10⁻⁵"}
    labels = [
        f"{init_name}\nε = {tol_sup[tol]}"
        for init_name, _ in INITIAL_VALUES for tol in TOLERANCES
    ]
    cases = [results[(2, init_name, tol, "GS", None)]
             for init_name, _ in INITIAL_VALUES for tol in TOLERANCES]
    increments = [c["last_increment"] for c in cases]
    errors = [c["true_error"] for c in cases]

    x = np.arange(len(labels))
    width = 0.30
    fig, ax = plt.subplots(figsize=cm_to_inch(14.8, 6.2))
    _matlab_grid(ax, axis="y")
    ax.bar(x - width / 2, increments, width, label="末步增量",
           facecolor="white", edgecolor="#000000", hatch="///", linewidth=0.75, zorder=3)
    ax.bar(x + width / 2, errors, width, label="真实误差",
           facecolor="#4A6D8C", edgecolor="#000000", linewidth=0.75, zorder=3)

    ax.set_yscale("log")
    ax.set_ylim(2e-6, 2.5e0)
    ax.set_xticks(x, labels)
    ax.set_ylabel("无穷范数")
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))

    _matlab_legend(ax, loc="upper right", ncol=2, columnspacing=1.2)
    save_journal_fig(fig, figure_dir / "04_第2组停机增量与真实误差")


def run_course_experiments(output_root):
    output_root = Path(output_root)
    csv_dir = output_root / "结果CSV"
    figure_dir = output_root / "实验曲线"
    csv_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    problems = get_problems()
    results = {}
    result_rows = []
    solution_rows = []
    direct_rows = []
    spectral_rows = []
    history_rows = []

    for p in problems:
        idx = p["index"]
        A, b, x_star = p["A"], p["b"], p["x_star"]
        ref_res = float(np.linalg.norm(b - A @ x_star, np.inf))
        x_gauss = gaussian_elimination(A, b)
        gauss_res = float(np.linalg.norm(b - A @ x_gauss, np.inf))
        gauss_err = float(np.linalg.norm(x_gauss - x_star, np.inf))
        np_diff = float(np.linalg.norm(x_gauss - np.linalg.solve(A, b), np.inf))

        direct_rows.append({
            "组号": idx,
            "方程组": p["name"],
            "参考解": vector_text(x_star),
            "直接法解": vector_text(x_gauss),
            "参考解代回残差": ref_res,
            "直接法残差": gauss_res,
            "直接解与参考解误差": gauss_err,
            "与NumPy解之差": np_diff,
        })

        for method, omega in method_specs(p):
            rho = spectral_radius(A, method, 1.0 if omega is None else omega)
            spectral_rows.append({"组号": idx, "算法": method, "omega": omega, "谱半径": rho})

        for init_label, init_val in INITIAL_VALUES:
            x0 = np.full(A.shape[0], init_val, dtype=float)
            for tol in TOLERANCES:
                for method, omega in method_specs(p):
                    res = solve_iterative(
                        A, b, method=method, x0=x0, tol=tol,
                        max_iter=MAX_ITER, omega=1.0 if omega is None else omega,
                        x_star=x_star,
                    )
                    key = (idx, init_label, tol, method, omega)
                    results[key] = res
                    stop_desc = (
                        f"满足增量阈值 (< {tol:g})" if res["converged"]
                        else ("迭代过程中出现溢出" if res["status"] == "数值溢出" else f"达到上限 {MAX_ITER}")
                    )
                    result_rows.append({
                        "组号": idx, "方程组": p["name"], "初值": init_label,
                        "精度": tol, "算法": method, "omega": omega,
                        "迭代步数": res["steps"],
                        "末步增量无穷范数": res["last_increment"],
                        "残差无穷范数": res["residual"],
                        "解误差无穷范数": res["true_error"],
                        "退出状态": res["status"],
                        "停止原因": stop_desc,
                    })
                    sol_row = {
                        "组号": idx, "初值": init_label, "精度": tol,
                        "算法": method, "omega": omega, "退出状态": res["status"],
                    }
                    sol_row.update({f"x{i + 1}": v for i, v in enumerate(res["x"])})
                    solution_rows.append(sol_row)

                    if init_label == "全零" and tol == 1e-5:
                        for k, r_val in enumerate(res["residuals"]):
                            history_rows.append({
                                "组号": idx, "初值": init_label, "精度": tol,
                                "算法": method, "omega": omega, "迭代步数k": k,
                                "增量无穷范数": res["increments"][k],
                                "残差无穷范数": r_val,
                                "解误差无穷范数": res["errors"][k],
                                "最终退出状态": res["status"],
                            })

        # 校验同输入下 SOR(ω=1.0) 与 GS 序列完全一致
        gs_ref = results[(idx, "全零", 1e-5, "GS", None)]
        sor1_ref = results[(idx, "全零", 1e-5, "SOR", 1.0)]
        if not (np.array_equal(gs_ref["x"], sor1_ref["x"]) and gs_ref["steps"] == sor1_ref["steps"]):
            raise RuntimeError(f"第{idx}组 SOR(ω=1.0) 与 GS 结果不一致")

    fastest_rows = []
    for p in problems:
        idx = p["index"]
        for init_label, _ in INITIAL_VALUES:
            for tol in TOLERANCES:
                cands = [(w, results[(idx, init_label, tol, "SOR", w)]) for w in p["omegas"]]
                conv = [(w, r) for w, r in cands if r["converged"]]
                if conv:
                    min_steps = min(r["steps"] for _, r in conv)
                    best_ws = [w for w, r in conv if r["steps"] == min_steps]
                    first_w = best_ws[0]
                    first_r = next(r for w, r in conv if w == first_w)
                    best_err = first_r["true_error"]
                    best_res = first_r["residual"]
                    tie_str = ", ".join(f"{w:.1f}" for w in best_ws)
                else:
                    first_w, min_steps, best_err, best_res = "", "", "", ""
                    tie_str = "发散"
                summary_str = "; ".join(f"ω={w:.1f}:{r['steps']}步({r['status']})" for w, r in cands)
                fastest_rows.append({
                    "组号": idx, "初值": init_label, "精度": tol,
                    "最快omega": first_w, "最少迭代步数": min_steps,
                    "最快候选真实误差": best_err, "最快候选残差": best_res,
                    "并列最快omega": tie_str, "全部SOR候选实际结果": summary_str,
                })

    write_csv(csv_dir / "01_参考解与直接法核验.csv",
              ["组号", "方程组", "参考解", "直接法解", "参考解代回残差", "直接法残差",
               "直接解与参考解误差", "与NumPy解之差"], direct_rows)
    write_csv(csv_dir / "02_迭代实验总表.csv",
              ["组号", "方程组", "初值", "精度", "算法", "omega", "迭代步数",
               "末步增量无穷范数", "残差无穷范数", "解误差无穷范数", "退出状态", "停止原因"], result_rows)
    sol_fields = ["组号", "初值", "精度", "算法", "omega", "退出状态"] + [f"x{i}" for i in range(1, 11)]
    write_csv(csv_dir / "03_迭代最终解向量.csv", sol_fields, solution_rows)
    write_csv(csv_dir / "04_迭代矩阵谱半径.csv", ["组号", "算法", "omega", "谱半径"], spectral_rows)
    write_csv(csv_dir / "05_SOR候选最快参数.csv",
              ["组号", "初值", "精度", "最快omega", "最少迭代步数", "最快候选真实误差",
               "最快候选残差", "并列最快omega", "全部SOR候选实际结果"], fastest_rows)
    write_csv(csv_dir / "06_代表迭代轨迹.csv",
              ["组号", "初值", "精度", "算法", "omega", "迭代步数k", "增量无穷范数",
               "残差无穷范数", "解误差无穷范数", "最终退出状态"], history_rows)

    for stale in ("10_课程实验自检.csv", "11_农网实验自检.csv"):
        stale_path = csv_dir / stale
        if stale_path.exists():
            stale_path.unlink()

    _plot_group2_residuals(problems[1], results, spectral_rows, figure_dir)
    _plot_group3_residuals(problems[2], results, figure_dir)
    _plot_spectral_and_steps(problems, results, spectral_rows, figure_dir)
    _plot_increment_error(results, figure_dir)

    return {
        "problems": problems,
        "results": results,
        "direct_rows": direct_rows,
        "spectral_rows": spectral_rows,
        "fastest_rows": fastest_rows,
    }
