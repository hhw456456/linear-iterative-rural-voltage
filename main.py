import sys
import time
from pathlib import Path

from diagrams import generate_all_diagrams
from experiments import MAX_ITER, TOLERANCES, method_specs, omega_text, run_course_experiments
from rural_voltage import COURSE_TOLERANCES, VOLTAGE_TOL, run_rural_voltage_experiment


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = (
    PROJECT_ROOT
    if (PROJECT_ROOT / "课题三参考数据").exists()
    else PROJECT_ROOT.parent / "复现输出"
)


def _disp_len(text):
    return sum(2 if ord(ch) > 127 else 1 for ch in str(text))


def _pad(text, width, align="left"):
    text = str(text)
    gap = max(0, width - _disp_len(text))
    if align == "right":
        return " " * gap + text
    return text + " " * gap


def print_course_summary(course):
    print("\n" + "=" * 106)
    print("一、线性方程组直接法与迭代法计算结果")
    print("=" * 106)
    print(f"停机条件: ||x(k+1) - x(k)||_inf < eps, 迭代步数上限: {MAX_ITER}")
    for row in course["direct_rows"]:
        print(f"第{row['组号']}组 ({row['方程组']}): 参考解残差={row['参考解代回残差']:.3e}, "
              f"列主元Gauss残差={row['直接法残差']:.3e}, 解误差={row['直接解与参考解误差']:.3e}")
        print(f"  Gauss解: {row['直接法解']}")

    print("\n第2组对称正定方程组各方法对比 (初值 x0 = 0, eps = 1e-05)")
    header = (
        _pad("算法", 10) + _pad("精度", 10) + _pad("ω", 7)
        + _pad("步数", 8, "right") + _pad("末步增量", 15, "right")
        + _pad("残差范数", 15, "right") + _pad("真实误差", 15, "right")
        + "   " + _pad("状态", 10)
    )
    print(header)
    print("-" * 106)
    problem2 = course["problems"][1]
    for method, omega in method_specs(problem2):
        res = course["results"][(2, "全零", 1e-5, method, omega)]
        line = (
            _pad(method, 10) + _pad("1e-05", 10) + _pad(omega_text(omega), 7)
            + _pad(res["steps"], 8, "right")
            + _pad(f"{res['last_increment']:.6e}", 15, "right")
            + _pad(f"{res['residual']:.6e}", 15, "right")
            + _pad(f"{res['true_error']:.6e}", 15, "right")
            + "   " + res["status"]
        )
        print(line)

    print("\n第2组 Gauss-Seidel 停机增量与真实误差对比")
    for initial in ("全零", "全一"):
        for tol in TOLERANCES:
            res = course["results"][(2, initial, tol, "GS", None)]
            print(f"初值={initial}, eps={tol:.0e}: 步数={res['steps']:>4d}, "
                  f"末步增量={res['last_increment']:.6e}, 真实误差={res['true_error']:.6e}")

    print("\n第2、3组 SOR 松弛因子最少步数统计 (初值 x0 = 0)")
    for row in course["fastest_rows"]:
        if row["组号"] in (2, 3) and row["初值"] == "全零":
            err_str = f"{row['最快候选真实误差']:.3e}" if row["最快候选真实误差"] != "" else "—"
            print(f"第{row['组号']}组, eps={row['精度']:.0e}: 最快ω={row['并列最快omega']}, "
                  f"步数={row['最少迭代步数']}, 对应真实误差={err_str}")

    rho_str = ", ".join(
        f"{r['算法']} ρ={r['谱半径']:.6f}"
        for r in course["spectral_rows"] if r["组号"] == 2 and r["算法"] in ("Jacobi", "GS")
    )
    print(f"第2组迭代矩阵谱半径: {rho_str}")


def print_rural_summary(rural):
    print("\n" + "=" * 106)
    print("二、农网两园区低压馈线节点电压计算与校核")
    print("=" * 106)
    f = rural["feeder"]
    print(f"馈线参数: Vn={f['Vn']:g} V, cosφ={f['pf']:g}, "
          f"R01/X01={f['R01']:g}/{f['X01']:g} Ω, R12/X12={f['R12']:g}/{f['X12']:g} Ω")
    print(f"\n三种灌溉泵运行工况节点电压结果 (GS, eps = {VOLTAGE_TOL:.0e})")
    header = (
        _pad("运行工况", 22) + _pad("PA/kW", 8, "right") + _pad("PB/kW", 8, "right")
        + _pad("步数", 7, "right") + _pad("迭代vA/p.u.", 14, "right")
        + _pad("迭代vB/p.u.", 14, "right") + _pad("解析vB/p.u.", 14, "right")
        + _pad("最大误差", 13, "right") + "  状态"
    )
    print(header)
    print("-" * 106)
    for row in rural["scenario_rows"]:
        if row["精度"] == VOLTAGE_TOL:
            line = (
                _pad(row["工况"], 22)
                + _pad(f"{row['PA_kW']:.1f}", 8, "right")
                + _pad(f"{row['PB_kW']:.1f}", 8, "right")
                + _pad(row["迭代步数"], 7, "right")
                + _pad(f"{row['迭代vA_pu']:.8f}", 14, "right")
                + _pad(f"{row['迭代vB_pu']:.8f}", 14, "right")
                + _pad(f"{row['直接公式vB_pu']:.8f}", 14, "right")
                + _pad(f"{row['最大电压计算误差']:.3e}", 13, "right")
                + f"  {row['迭代结果0.95判断']}"
            )
            print(line)

    print("\n不同停机阈值下的末端电压与 0.95 p.u. 越限判别")
    for name in ("两泵停运", "仅A园开泵(+10kW)", "仅B园开泵(+10kW)"):
        for tol in COURSE_TOLERANCES:
            row = next(r for r in rural["scenario_rows"] if r["工况"] == name and r["精度"] == tol)
            print(f"{_pad(name, 20)} eps={tol:.0e}, 步数={row['迭代步数']:>2d}, "
                  f"vB={row['迭代vB_pu']:.8f} p.u., 误差={row['最大电压计算误差']:.3e}, "
                  f"判别={row['迭代结果0.95判断']} (基准:{row['直接公式0.95判断']})")

    min_row = min(rural["hourly_rows"], key=lambda r: r["迭代vB_pu"])
    diff_pu = rural["position_difference"]
    print(f"\n典型日24h计算复核: 最大节点电压误差={rural['maximum_hourly_error']:.3e} p.u., "
          f"最低末端电压={min_row['迭代vB_pu']:.8f} p.u. ({min_row['时刻h']}:00)")
    print(f"总负荷同为32 kW时 B园开泵较A园开泵额外压降: {diff_pu:.8f} p.u. ({diff_pu * f['Vn']:.4f} V)")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.perf_counter()
    print("《数值分析》课题三：线性方程组迭代法与农网灌溉泵电压计算")

    course = run_course_experiments(OUTPUT_ROOT)
    rural = run_rural_voltage_experiment(OUTPUT_ROOT)
    generate_all_diagrams(OUTPUT_ROOT)
    print_course_summary(course)
    print_rural_summary(rural)

    print("\n" + "-" * 106)
    print(f"结果数据已保存至: {OUTPUT_ROOT / '结果CSV'}，图表已导出至: {OUTPUT_ROOT / '实验曲线'} "
          f"(耗时 {time.perf_counter() - t0:.2f} s)")


if __name__ == "__main__":
    main()
