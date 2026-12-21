import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments import COLORS, apply_journal_style, cm_to_inch, save_journal_fig, write_csv
from solvers import gaussian_elimination, solve_iterative


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "课题三参考数据"
if not DATA_DIR.exists():
    DATA_DIR = PROJECT_ROOT.parent / "数据集" / "01_原始输入数据"
HOURLY_CSV = DATA_DIR / "figS07-S10_hourly.csv"
VOLTAGE_TOL = 1e-12
COURSE_TOLERANCES = (1e-3, 1e-4, 1e-5)


def load_reference_model():
    """加载参考数据目录下的馈线电压模块与园区参数配置。"""
    if str(DATA_DIR) not in sys.path:
        sys.path.insert(0, str(DATA_DIR))
    import config as ref_config
    import voltage as ref_voltage
    return ref_voltage, ref_config.Config()


def load_typical_day():
    """读取典型日 0-23 时负荷与光伏记录。"""
    with HOURLY_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["day_type"] == "typical"]
    rows.sort(key=lambda r: int(r["hour_start_h"]))
    if len(rows) != 24 or [int(r["hour_start_h"]) for r in rows] != list(range(24)):
        raise ValueError("典型日逐时数据不完整")
    return rows


def build_nodal_matrix(feeder):
    """根据辐射状两段支路阻抗参数构造两节点压降方程系数矩阵。"""
    tan_phi = float(np.tan(np.arccos(feeder["pf"])))
    scale = 1000.0 / (feeder["Vn"] ** 2)
    alpha01 = scale * (feeder["R01"] + feeder["X01"] * tan_phi)
    alpha12 = scale * (feeder["R12"] + feeder["X12"] * tan_phi)
    w01 = 1.0 / alpha01
    w12 = 1.0 / alpha12
    matrix = np.array([[w01 + w12, -w12], [-w12, w12]], dtype=float)
    params = {
        "tan_phi": tan_phi,
        "alpha01": float(alpha01),
        "alpha12": float(alpha12),
        "w01": float(w01),
        "w12": float(w12),
    }
    return matrix, params


def _check_limit(v_pu, v_min):
    return "越限" if v_pu < v_min else "正常"


def solve_voltage_case(matrix, loads, tol, voltage_mod, v_min):
    p_vec = np.asarray(loads, dtype=float)
    v_direct = voltage_mod.voltage_profile(p_vec.reshape(2, 1))[:, 0]
    d_direct = 1.0 - v_direct

    res = solve_iterative(matrix, p_vec, method="GS", x0=np.zeros(2),
                          tol=tol, max_iter=20000, x_star=d_direct)
    v_iter = 1.0 - res["x"]
    d_gauss = gaussian_elimination(matrix, p_vec)

    return {
        "result": res,
        "v_iter": v_iter,
        "v_direct": v_direct,
        "max_error": float(np.max(np.abs(v_iter - v_direct))),
        "iter_limit": _check_limit(float(v_iter[1]), v_min),
        "direct_limit": _check_limit(float(v_direct[1]), v_min),
        "gauss_error": float(np.max(np.abs(d_gauss - d_direct))),
    }


def _plot_hourly_voltage(hourly_rows, figure_dir, v_min):
    apply_journal_style(8.8)
    hours = [r["时刻h"] for r in hourly_rows]
    va = [r["迭代vA_pu"] for r in hourly_rows]
    vb = [r["迭代vB_pu"] for r in hourly_rows]
    vb_ref = [r["直接公式vB_pu"] for r in hourly_rows]

    fig, ax = plt.subplots(figsize=cm_to_inch(15.2, 6.2))
    ax.grid(True, which="major", linestyle=":", linewidth=0.45, color="#CCCCCC", zorder=0)
    ax.set_axisbelow(True)

    ax.plot(hours, va, "s-", color="#1F4E79", linewidth=1.05,
            markersize=3.6, markerfacecolor="white", markeredgewidth=0.85,
            label="上游节点 A (GS 迭代)", zorder=3)
    ax.plot(hours, vb, "-", color="#000000", linewidth=1.1,
            label="末端节点 B (GS 迭代)", zorder=4)
    ax.plot(hours, vb_ref, "o", color="#A61C1C", markersize=4.4,
            markerfacecolor="none", markeredgewidth=0.85,
            label="末端节点 B (支路公式)", zorder=5)
    ax.axhline(v_min, color="#A61C1C", linestyle="--", linewidth=0.95,
               label="电压下限 (0.95 p.u.)", zorder=2)

    ax.set_xlim(-0.5, 23.5)
    ax.set_ylim(0.936, 1.005)
    ax.set_xticks(range(0, 24, 2))
    ax.set_yticks([0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 1.00])
    ax.set_xlabel("时间/h")
    ax.set_ylabel("节点电压/p.u.")

    leg = ax.legend(loc="center", bbox_to_anchor=(0.56, 0.45), ncol=1,
                    fancybox=False, frameon=True, facecolor="white",
                    edgecolor="#000000", framealpha=1.0)
    leg.get_frame().set_linewidth(0.6)
    save_journal_fig(fig, figure_dir / "05_典型日两园区电压")


def _plot_scenarios(scenario_rows, figure_dir, v_min):
    apply_journal_style(8.8)
    tight = [r for r in scenario_rows if math.isclose(r["精度"], VOLTAGE_TOL)]
    labels = ["两泵停运\n(10, 12) kW", "A 园单泵投入\n(20, 12) kW", "B 园单泵投入\n(10, 22) kW"]
    va_iter = [r["迭代vA_pu"] for r in tight]
    vb_iter = [r["迭代vB_pu"] for r in tight]
    va_ref = [r["直接公式vA_pu"] for r in tight]
    vb_ref = [r["直接公式vB_pu"] for r in tight]

    x = np.arange(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=cm_to_inch(14.2, 6.2))
    ax.grid(True, which="major", axis="y", linestyle=":", linewidth=0.45, color="#CCCCCC", zorder=0)
    ax.set_axisbelow(True)

    ax.bar(x - width / 2, va_iter, width, label="上游节点 A (GS 迭代)",
           facecolor="white", edgecolor="#000000", hatch="///", linewidth=0.75, zorder=3)
    ax.bar(x + width / 2, vb_iter, width, label="末端节点 B (GS 迭代)",
           facecolor="#4A6D8C", edgecolor="#000000", linewidth=0.75, zorder=3)
    ax.plot(x - width / 2, va_ref, "o", color="#000000", markersize=4.2,
            markerfacecolor="white", markeredgewidth=0.9, label="支路公式解析值", zorder=5)
    ax.plot(x + width / 2, vb_ref, "o", color="#000000", markersize=4.2,
            markerfacecolor="white", markeredgewidth=0.9, zorder=5)
    ax.axhline(v_min, color="#A61C1C", linestyle="--", linewidth=0.95,
               label="电压下限 (0.95 p.u.)", zorder=4)

    ax.set_xticks(x, labels)
    ax.set_ylim(0.940, 0.986)
    ax.set_yticks([0.940, 0.945, 0.950, 0.955, 0.960, 0.965, 0.970, 0.975, 0.980, 0.985])
    ax.set_ylabel("节点电压/p.u.")

    leg = ax.legend(loc="upper right", ncol=2, fancybox=False, frameon=True,
                    facecolor="white", edgecolor="#000000", framealpha=1.0,
                    columnspacing=1.0)
    leg.get_frame().set_linewidth(0.6)
    save_journal_fig(fig, figure_dir / "06_泵接入位置末端电压对比")


def run_rural_voltage_experiment(output_root):
    output_root = Path(output_root)
    csv_dir = output_root / "结果CSV"
    figure_dir = output_root / "实验曲线"
    csv_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    voltage_mod, cfg = load_reference_model()
    feeder = voltage_mod.FEEDER
    matrix, params = build_nodal_matrix(feeder)
    typical_rows = load_typical_day()

    loads = np.array([
        [float(r["base_grid_purchase_park_A_kw"]) for r in typical_rows],
        [float(r["base_grid_purchase_park_B_kw"]) for r in typical_rows],
    ])
    base_0h = (float(loads[0, 0]), float(loads[1, 0]))
    pump_a = cfg.parks[0].pump_max
    pump_b = cfg.parks[1].pump_max

    scenarios = [
        ("两泵停运", base_0h),
        ("仅A园开泵(+10kW)", (base_0h[0] + pump_a, base_0h[1])),
        ("仅B园开泵(+10kW)", (base_0h[0], base_0h[1] + pump_b)),
    ]

    scenario_rows = []
    for name, p_pair in scenarios:
        for tol in (*COURSE_TOLERANCES, VOLTAGE_TOL):
            solved = solve_voltage_case(matrix, p_pair, tol, voltage_mod, feeder["v_min_pu"])
            res = solved["result"]
            scenario_rows.append({
                "工况": name,
                "PA_kW": p_pair[0],
                "PB_kW": p_pair[1],
                "总负荷_kW": sum(p_pair),
                "精度": tol,
                "算法": "GS",
                "迭代步数": res["steps"],
                "末步压降增量": res["last_increment"],
                "退出状态": res["status"],
                "迭代vA_pu": float(solved["v_iter"][0]),
                "迭代vB_pu": float(solved["v_iter"][1]),
                "直接公式vA_pu": float(solved["v_direct"][0]),
                "直接公式vB_pu": float(solved["v_direct"][1]),
                "最大电压计算误差": solved["max_error"],
                "迭代结果0.95判断": solved["iter_limit"],
                "直接公式0.95判断": solved["direct_limit"],
                "列主元Gauss与直接公式最大误差": solved["gauss_error"],
            })

    tight_rows = [r for r in scenario_rows if math.isclose(r["精度"], VOLTAGE_TOL)]
    pos_diff = tight_rows[1]["直接公式vB_pu"] - tight_rows[2]["直接公式vB_pu"]

    direct_24h = voltage_mod.voltage_profile(loads)
    hourly_rows = []
    for h, r in enumerate(typical_rows):
        p_pair = (float(loads[0, h]), float(loads[1, h]))
        solved = solve_voltage_case(matrix, p_pair, VOLTAGE_TOL, voltage_mod, feeder["v_min_pu"])
        res = solved["result"]
        hourly_rows.append({
            "时刻h": h,
            "PA_kW": p_pair[0],
            "PB_kW": p_pair[1],
            "光伏可用A_kW": float(r["pv_available_park_A_kw"]),
            "光伏可用B_kW": float(r["pv_available_park_B_kw"]),
            "泵计划A_kW": float(r["base_pump_plan_park_A_kw"]),
            "泵计划B_kW": float(r["base_pump_plan_park_B_kw"]),
            "精度": VOLTAGE_TOL,
            "迭代步数": res["steps"],
            "退出状态": res["status"],
            "迭代vA_pu": float(solved["v_iter"][0]),
            "迭代vB_pu": float(solved["v_iter"][1]),
            "直接公式vA_pu": float(direct_24h[0, h]),
            "直接公式vB_pu": float(direct_24h[1, h]),
            "最大电压计算误差": solved["max_error"],
            "末端0.95判断": solved["iter_limit"],
        })

    max_hourly_err = max(r["最大电压计算误差"] for r in hourly_rows)
    min_row = min(hourly_rows, key=lambda r: r["迭代vB_pu"])
    viol_hours = [r["时刻h"] for r in hourly_rows if r["末端0.95判断"] == "越限"]

    summary_rows = [
        {"指标": "典型日记录数", "数值": len(hourly_rows), "说明": "0-23时逐时负荷"},
        {"指标": "基准线电压_V", "数值": feeder["Vn"], "说明": "三相线电压基准值"},
        {"指标": "功率因数", "数值": feeder["pf"], "说明": f"tanφ={params['tan_phi']:.12f}"},
        {"指标": "支路01_R_X_ohm", "数值": f"{feeder['R01']}/{feeder['X01']}", "说明": f"alpha01={params['alpha01']:.12e}"},
        {"指标": "支路12_R_X_ohm", "数值": f"{feeder['R12']}/{feeder['X12']}", "说明": f"alpha12={params['alpha12']:.12e}"},
        {"指标": "24小时最大电压计算误差_pu", "数值": max_hourly_err, "说明": f"GS容差={VOLTAGE_TOL:g}"},
        {"指标": "典型日最低末端电压_pu", "数值": min_row["迭代vB_pu"], "说明": f"{min_row['时刻h']}时"},
        {"指标": "典型日末端越限小时", "数值": ",".join(map(str, viol_hours)) if viol_hours else "无",
         "说明": f"下限={feeder['v_min_pu']} p.u."},
        {"指标": "仅B相对仅A的末端额外压降_pu", "数值": pos_diff,
         "说明": f"折算400V线电压约{pos_diff * 400:.4f} V"},
    ]

    write_csv(csv_dir / "07_农网三工况核验.csv", [
        "工况", "PA_kW", "PB_kW", "总负荷_kW", "精度", "算法", "迭代步数", "末步压降增量", "退出状态",
        "迭代vA_pu", "迭代vB_pu", "直接公式vA_pu", "直接公式vB_pu", "最大电压计算误差",
        "迭代结果0.95判断", "直接公式0.95判断", "列主元Gauss与直接公式最大误差",
    ], scenario_rows)
    write_csv(csv_dir / "08_典型日24小时电压.csv", [
        "时刻h", "PA_kW", "PB_kW", "光伏可用A_kW", "光伏可用B_kW", "泵计划A_kW", "泵计划B_kW",
        "精度", "迭代步数", "退出状态", "迭代vA_pu", "迭代vB_pu", "直接公式vA_pu", "直接公式vB_pu",
        "最大电压计算误差", "末端0.95判断",
    ], hourly_rows)
    write_csv(csv_dir / "09_农网实验汇总.csv", ["指标", "数值", "说明"], summary_rows)

    _plot_hourly_voltage(hourly_rows, figure_dir, feeder["v_min_pu"])
    _plot_scenarios(scenario_rows, figure_dir, feeder["v_min_pu"])

    return {
        "matrix": matrix,
        "parameters": params,
        "scenario_rows": scenario_rows,
        "hourly_rows": hourly_rows,
        "summary_rows": summary_rows,
        "feeder": feeder,
        "position_difference": pos_diff,
        "maximum_hourly_error": max_hourly_err,
    }
