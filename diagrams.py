from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

from experiments import apply_journal_style, cm_to_inch


LINE_BLACK = "#000000"
GRAY_DASH = "#444444"
GRAY_FILL = "#EFEFEF"
SUBTLE_FILL = "#F7F7F7"


def _halo(lw=2.6):
    return [pe.withStroke(linewidth=lw, foreground="white")]


def _save(fig, out_dir, stem):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=320, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def _new_canvas(w_cm, h_cm):
    apply_journal_style(font_size=8.5)
    fig, ax = plt.subplots(figsize=cm_to_inch(w_cm, h_cm))
    ax.set_xlim(0, w_cm)
    ax.set_ylim(0, h_cm)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    return fig, ax


def _rect(ax, cx, cy, w, h, fc="white", ec=LINE_BLACK, lw=0.8, dashed=False, double=False, zorder=3):
    ls = (0, (4.2, 2.4)) if dashed else "-"
    p = Rectangle((cx - w / 2, cy - h / 2), w, h, facecolor=fc, edgecolor=ec,
                  linewidth=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(p)
    if double:
        pad = 0.07
        inner = Rectangle((cx - w / 2 + pad, cy - h / 2 + pad), w - 2 * pad, h - 2 * pad,
                          facecolor="none", edgecolor=ec, linewidth=0.55, zorder=zorder + 0.2)
        ax.add_patch(inner)
    return p


def _stadium(ax, cx, cy, w, h, fc="white", ec=LINE_BLACK, lw=0.8, zorder=3):
    p = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle=f"round,pad=0,rounding_size={h * 0.49}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def _parallelogram(ax, cx, cy, w, h, skew=0.24, fc="white", ec=LINE_BLACK, lw=0.8, zorder=3):
    pts = [
        (cx - w / 2 + skew / 2, cy + h / 2),
        (cx + w / 2 + skew / 2, cy + h / 2),
        (cx + w / 2 - skew / 2, cy - h / 2),
        (cx - w / 2 - skew / 2, cy - h / 2),
    ]
    p = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
    ax.add_patch(p)
    return p


def _diamond(ax, cx, cy, w, h, fc="white", ec=LINE_BLACK, lw=0.8, zorder=3):
    pts = [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)]
    p = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
    ax.add_patch(p)
    return p


def _arrow(ax, points, lw=0.8, dashed=False, two_way=False,
           label=None, label_pos=None, fs=7.3, ha="center", zorder=5):
    pts = list(points)
    ls = (0, (3.6, 2.2)) if dashed else "-"
    if len(pts) > 2:
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]],
                color=LINE_BLACK, lw=lw, ls=ls, solid_capstyle="butt",
                solid_joinstyle="miter", zorder=zorder)
        if two_way:
            a0 = FancyArrowPatch(
                pts[1], pts[0], arrowstyle="-|>,head_length=3.8,head_width=2.1",
                color=LINE_BLACK, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0, zorder=zorder,
            )
            ax.add_patch(a0)
    style = "<|-|>,head_length=3.8,head_width=2.1" if (two_way and len(pts) == 2) else "-|>,head_length=4.0,head_width=2.2"
    a1 = FancyArrowPatch(
        pts[-2], pts[-1], arrowstyle=style,
        color=LINE_BLACK, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0, zorder=zorder,
    )
    ax.add_patch(a1)
    if label:
        mx, my = label_pos if label_pos is not None else (
            0.5 * (pts[-2][0] + pts[-1][0]), 0.5 * (pts[-2][1] + pts[-1][1])
        )
        ax.text(mx, my, label, ha=ha, va="center", fontsize=fs,
                color=LINE_BLACK, path_effects=_halo(2.4), zorder=zorder + 1)


def plot_overall_framework(out_dir):
    """图1：课题总体研究框架图（经典黑白学术线框样式）。"""
    fig, ax = _new_canvas(15.8, 8.6)

    # 左侧三阶段竖排标题栏 + 右侧虚线分组框
    stages = [
        (7.16, 2.04, "算\n例\n与\n建\n模"),
        (4.30, 2.16, "求\n解\n与\n理\n论"),
        (1.42, 2.04, "实\n验\n与\n校\n核"),
    ]
    for cy, h, s_txt in stages:
        _rect(ax, 0.72, cy, 0.88, h, fc=GRAY_FILL, lw=0.8)
        ax.text(0.72, cy, s_txt, ha="center", va="center",
                fontsize=8.0, fontweight="bold", linespacing=1.18, zorder=4)
        _rect(ax, 8.48, cy, 14.12, h, fc="none", ec=GRAY_DASH, lw=0.7, dashed=True, zorder=1)

    # ---------------- 第一层：算例与建模 (cy = 7.16) ----------------
    row1 = [
        (3.22, 2.86, "10 阶一般非对称阵", r"$A_1 x = b_1$"),
        (6.46, 2.86, "8 阶稠密对称正定阵", r"$A_2 x = b_2$"),
        (9.78, 3.02, "10 阶严格占优三对角阵", r"$A_3 x = b_3$"),
        (13.42, 3.36, "双园区低压馈线压降方程", r"$W d = P,\;\; v_i = 1 - d_i$"),
    ]
    for cx, w, t1, t2 in row1:
        _rect(ax, cx, 7.16, w, 1.38, fc="white", lw=0.8)
        ax.text(cx, 7.44, t1, ha="center", va="center", fontsize=7.8, zorder=4)
        ax.text(cx, 6.86, t2, ha="center", va="center", fontsize=8.2, zorder=4)

    # ---------------- 第二层：求解与理论 (cy = 4.30) ----------------
    # 左：直接法
    _rect(ax, 3.22, 4.30, 2.86, 1.54, fc="white", lw=0.8)
    ax.text(3.22, 4.62, "列主元 Gauss 消去法", ha="center", va="center",
            fontsize=7.9, fontweight="bold", zorder=4)
    ax.text(3.22, 4.00, "选主元消元与回代基准", ha="center", va="center", fontsize=7.4, zorder=4)

    # 中：核心迭代求解器（双线框突出核心模块，内部三格划分）
    cx_core, w_core = 8.20, 5.36
    _rect(ax, cx_core, 4.30, w_core, 1.54, fc=SUBTLE_FILL, lw=0.85, double=True)
    ax.text(cx_core - 0.85, 4.76, "分裂型定常迭代求解器", ha="center", va="center",
            fontsize=8.0, fontweight="bold", zorder=4)
    ax.text(cx_core + 1.55, 4.76, r"$(A = D + L + U)$", ha="center", va="center",
            fontsize=8.0, zorder=4)
    ax.plot([cx_core - w_core / 2 + 0.16, cx_core + w_core / 2 - 0.16],
            [4.44, 4.44], color=LINE_BLACK, lw=0.55, zorder=4)

    for sx, sw, st in (
        (6.46, 1.54, "Jacobi 迭代"),
        (8.18, 1.58, "GS 迭代"),
        (9.94, 1.62, "SOR 超松弛"),
    ):
        _rect(ax, sx, 3.98, sw, 0.64, fc="white", lw=0.65, zorder=4)
        ax.text(sx, 3.98, st, ha="center", va="center", fontsize=7.5, zorder=5)

    # 右：理论分析
    _rect(ax, 13.42, 4.30, 3.36, 1.54, fc="white", lw=0.8)
    ax.text(13.42, 4.62, "敛散判据与事后误差界", ha="center", va="center",
            fontsize=7.9, fontweight="bold", zorder=4)
    ax.text(13.42, 4.00, r"$\rho(G) < 1,\;\; e_k \leq \frac{\|G\|_\infty}{1-\|G\|_\infty}\delta_k$",
            ha="center", va="center", fontsize=7.9, zorder=4)

    # 第二层横向关联
    _arrow(ax, [(4.65, 4.30), (5.52, 4.30)], two_way=True, label="对照", label_pos=(5.08, 4.56), fs=7.1)
    _arrow(ax, [(10.88, 4.30), (11.74, 4.30)], two_way=True, label="印证", label_pos=(11.31, 4.56), fs=7.1)

    # ---------------- 第三层：实验与校核 (cy = 1.42) ----------------
    row3 = [
        (3.16, 2.74, "直接法与迭代法比较", "精度、敛散性与稀疏性"),
        (6.48, 3.04, "停机准则与误差分析", "增量阈值与真实误差比"),
        (9.88, 2.94, "初值与松弛因子优选", "暂态步数与渐近谱半径"),
        (13.42, 3.36, "农网水泵接入位置校核", "三工况与 24 h 电压判别"),
    ]
    for cx, w, t1, t2 in row3:
        _rect(ax, cx, 1.42, w, 1.38, fc="white", lw=0.8)
        ax.text(cx, 1.70, t1, ha="center", va="center", fontsize=7.75, fontweight="bold", zorder=4)
        ax.text(cx, 1.12, t2, ha="center", va="center", fontsize=7.3, zorder=4)

    # ---------------- 层间正交连线 ----------------
    # 第一层 -> 第二层 (走廊 y = 5.76)
    _arrow(ax, [(3.22, 6.47), (3.22, 5.07)])
    ax.plot([6.46, 6.46], [6.47, 5.76], color=LINE_BLACK, lw=0.8, zorder=5)
    ax.plot([9.78, 9.78], [6.47, 5.76], color=LINE_BLACK, lw=0.8, zorder=5)
    ax.plot([3.22, 9.78], [5.76, 5.76], color=LINE_BLACK, lw=0.8, zorder=5)
    _arrow(ax, [(8.20, 5.76), (8.20, 5.07)])
    _arrow(ax, [(13.42, 6.47), (13.42, 5.76), (9.60, 5.76), (9.60, 5.07)], dashed=True)
    _arrow(ax, [(13.42, 6.47), (13.42, 5.07)])

    # 第二层 -> 第三层 (走廊 y = 2.82)
    _arrow(ax, [(3.16, 3.53), (3.16, 2.11)])
    ax.plot([8.20, 8.20], [3.53, 2.82], color=LINE_BLACK, lw=0.8, zorder=5)
    ax.plot([3.16, 13.42], [2.82, 2.82], color=LINE_BLACK, lw=0.8, zorder=5)
    _arrow(ax, [(6.48, 2.82), (6.48, 2.11)])
    _arrow(ax, [(9.88, 2.82), (9.88, 2.11)])
    _arrow(ax, [(13.42, 3.53), (13.42, 2.11)])

    _save(fig, out_dir, "00_研究总体框架")


def _draw_iec_shunt_group(ax, bx, feeder_y, park_label, p_math):
    """按标准电力系统单线图绘制节点下挂支路：光伏并网单元 [PV]、基础负荷箭头、排灌电动机 (M)。"""
    sub_y = 2.68
    ax.plot([bx, bx], [feeder_y, sub_y], color=LINE_BLACK, lw=0.85, zorder=3)
    _arrow(ax, [(bx, feeder_y - 0.35), (bx, feeder_y - 0.88)], lw=0.85)
    ax.text(bx + 0.36, feeder_y - 0.62, p_math, ha="center", va="center", fontsize=8.2, zorder=5)

    ax.plot([bx - 1.32, bx + 1.32], [sub_y, sub_y], color=LINE_BLACK, lw=1.35, zorder=4)
    _rect(ax, bx, 1.76, 3.36, 2.28, fc="none", ec=GRAY_DASH, lw=0.65, dashed=True, zorder=1)
    ax.text(bx - 1.54, 0.84, park_label, ha="left", va="center", fontsize=7.3, zorder=5)

    # 1) 左侧：分布式光伏 [PV]
    x_pv = bx - 1.12
    ax.plot([x_pv, x_pv], [sub_y, 1.98], color=LINE_BLACK, lw=0.75, zorder=3)
    _arrow(ax, [(x_pv, 2.15), (x_pv, sub_y - 0.06)], lw=0.75)
    _rect(ax, x_pv, 1.74, 0.56, 0.44, fc="white", lw=0.8, zorder=4)
    ax.text(x_pv, 1.74, "PV", ha="center", va="center", fontsize=7.4, zorder=5)
    ax.text(x_pv, 1.24, "光伏", ha="center", va="center", fontsize=7.1, zorder=5)

    # 2) 中间：标准负荷下垂箭头
    x_ld = bx - 0.12
    _arrow(ax, [(x_ld, sub_y), (x_ld, 1.62)], lw=0.85)
    ax.text(x_ld, 1.24, "基础负荷", ha="center", va="center", fontsize=7.1, zorder=5)

    # 3) 右侧：标准电动机圆符号 (M) + 投切开关
    x_m = bx + 1.02
    ax.plot([x_m, x_m], [sub_y, 2.38], color=LINE_BLACK, lw=0.75, zorder=3)
    ax.plot([x_m, x_m - 0.13], [2.14, 2.35], color=LINE_BLACK, lw=0.8, zorder=4)
    ax.add_patch(Circle((x_m, 2.38), 0.03, facecolor="white", edgecolor=LINE_BLACK, lw=0.7, zorder=5))
    ax.add_patch(Circle((x_m, 2.14), 0.03, facecolor="white", edgecolor=LINE_BLACK, lw=0.7, zorder=5))
    ax.plot([x_m, x_m], [2.14, 1.98], color=LINE_BLACK, lw=0.75, zorder=3)
    ax.add_patch(Circle((x_m, 1.72), 0.25, facecolor="white", edgecolor=LINE_BLACK, lw=0.85, zorder=4))
    ax.text(x_m, 1.72, r"$\mathrm{M}$", ha="center", va="center", fontsize=7.8, zorder=5)
    ax.text(x_m, 1.24, "10 kW 泵", ha="center", va="center", fontsize=7.1, zorder=5)


def plot_rural_feeder_schematic(out_dir):
    """图2：双园区低压辐射状馈线单线图与二阶节点压降方程等效关系（标准电气单线图样式）。"""
    fig, ax = _new_canvas(16.7, 5.9)

    feeder_y = 4.15
    x_b0, x_b1, x_b2 = 1.75, 5.55, 9.35

    # ---------------- (a) 左侧标准配电网单线图 ----------------
    ax.plot([0.42, 0.84], [feeder_y, feeder_y], color=LINE_BLACK, lw=0.95, zorder=3)
    ax.add_patch(Circle((1.05, feeder_y), 0.21, facecolor="none", edgecolor=LINE_BLACK, lw=0.9, zorder=4))
    ax.add_patch(Circle((1.31, feeder_y), 0.21, facecolor="none", edgecolor=LINE_BLACK, lw=0.9, zorder=4))
    ax.plot([1.52, x_b0], [feeder_y, feeder_y], color=LINE_BLACK, lw=0.95, zorder=3)
    ax.text(1.04, feeder_y - 0.48, "10/0.4 kV", ha="center", va="center", fontsize=7.0)

    # 三条母线竖粗线 (Bus 0, Bus 1, Bus 2)
    for xb, b_name, v_txt in (
        (x_b0, "节点 0 (台区母线)", r"$v_0 = 1.0\;\mathrm{p.u.}$"),
        (x_b1, "节点 1", r"$v_{\mathrm{A}} = 1 - d_{\mathrm{A}}$"),
        (x_b2, "节点 2", r"$v_{\mathrm{B}} = 1 - d_{\mathrm{B}}$"),
    ):
        bh = 0.46 if xb == x_b0 else 0.36
        ax.plot([xb, xb], [feeder_y - bh, feeder_y + bh], color=LINE_BLACK, lw=2.2, solid_capstyle="butt", zorder=5)
        ax.text(xb, 5.26, b_name, ha="center", va="center", fontsize=7.6, fontweight="bold")
        ax.text(xb, 4.86, v_txt, ha="center", va="center", fontsize=7.8)

    # 主干线路与标准阻抗矩形框
    ax.plot([x_b0, x_b2], [feeder_y, feeder_y], color=LINE_BLACK, lw=0.95, zorder=2)

    for xm, z_lbl, z_val, p_lbl in (
        (0.5 * (x_b0 + x_b1), r"$R_{01} + \mathrm{j}X_{01}$", r"$0.14 + \mathrm{j}0.05\;\Omega$",
         r"$P_{01} = P_{\mathrm{A}} + P_{\mathrm{B}}$"),
        (0.5 * (x_b1 + x_b2), r"$R_{12} + \mathrm{j}X_{12}$", r"$0.10 + \mathrm{j}0.04\;\Omega$",
         r"$P_{12} = P_{\mathrm{B}}$"),
    ):
        _rect(ax, xm, feeder_y, 1.48, 0.38, fc="white", lw=0.8, zorder=4)
        ax.text(xm, feeder_y, z_lbl, ha="center", va="center", fontsize=7.7, zorder=5)
        ax.text(xm, feeder_y - 0.42, z_val, ha="center", va="center", fontsize=7.1, zorder=5)
        _arrow(ax, [(xm - 0.72, feeder_y + 0.42), (xm + 0.72, feeder_y + 0.42)], lw=0.8)
        ax.text(xm, feeder_y + 0.68, p_lbl, ha="center", va="center", fontsize=7.7, zorder=5)

    # 园区 A 与园区 B 下挂标准电气支路
    _draw_iec_shunt_group(ax, x_b1, feeder_y, "园区 A", r"$P_{\mathrm{A}}$")
    _draw_iec_shunt_group(ax, x_b2, feeder_y, "园区 B", r"$P_{\mathrm{B}}$")

    ax.text(5.55, 0.24, "(a) 双园区 400 V 辐射状馈线单线图 (cosφ = 0.85)",
            ha="center", va="center", fontsize=7.9)

    # ---------------- 中间等价箭头 ----------------
    _arrow(ax, [(11.15, 3.05), (12.05, 3.05)], lw=0.9, label="消元等价", label_pos=(11.58, 3.38), fs=7.2)

    # ---------------- (b) 右侧二阶线性压降方程框 ----------------
    cx_r, w_r = 14.34, 4.20
    _rect(ax, cx_r, 3.05, w_r, 4.42, fc="white", lw=0.8, zorder=2)
    _rect(ax, cx_r, 4.96, w_r, 0.60, fc=GRAY_FILL, lw=0.8, zorder=3)
    ax.text(cx_r, 4.96, "节点压降二阶线性方程组", ha="center", va="center",
            fontsize=7.8, fontweight="bold", zorder=4)

    ax.text(cx_r, 4.30, r"$d_{\mathrm{A}} = \alpha_{01}(P_{\mathrm{A}} + P_{\mathrm{B}})$",
            ha="center", va="center", fontsize=7.8, zorder=4)
    ax.text(cx_r, 3.84, r"$d_{\mathrm{B}} = d_{\mathrm{A}} + \alpha_{12} P_{\mathrm{B}},\;\; w_{ij} = \alpha_{ij}^{-1}$",
            ha="center", va="center", fontsize=7.8, zorder=4)
    ax.plot([cx_r - 1.85, cx_r + 1.85], [3.48, 3.48], color=GRAY_DASH, lw=0.55, ls="--", zorder=3)

    # 矩阵方程 [w01+w12, -w12; -w12, w12][dA; dB] = [PA; PB]
    my, bh = 2.66, 0.52
    for bx_l, sgn in ((12.48, 1), (14.32, -1)):
        ax.plot([bx_l + sgn * 0.09, bx_l, bx_l, bx_l + sgn * 0.09],
                [my + bh, my + bh, my - bh, my - bh], color=LINE_BLACK, lw=0.85, zorder=5)
    ax.text(13.08, my + 0.25, r"$w_{01}+w_{12}$", ha="center", va="center", fontsize=7.7, zorder=5)
    ax.text(13.94, my + 0.25, r"$-w_{12}$", ha="center", va="center", fontsize=7.7, zorder=5)
    ax.text(13.08, my - 0.25, r"$-w_{12}$", ha="center", va="center", fontsize=7.7, zorder=5)
    ax.text(13.94, my - 0.25, r"$w_{12}$", ha="center", va="center", fontsize=7.7, zorder=5)

    for bx_d, sgn in ((14.48, 1), (15.04, -1)):
        ax.plot([bx_d + sgn * 0.08, bx_d, bx_d, bx_d + sgn * 0.08],
                [my + bh, my + bh, my - bh, my - bh], color=LINE_BLACK, lw=0.85, zorder=5)
    ax.text(14.76, my + 0.25, r"$d_{\mathrm{A}}$", ha="center", va="center", fontsize=7.8, zorder=5)
    ax.text(14.76, my - 0.25, r"$d_{\mathrm{B}}$", ha="center", va="center", fontsize=7.8, zorder=5)

    ax.text(15.28, my, r"$=$", ha="center", va="center", fontsize=8.2, zorder=5)

    for bx_p, sgn in ((15.52, 1), (16.10, -1)):
        ax.plot([bx_p + sgn * 0.08, bx_p, bx_p, bx_p + sgn * 0.08],
                [my + bh, my + bh, my - bh, my - bh], color=LINE_BLACK, lw=0.85, zorder=5)
    ax.text(15.81, my + 0.25, r"$P_{\mathrm{A}}$", ha="center", va="center", fontsize=7.8, zorder=5)
    ax.text(15.81, my - 0.25, r"$P_{\mathrm{B}}$", ha="center", va="center", fontsize=7.8, zorder=5)

    ax.plot([cx_r - 1.85, cx_r + 1.85], [1.84, 1.84], color=GRAY_DASH, lw=0.55, ls="--", zorder=3)
    ax.text(cx_r, 1.48, r"$W = W^{\mathrm{T}} \succ 0,\;\; v_i = 1 - d_i$",
            ha="center", va="center", fontsize=7.8, zorder=4)
    ax.text(cx_r, 1.08, "越限判据：末端电压低于 0.95 p.u.",
            ha="center", va="center", fontsize=7.2, zorder=4)

    ax.text(cx_r, 0.24, "(b) 节点压降对称正定方程",
            ha="center", va="center", fontsize=7.9)

    _save(fig, out_dir, "07_农网两园区馈线拓扑与等效模型")


def plot_solver_flowchart(out_dir):
    """图3：定常迭代求解算法程序框图（GB/T 1526 标准黑白流程图规范）。"""
    fig, ax = _new_canvas(14.8, 12.2)
    cx = 7.40

    # 1. 开始（圆角端框）
    _stadium(ax, cx, 11.66, 2.10, 0.54)
    ax.text(cx, 11.66, "开始", ha="center", va="center", fontsize=8.1)

    # 2. 输入（标准平行四边形）
    _parallelogram(ax, cx, 10.72, 9.60, 0.62, skew=0.26)
    ax.text(cx, 10.72, "输入 A, b, 初值 x⁽⁰⁾, 停机阈值 ε, 松弛因子 ω, 步数上限 K",
            ha="center", va="center", fontsize=7.55)

    # 3. 初始化（直角处理框）
    _rect(ax, cx, 9.72, 8.80, 0.62)
    ax.text(cx, 9.72, "取对角元 dᵢ = aᵢᵢ；令 x ← x⁽⁰⁾, k ← 1；计算初始残差 r₀",
            ha="center", va="center", fontsize=7.55)

    # 4. 缓存旧向量（循环入口）
    _rect(ax, cx, 8.74, 4.60, 0.56)
    ax.text(cx, 8.74, "保存上一步向量 x⁽ᵏ⁻¹⁾ ← x", ha="center", va="center", fontsize=7.65)

    _arrow(ax, [(cx, 11.39), (cx, 11.03)])
    _arrow(ax, [(cx, 10.41), (cx, 10.03)])
    _arrow(ax, [(cx, 9.41), (cx, 9.02)])

    # 5. 双分支更新（直角处理框）
    cx_j, cx_s, cy_u = 4.55, 10.25, 7.12
    w_j, w_s, h_u = 4.80, 5.00, 1.24

    _rect(ax, cx_j, cy_u, w_j, h_u)
    ax.text(cx_j, cy_u + 0.34, "Jacobi 同步更新 (i = 1, …, n)", ha="center", va="center", fontsize=7.55)
    ax.text(cx_j, cy_u - 0.20, r"$x_i^{(k)} = (b_i - \sum_{j \neq i} a_{ij} x_j^{(k-1)}) / a_{ii}$",
            ha="center", va="center", fontsize=7.8)

    _rect(ax, cx_s, cy_u, w_s, h_u)
    ax.text(cx_s, cy_u + 0.34, "GS / SOR 顺序松弛 (ω = 1 为 GS)", ha="center", va="center", fontsize=7.55)
    ax.text(cx_s, cy_u - 0.20, r"$x_i^{(k)} = (1-\omega)x_i^{(k-1)} + \omega x_{\mathrm{GS},i}^{(k)}$",
            ha="center", va="center", fontsize=7.8)

    ax.plot([cx, cx], [8.46, 8.10], color=LINE_BLACK, lw=0.8, zorder=5)
    _arrow(ax, [(cx, 8.10), (cx_j, 8.10), (cx_j, cy_u + h_u / 2)],
           label="Jacobi", label_pos=(5.85, 8.10), fs=7.0)
    _arrow(ax, [(cx, 8.10), (cx_s, 8.10), (cx_s, cy_u + h_u / 2)],
           label="GS / SOR", label_pos=(8.95, 8.10), fs=7.0)

    ax.plot([cx_j, cx_j, cx], [cy_u - h_u / 2, 6.28, 6.28], color=LINE_BLACK, lw=0.8, zorder=5)
    ax.plot([cx_s, cx_s, cx], [cy_u - h_u / 2, 6.28, 6.28], color=LINE_BLACK, lw=0.8, zorder=5)
    _arrow(ax, [(cx, 6.28), (cx, 5.95)])

    # 6. 判断框 1：有限浮点数检查
    cy_d1, w_d1, h_d1 = 5.42, 4.10, 1.04
    _diamond(ax, cx, cy_d1, w_d1, h_d1)
    ax.text(cx, cy_d1, "x⁽ᵏ⁾、δₖ、rₖ\n均为有限值?", ha="center", va="center", fontsize=7.45)

    cx_ov = 12.45
    _rect(ax, cx_ov, cy_d1, 3.55, 0.84)
    ax.text(cx_ov, cy_d1 + 0.17, "回退 x ← x⁽ᵏ⁻¹⁾", ha="center", va="center", fontsize=7.4)
    ax.text(cx_ov, cy_d1 - 0.19, "记为“数值溢出”", ha="center", va="center", fontsize=7.4)
    _arrow(ax, [(cx + w_d1 / 2, cy_d1), (cx_ov - 3.55 / 2, cy_d1)],
           label="否", label_pos=(9.98, cy_d1 + 0.20), fs=7.3)

    # 7. 记录本步指标
    cy_rec = 4.22
    _rect(ax, cx, cy_rec, 7.60, 0.60)
    ax.text(cx, cy_rec, "记录步数 k、步间增量 δₖ、残差 rₖ 与真实误差 eₖ",
            ha="center", va="center", fontsize=7.55)
    _arrow(ax, [(cx, cy_d1 - h_d1 / 2), (cx, cy_rec + 0.30)],
           label="是", label_pos=(cx + 0.30, 4.71), fs=7.3)

    # 8. 判断框 2：停机条件 δ_k < ε
    cy_d2, w_d2, h_d2 = 3.16, 3.30, 0.88
    _diamond(ax, cx, cy_d2, w_d2, h_d2)
    ax.text(cx, cy_d2, "δₖ < ε ?", ha="center", va="center", fontsize=7.7)
    _arrow(ax, [(cx, cy_rec - 0.30), (cx, cy_d2 + h_d2 / 2)])

    cy_st = 2.08
    _rect(ax, cx, cy_st, 2.70, 0.52)
    ax.text(cx, cy_st, "记为“收敛”", ha="center", va="center", fontsize=7.55)
    _arrow(ax, [(cx, cy_d2 - h_d2 / 2), (cx, cy_st + 0.26)],
           label="是", label_pos=(cx + 0.30, 2.54), fs=7.3)

    # 9. 判断框 3：步数上限 k < K
    cx_d3, w_d3, h_d3 = 3.35, 2.85, 0.88
    _diamond(ax, cx_d3, cy_d2, w_d3, h_d3)
    ax.text(cx_d3, cy_d2, "k < K ?", ha="center", va="center", fontsize=7.7)
    _arrow(ax, [(cx - w_d2 / 2, cy_d2), (cx_d3 + w_d3 / 2, cy_d2)],
           label="否", label_pos=(5.32, cy_d2 + 0.20), fs=7.3)

    _rect(ax, cx_d3, cy_st, 3.10, 0.52)
    ax.text(cx_d3, cy_st, "记为“达到迭代上限”", ha="center", va="center", fontsize=7.4)
    _arrow(ax, [(cx_d3, cy_d2 - h_d3 / 2), (cx_d3, cy_st + 0.26)],
           label="否", label_pos=(cx_d3 + 0.30, 2.54), fs=7.3)

    # 左侧循环递增 k <- k + 1
    cx_lp, cy_lp = 0.95, 5.95
    _rect(ax, cx_lp, cy_lp, 1.36, 0.54)
    ax.text(cx_lp, cy_lp, "k ← k + 1", ha="center", va="center", fontsize=7.6)
    _arrow(ax, [(cx_d3 - w_d3 / 2, cy_d2), (cx_lp, cy_d2), (cx_lp, cy_lp - 0.27)],
           label="是", label_pos=(1.46, cy_d2 + 0.20), fs=7.3)
    _arrow(ax, [(cx_lp, cy_lp + 0.27), (cx_lp, 8.74), (cx - 4.60 / 2, 8.74)])

    # 10. 输出（标准平行四边形）与结束
    cy_out, w_out, h_out = 1.22, 7.60, 0.58
    _parallelogram(ax, cx, cy_out, w_out, h_out, skew=0.24)
    ax.text(cx, cy_out, "输出解向量 x、步数 k、退出状态及收敛轨迹",
            ha="center", va="center", fontsize=7.55)

    _arrow(ax, [(cx_d3, cy_st - 0.26), (cx_d3, cy_out), (cx - w_out / 2 + 0.01, cy_out)])
    _arrow(ax, [(cx, cy_st - 0.26), (cx, cy_out + h_out / 2)])
    _arrow(ax, [(cx_ov, cy_d1 - 0.42), (cx_ov, cy_out), (cx + w_out / 2 - 0.01, cy_out)])

    cy_end = 0.42
    _stadium(ax, cx, cy_end, 2.10, 0.54)
    ax.text(cx, cy_end, "结束", ha="center", va="center", fontsize=8.1)
    _arrow(ax, [(cx, cy_out - h_out / 2), (cx, cy_end + 0.27)])

    _save(fig, out_dir, "08_迭代求解器算法流程图")


def generate_all_diagrams(project_root):
    fig_dir = Path(project_root) / "实验曲线"
    plot_overall_framework(fig_dir)
    plot_rural_feeder_schematic(fig_dir)
    plot_solver_flowchart(fig_dir)


if __name__ == "__main__":
    generate_all_diagrams(Path(__file__).resolve().parent)
