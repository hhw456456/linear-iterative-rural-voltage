import numpy as np


def solve_iterative(A, b, method="GS", x0=None, tol=1e-5, max_iter=20000,
                    omega=1.0, x_star=None):
    """用 Jacobi、Gauss-Seidel 或 SOR 方法求解线性方程组 Ax = b。"""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = A.shape[0]
    x = np.zeros(n, dtype=float) if x0 is None else np.array(x0, dtype=float)
    diag = np.diag(A)

    increments = [np.nan]
    residuals = [float(np.linalg.norm(b - A @ x, ord=np.inf))]
    errors = [float(np.linalg.norm(x - x_star, ord=np.inf)) if x_star is not None else np.nan]
    status = "达到迭代上限"
    steps = 0

    for k in range(1, max_iter + 1):
        x_old = x.copy()
        with np.errstate(over="ignore", invalid="ignore"):
            if method == "Jacobi":
                x_new = np.empty_like(x_old)
                for i in range(n):
                    off_diag = A[i, :i] @ x_old[:i] + A[i, i + 1:] @ x_old[i + 1:]
                    x_new[i] = (b[i] - off_diag) / diag[i]
                x = x_new
            else:
                for i in range(n):
                    lower = A[i, :i] @ x[:i]
                    upper = A[i, i + 1:] @ x_old[i + 1:]
                    x_gs = (b[i] - lower - upper) / diag[i]
                    if method == "GS":
                        x[i] = x_gs
                    else:
                        x[i] = (1.0 - omega) * x_old[i] + omega * x_gs

        if not np.all(np.isfinite(x)):
            x = x_old
            status = "数值溢出"
            break

        with np.errstate(over="ignore", invalid="ignore"):
            inc = float(np.linalg.norm(x - x_old, ord=np.inf))
            res = float(np.linalg.norm(b - A @ x, ord=np.inf))
        if not (np.isfinite(inc) and np.isfinite(res)):
            x = x_old
            status = "数值溢出"
            break

        steps = k
        increments.append(inc)
        residuals.append(res)
        errors.append(float(np.linalg.norm(x - x_star, ord=np.inf)) if x_star is not None else np.nan)

        if inc < tol:
            status = "收敛"
            break

    return {
        "x": x,
        "steps": steps,
        "last_increment": increments[-1],
        "residual": float(np.linalg.norm(b - A @ x, ord=np.inf)),
        "true_error": float(np.linalg.norm(x - x_star, ord=np.inf)) if x_star is not None else np.nan,
        "status": status,
        "converged": status == "收敛",
        "increments": increments,
        "residuals": residuals,
        "errors": errors,
    }


def gaussian_elimination(A, b):
    """列主元 Gauss 消去法求解 Ax = b。"""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = A.shape[0]
    aug = np.column_stack((A.copy(), b.copy()))

    for k in range(n - 1):
        pivot = k + int(np.argmax(np.abs(aug[k:, k])))
        if abs(aug[pivot, k]) < 1e-15:
            raise np.linalg.LinAlgError("主元接近零，矩阵奇异")
        if pivot != k:
            aug[[k, pivot]] = aug[[pivot, k]]
        for i in range(k + 1, n):
            factor = aug[i, k] / aug[k, k]
            aug[i, k:] -= factor * aug[k, k:]
            aug[i, k] = 0.0

    if abs(aug[n - 1, n - 1]) < 1e-15:
        raise np.linalg.LinAlgError("末行主元接近零，无法回代")

    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        x[i] = (aug[i, -1] - aug[i, i + 1:n] @ x[i + 1:n]) / aug[i, i]
    return x


def iteration_matrix(A, method, omega=1.0):
    """构造对应迭代格式的迭代矩阵 G。"""
    A = np.asarray(A, dtype=float)
    D = np.diag(np.diag(A))
    L = np.tril(A, k=-1)
    U = np.triu(A, k=1)
    if method == "Jacobi":
        return -np.linalg.solve(D, L + U)
    if method == "GS":
        return -np.linalg.solve(D + L, U)
    if method == "SOR":
        return np.linalg.solve(D + omega * L, (1.0 - omega) * D - omega * U)
    raise ValueError(f"未知迭代方法: {method}")


def spectral_radius(A, method, omega=1.0):
    """计算迭代矩阵谱半径 ρ(G)。"""
    eigvals = np.linalg.eigvals(iteration_matrix(A, method, omega))
    return float(np.max(np.abs(eigvals)))
