import numpy as np
from scipy.optimize import broyden1, fsolve, least_squares
import time

# два набора параметров из таблицы 1
scenarios = {
    'слабосвязанный рынок': dict(A1=100, A2=120, b11=0.8, b22=0.9, b12=0.3, b21=0.25, c1=0.15, c2=0.18),
    'сильносвязанный рынок': dict(A1=100, A2=120, b11=0.7, b22=0.75, b12=0.5, b21=0.45, c1=0.08, c2=0.09),
}

def make_f(p):
    # спрос экспоненциальный, предложение квадратичное
    def f(x):
        p1, p2 = x
        D1 = p['A1'] * np.exp(-p['b11']*p1 + p['b12']*p2)
        D2 = p['A2'] * np.exp(-p['b22']*p2 + p['b21']*p1)
        S1 = p['c1'] * p1**2
        S2 = p['c2'] * p2**2
        return np.array([D1 - S1, D2 - S2])
    return f

def newton(f, x0, tol=1e-12, max_iter=50):
    x = x0.astype(float)
    h = 1e-8
    for i in range(max_iter):
        J = np.zeros((2, 2))
        for j in range(2):
            e = np.zeros(2); e[j] = h
            J[:, j] = (f(x + e) - f(x - e)) / (2*h)
        dx = np.linalg.solve(J, -f(x))
        x = x + dx
        if np.linalg.norm(f(x)) < tol:
            break
    return x

def simple_iter(p, lam=0.1, max_iter=5000, tol=1e-10):
    # вид P = Ф(P), релаксация lam (без неё на сильносвязанном расходится)
    x = np.array([5.0, 5.0])
    for i in range(max_iter):
        p1, p2 = x
        new = np.array([
            np.sqrt(p['A1']/p['c1'] * np.exp(-p['b11']*p1 + p['b12']*p2)),
            np.sqrt(p['A2']/p['c2'] * np.exp(-p['b22']*p2 + p['b21']*p1)),
        ])
        x_new = x + lam*(new - x)
        if np.linalg.norm(x_new - x) < tol:
            return x_new
        x = x_new
    return x

x0 = np.array([5.0, 5.0])

for name, p in scenarios.items():
    f = make_f(p)
    res = []

    t0 = time.time(); sol = newton(f, x0); res.append(['Ньютон', sol, time.time()-t0])
    t0 = time.time(); sol = fsolve(f, x0); res.append(['fsolve', sol, time.time()-t0])
    t0 = time.time(); sol = broyden1(f, x0); res.append(['Бройден', sol, time.time()-t0])
    t0 = time.time(); sol = simple_iter(p); res.append(['Простая итерация', sol, time.time()-t0])
    t0 = time.time(); sol = least_squares(f, x0, ftol=1e-12, xtol=1e-12).x
    res.append(['Левенберг-Марквардт', sol, time.time()-t0])

    print(f'=== {name} ===')
    print('метод                | P1      | P2      | время, с | невязка')
    for label, sol, t in res:
        print(f'{label:<20} | {sol[0]:.4f}  | {sol[1]:.4f}  | {t:.4f}    | {np.linalg.norm(f(sol)):.2e}')
    print()
