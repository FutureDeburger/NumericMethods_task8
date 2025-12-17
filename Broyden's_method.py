import numpy as np


# Вариант 17
def f(x):

    return np.array([
        np.cos(x[0]) + x[1] - 1.5,
        2 * x[0] - np.sin(x[1] - 0.5) - 1
    ])


def broyden_method(f, x0, B0=None, tol=1e-10, max_iter=100, h=1e-7):

    n = len(x0)
    x = x0.copy()

    # Начальное приближение якобиана
    if B0 is None:
        B = np.zeros((n, n))
        for j in range(n):
            ej = np.zeros(n)
            ej[j] = 1
            # Приближение j-го столбца якобиана через конечные разности
            B[:, j] = (f(x + h * ej) - f(x)) / h
    else:
        B = B0.copy()

    fx = f(x)
    history = [x.copy()]

    for k in range(max_iter):
        # Решаем систему B * delta_x = -f(x)
        delta_x = np.linalg.solve(B, -fx)

        # Обновляем x и вычисляем f(x_{k+1})
        x_new = x + delta_x
        fx_new = f(x_new)

        # Проверка сходимости
        if np.linalg.norm(fx_new) < tol:
            print(f"Решение найдено за {k + 1} итераций")
            return x_new, history

        # Обновляем приближение якобиана по правилу Бройдена
        delta_f = fx_new - fx
        B = B + np.outer(delta_f - B @ delta_x, delta_x) / (delta_x @ delta_x)

        # Обновляем переменные для следующей итерации
        x = x_new
        fx = fx_new
        history.append(x.copy())

        print(f"Итерация {k + 1}: x = [{x[0]:.10f}, {x[1]:.10f}], ||f(x)|| = {np.linalg.norm(fx):.10e}")

    print(f"Достигнуто максимальное число итераций ({max_iter})")
    return x, history


def find_solutions(f, initial_guesses):

    solutions = []

    for i, x0 in enumerate(initial_guesses):
        print(f"\nНачальное приближение {i + 1}: x0 = [{x0[0]:.2f}, {x0[1]:.2f}]")
        try:
            solution, history = broyden_method(f, x0, tol=1e-12, max_iter=50)

            is_new = True
            for sol in solutions:
                if np.linalg.norm(solution - sol) < 1e-6:
                    is_new = False
                    break

            if is_new:
                solutions.append(solution)
                print(f"Найдено решение: x = [{solution[0]:.12f}, {solution[1]:.12f}]")
                print(f"Проверка: f1 = {f(solution)[0]:.2e}, f2 = {f(solution)[1]:.2e}")
        except Exception as e:
            print(f"Ошибка: {e}")

    return solutions


if __name__ == "__main__":
    initial_guesses = [
        np.array([0.0, 0.0]),
        np.array([1.0, 1.0]),
        np.array([0.5, 0.5]),
        np.array([-0.5, 1.0]),
        np.array([1.0, 0.0]),
    ]

    print("Решение системы уравнений методом Бройдена:")
    print("f1(x, y) = cos(x) + y - 1.5 = 0")
    print("f2(x, y) = 2x - sin(y - 0.5) - 1 = 0")

    solutions = find_solutions(f, initial_guesses)


    print("Найденные решения:")
    for i, sol in enumerate(solutions):
        print(f"Решение {i + 1}: x = {sol[0]:.8f}, y = {sol[1]:.8f}")
        print(f"Проверка: f1(x, y) = {f(sol)[0]:.2e}, f2(x, y) = {f(sol)[1]:.2e}")