import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge


matplotlib.use('TkAgg')
data = pd.read_excel('data_akbilgic.xlsx', skiprows=1)


def split_data(data):
    # обучение/тренировка 80/20
    train_ratio = 0.8
    split_index = int(len(data) * train_ratio)

    train = data.iloc[:split_index].copy()
    test = data.iloc[split_index:].copy()

    return train, test


data = data.sort_values('date').reset_index(drop=True)

train, test = split_data(data)

# данные для обучения
x_train = train.drop(columns=['ISE', 'date'])
y_train = train['ISE']

# y=kx+b линейная регрессия
model = LinearRegression()
model.fit(x_train, y_train)
print('Модель обучена')

print(f'коэф-ты {model.coef_}')
print(f'свободный член {model.intercept_}')

# данные для теста
x_test = test.drop(columns=['ISE', 'date'])
y_test = test['ISE']

# сравнение с предиктом
y_pred = model.predict(x_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

plt.figure(figsize=(12, 6))

plt.plot(y_test.to_numpy(), label='реальные ISE')
plt.plot(y_pred, label='предсказанные ISE')

plt.title('Сравнение реальных и предсказанных ISE')
plt.xlabel('Номер наблюдения в тестовой выборке')
plt.ylabel('ISE')
plt.legend()
plt.grid(True)

plt.show()

# с исп полиномиальной функции

degrees = [1, 2, 3, 4]
r2_train = []
r2_test = []
mae_train = []
mae_test = []

for degree in degrees:
    polymodel = make_pipeline(StandardScaler(),
                              PolynomialFeatures(degree, include_bias=False),
                              LinearRegression())

    polymodel.fit(x_train, y_train)

    pred_train = polymodel.predict(x_train)
    pred_test = polymodel.predict(x_test)

    r2_train.append(r2_score(y_train, pred_train))
    r2_test.append(r2_score(y_test, pred_test))
    mae_train.append(mean_absolute_error(y_train, pred_train))
    mae_test.append(mean_absolute_error(y_test, pred_test))

    print(f'Степень {degree}: '
          f'R² train = {r2_train[-1]:.4f}, '
          f'R² test = {r2_test[-1]:.4f}, '
          f'MAE test = {mae_test[-1]:.6f}')

plt.figure(figsize=(10, 6))

plt.plot(degrees, mae_train, marker='o', label='Обучающая выборка')
plt.plot(degrees, mae_test, marker='o', label='Тестовая выборка')

plt.title('Зависимость MAE от степени полинома')
plt.xlabel('Степень полинома')
plt.ylabel('MAE')
plt.xticks(degrees)
plt.legend()
plt.grid(True)

plt.show()

plt.figure(figsize=(10, 6))

plt.plot(degrees, r2_train, marker='o', label='Обучающая выборка')
plt.plot(degrees, r2_test, marker='o', label='Тестовая выборка')

plt.title('Зависимость R² от степени полинома')
plt.xlabel('Степень полинома')
plt.ylabel('R²')
plt.xticks(degrees)
plt.legend()
plt.grid(True)

plt.show()

# с исп регуляризации


# Регуляризация Ridge для полинома 4-й степени

alphas = [0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000]

ridge_r2_train = []
ridge_r2_test = []
ridge_mae_train = []
ridge_mae_test = []

for alpha in alphas:
    ridge_model = make_pipeline(
        PolynomialFeatures(degree=4, include_bias=False),
        StandardScaler(),
        Ridge(alpha=alpha)
    )

    ridge_model.fit(x_train, y_train)

    pred_train = ridge_model.predict(x_train)
    pred_test = ridge_model.predict(x_test)

    ridge_r2_train.append(r2_score(y_train, pred_train))
    ridge_r2_test.append(r2_score(y_test, pred_test))

    ridge_mae_train.append(mean_absolute_error(y_train, pred_train))
    ridge_mae_test.append(mean_absolute_error(y_test, pred_test))

    print(f'Alpha = {alpha}: '
          f'R² train = {ridge_r2_train[-1]:.4f}, '
          f'R² test = {ridge_r2_test[-1]:.4f}, '
          f'MAE test = {ridge_mae_test[-1]:.6f}')

plt.figure(figsize=(10, 6))

plt.plot(alphas, ridge_r2_train, marker='o', label='Обучающая выборка')
plt.plot(alphas, ridge_r2_test, marker='o', label='Тестовая выборка')

plt.xscale('log')
plt.title('Зависимость R² от коэффициента регуляризации')
plt.xlabel('Коэффициент регуляризации α')
plt.ylabel('R²')
plt.grid(True)
plt.legend()

plt.show()

plt.figure(figsize=(10, 6))

plt.plot(alphas, ridge_mae_train, marker='o', label='Обучающая выборка')
plt.plot(alphas, ridge_mae_test, marker='o', label='Тестовая выборка')

plt.xscale('log')
plt.title('Зависимость MAE от коэффициента регуляризации')
plt.xlabel('Коэффициент регуляризации α')
plt.ylabel('MAE')
plt.grid(True)
plt.legend()

plt.show()