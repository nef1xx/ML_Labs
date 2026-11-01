from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.exceptions import ConvergenceWarning
import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore', category=ConvergenceWarning)


path = Path(__file__).with_name('Training Dataset.arff')
records, meta = arff.loadarff(path)
data = pd.DataFrame(records)
data = data.apply(lambda column: column.map(lambda value: int(value.decode()) if isinstance(value, bytes) else int(value)))
print('Количество строк:', len(data))
print('Количество признаков:', len(data.columns) - 1)
print('Распределение по классам:', data['Result'].value_counts().to_dict())


def split_data(data):
    feature_names = data.columns.drop('Result').tolist()
    group_ids = data.groupby(feature_names, sort=False).ngroup().to_numpy()
    groups = np.unique(group_ids)
    rng = np.random.default_rng(42)
    rng.shuffle(groups)
    n_train = int(len(groups) * 0.6)
    n_val = int(len(groups) * 0.8)

    train = data.loc[np.isin(group_ids, groups[:n_train])].copy()
    val = data.loc[np.isin(group_ids, groups[n_train:n_val])].copy()
    test = data.loc[np.isin(group_ids, groups[n_val:])].copy()
    return train, val, test

train, val, test = split_data(data)
print(f'Обучающая выборка: {len(train)}, Валидационная выборка: {len(val)}, Тестовая выборка: {len(test)}')

x_train = train.drop(columns=['Result'])
y_train = train['Result']
x_val = val.drop(columns=['Result'])
y_val = val['Result']
x_test = test.drop(columns=['Result'])
y_test = test['Result']

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_val_scaled = scaler.transform(x_val)
x_test_scaled = scaler.transform(x_test)


def evaluate_on_train_val(model):
    model.fit(x_train_scaled, y_train)
    train_accuracy = accuracy_score(y_train, model.predict(x_train_scaled))
    val_accuracy = accuracy_score(y_val, model.predict(x_val_scaled))
    return train_accuracy, val_accuracy


def plot_scores(values, train_scores, val_scores, xlabel, title, filename, logarithmic=False):
    plt.figure(figsize=(10, 6))
    plt.plot(values, train_scores, marker='o', label='Обучающая выборка')
    plt.plot(values, val_scores, marker='o', label='Валидационная выборка')
    if logarithmic:
        plt.xscale('log')
    plt.xlabel(xlabel)
    plt.ylabel('Точность')
    plt.title(title)
    plt.ylim(0, 1.02)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(__file__).with_name(filename), dpi=150)
    plt.show()


p_rates = [0.001, 0.01, 0.1, 1.0]
p_r_train, p_r_val = [], []
for rate in p_rates:
    model = Perceptron(eta0=rate, penalty='l2', alpha=0.0001,
                       max_iter=1000, random_state=42)
    score_train, score_val = evaluate_on_train_val(model)
    p_r_train.append(score_train)
    p_r_val.append(score_val)
    print(f'Персептрон, скорость обучения={rate}: обучающая={score_train:.4f}, валидационная={score_val:.4f}')

best_p_rate = p_rates[int(np.argmax(p_r_val))]
plot_scores(p_rates, p_r_train, p_r_val, 'Скорость обучения eta0',
            'Персептрон: точность и скорость обучения', '01_perceptron_rate.png', True)

p_alphas = [0.00001, 0.0001, 0.001, 0.01]
p_a_train, p_a_val = [], []
for alpha in p_alphas:
    model = Perceptron(eta0=best_p_rate, penalty='l2', alpha=alpha,
                       max_iter=1000, random_state=42)
    score_train, score_val = evaluate_on_train_val(model)
    p_a_train.append(score_train)
    p_a_val.append(score_val)
    print(f'Персептрон, регуляризация={alpha}: обучающая={score_train:.4f}, валидационная={score_val:.4f}')

best_p_alpha = p_alphas[int(np.argmax(p_a_val))]
plot_scores(p_alphas, p_a_train, p_a_val, 'Регуляризация alpha',
            'Персептрон: точность и регуляризация', '02_perceptron_alpha.png', True)


def make_mlp(rate=0.001, alpha=0.0001, solver='adam'):
    return MLPClassifier(hidden_layer_sizes=(32,), activation='relu',
                         learning_rate_init=rate, alpha=alpha,
                         solver=solver, max_iter=200,
                         n_iter_no_change=15, random_state=42)


m_rates = [0.0001, 0.001, 0.01]