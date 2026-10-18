import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('TkAgg')
from matplotlib import pyplot as plt

# 1
x1 = np.linspace(0.1, 10, 25)
x2 = np.linspace(0.1, 10, 25)


x1, x2 = np.meshgrid(x1, x2)

x1 = x1.ravel()
x2 = x2.ravel()

y = np.tan(x1) * (1/np.tan(x2))

df = pd.DataFrame({'x1': x1, 'x2': x2, 'y': y})
df.to_csv('lab2/data.csv', index=False)

# 2
data = pd.read_csv('lab2/data.csv')

fix_x2 = data['x2'].iloc[0]
filter_fg = data[data['x2'] == fix_x2]
print(filter_fg.head())
fix_x1 = data['x1'].iloc[0]
filter_sg = data[data['x1'] == fix_x1]

#1 graph x2 const
plt.figure()
plt.plot(filter_fg.x1, filter_fg.y, marker='o')
plt.grid(True)
plt.show()

#2 graph x1 const
plt.figure()
plt.plot(filter_sg.x2, filter_sg.y, marker='o')
plt.grid(True)
plt.show()

# 3
