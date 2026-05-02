import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Resolve paths relative to this file (project layout: parent has student_data.csv)
base = Path(__file__).parent
data_path = base.parent / 'student_data.csv'
static_dir = base / 'static'
static_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(data_path)

# Fix column names automatically
df.columns = df.columns.str.lower()

# Scatter plot
plt.figure()
sns.scatterplot(x='hours', y='marks', hue='result', data=df)
plt.title("Study Hours vs Marks")
plt.savefig(str(static_dir / 'graph1.png'))
plt.close()

# Attendance vs Result
plt.figure()
sns.boxplot(x='result', y='attendance', data=df)
plt.title("Attendance vs Result")
plt.savefig(str(static_dir / 'graph2.png'))
plt.close()