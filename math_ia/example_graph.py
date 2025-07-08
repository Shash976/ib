import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# Load CSV files with correct format
percentage_change_df = pd.read_csv("sector_wise_percentage_change.csv", header=[0, 1], index_col=0)
first_derivative_df = pd.read_csv("sectorwise_first_derivative_results.csv", header=[0, 1], index_col=0)
integration_df = pd.read_csv("sectorwise_integration_results.csv", header=[0, 1], index_col=0)

stock_changes = [
    0.7419,
1.1731,
-1.328,
2.215,
4.0371,
0.4277,
-1.141,
-0.023,
-1.998,
2.9216,
][::-1]
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.integrate import simps


days = np.arange(-4, 6)  # Days relative to election day (-4 to +5)

# Compute First Derivative (Acceleration)
first_derivative = np.gradient(stock_changes, edge_order=2)

# Compute Numerical Integration (Before and After Election)
before_integral = np.trapz(stock_changes[:5], dx=1)  # From -4 to 0
after_integral = np.trapz(stock_changes[5:], dx=1)   # From 1 to 5

# Create a Figure with 4 Plots
fig, axs = plt.subplots(2, 2, figsize=(14, 10))

# (a) Rate of Change Graph
axs[0, 0].plot(days, stock_changes, marker='o', linestyle='-', color='b', label="Rate of Change")
axs[0, 0].set_title("(a) Percentage Change Over Time")
axs[0, 0].set_xlabel("Days Relative to Election")
axs[0, 0].set_ylabel("Percentage Change (%)")
axs[0, 0].axvline(0, color='r', linestyle='--', label="Election Day")
axs[0, 0].legend()

# (b) First Derivative (Acceleration)
axs[0, 1].plot(days, first_derivative, marker='s', linestyle='-', color='g', label="First Derivative")
axs[0, 1].set_title("(b) First Derivative (Rate of Rate Change)")
axs[0, 1].set_xlabel("Days Relative to Election")
axs[0, 1].set_ylabel("Acceleration")
axs[0, 1].axvline(0, color='r', linestyle='--', label="Election Day")
axs[0, 1].legend()

# (c) Before vs. After Integration
axs[1, 0].bar(["Before Election", "After Election"], [before_integral, after_integral], color=['blue', 'green'])
axs[1, 0].set_title("(c) Cumulative Impact Before vs. After")
axs[1, 0].set_ylabel("Integrated Impact")

# (d) Heatmap of First Derivative
first_derivative_scaled = np.array(first_derivative).reshape(1, -1) * 100  # Scale values for readability
sns.heatmap(first_derivative_scaled, annot=True, cmap="coolwarm", fmt=".2f", xticklabels=days, yticklabels=["1st Derivative"], ax=axs[1, 1])
axs[1, 1].set_title("(d) First Derivative Heatmap (Scaled by 10⁻²)")

plt.tight_layout()
plt.savefig("example_graph.png")

# Print Results
print(f"First Derivative (Acceleration) Values: {first_derivative}")
print(f"Integration Before Election: {before_integral}")
print(f"Integration After Election: {after_integral}")
