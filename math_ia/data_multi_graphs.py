import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load CSV files with correct format
percentage_change_df = pd.read_csv("sector_wise_percentage_change.csv", header=[0, 1], index_col=0)
first_derivative_df = pd.read_csv("sectorwise_first_derivative_results.csv", header=[0, 1], index_col=0)
integration_df = pd.read_csv("sectorwise_integration_results.csv", header=[0, 1], index_col=0)

# Define sector names
sectors = [
    "Technology", "Finance", "Defense", "Energy", "Utilities",
    "Entertainment", "Telecommunications", "Automobiles",
    "Healthcare", "Consumer Staples", "S&P 500"
]

# Colors for different elections
colors = {"2016": "green", "2020": "orange", "2024": "blue"}
heatmap_cmap = "coolwarm"  # Colormap for heatmap

# Generate plots for each sector
for sector in sectors:
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))  # Increased width for better spacing
    plt.subplots_adjust(wspace=0.3, hspace=0.4)  # Adjust spacing between subplots
    
    ## 1️⃣ (a) Percentage Change Graph
    ax1 = axes[0, 0]
    for year in ["2016", "2020", "2024"]:
        ax1.plot(
            percentage_change_df.index,
            percentage_change_df[(year, sector)] * 100,  # Convert decimal to percentage
            label=f"{year} Election", marker="o", linestyle="-", color=colors[year]
        )
    ax1.axvline(x=0, color="red", linestyle="--", label="Election Day")
    ax1.set_title(f"(a) Stock Percentage Change - {sector}")
    ax1.set_xlabel("Days Relative to Election")
    ax1.set_ylabel("Daily % Change")
    ax1.legend()
    ax1.set_xticks(range(-4, 6))  # Ensures all x-values are shown
    ax1.grid(True)
    
    ## 2️⃣ (b) First Derivative Graph
    ax2 = axes[0, 1]
    for year in ["2016", "2020", "2024"]:
        ax2.plot(first_derivative_df.index, first_derivative_df[(year, sector)], 
                 label=f"{year} Election", marker="o", linestyle="-", color=colors[year])
    ax2.axvline(x=0, color="red", linestyle="--", label="Election Day")
    ax2.set_title(f"(b) First Derivative (Rate of Change) - {sector}")
    ax2.set_xlabel("Days Relative to Election")
    ax2.set_ylabel("Rate of Change of % Change")
    ax2.legend()
    ax2.set_xticks(range(-4, 6))  # Ensures all x-values are shown
    ax2.grid(True)

    ## 3️⃣ (c) First Derivative Heatmap (Scaled by 10^-2)
    ax3 = axes[1, 0]
    heatmap_data = first_derivative_df.loc[:, (["2016", "2020", "2024"], sector)].droplevel(1, axis=1).T * 100  # Scale to multiples of 10^-2
    sns.heatmap(heatmap_data, cmap=heatmap_cmap, annot=True, fmt=".2f", linewidths=0.5, ax=ax3)
    ax3.set_title(f"(c) Heatmap of First Derivative - {sector} (×10⁻²)")
    ax3.set_xlabel("Days Relative to Election")
    ax3.set_ylabel("Election Year")
    
    # Adjust heatmap shape
    ax3.set_aspect(1)  # Makes it more rectangular

    ## 4️⃣ (d) Integration Before vs After Bar Graph
    ax4 = axes[1, 1]
    before_values = [integration_df.loc[sector, (year, "Before Election")] for year in ["2016", "2020", "2024"]]
    after_values = [integration_df.loc[sector, (year, "After Election")] for year in ["2016", "2020", "2024"]]
    
    x_labels = ["2016", "2020", "2024"]
    width = 0.35
    x = np.arange(len(x_labels))

    ax4.bar(x - width/2, before_values, width, label="Before Election", color="#fc7b03")
    ax4.bar(x + width/2, after_values, width, label="After Election", color="blue")
    
    ax4.set_xticks(x)
    ax4.set_xticklabels(x_labels)
    ax4.set_title(f"(d) Integration Before vs After - {sector}")
    ax4.set_xlabel("Election Year")
    ax4.set_ylabel("Cumulative Impact (Integration)")
    ax4.legend()

    # Adjust layout and save figure
    plt.tight_layout()
    plt.savefig(f"graphs/{sector}_composite_analysis.png")
    plt.close()

print("✅ Composite sector-wise analysis images saved successfully.")
