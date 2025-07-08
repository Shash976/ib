import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import simps
import os


# Define sectors with corresponding stocks
sectors = {
    "Technology": ["Alphabet", "Amazon", "Apple","Meta", "Microsoft", "Nvidia"],
    "Finance": ["Goldman Sachs", "JP Morgan", "Bank of America", "Visa"],
    "Defense": ["Lockheed Martin", "RTX", "General Dynamics"],
    "Energy": ["ExxonMobil", "Chevron"],
    "Utilities": ["Duke Energy", "Southern Company"],
    "Entertainment": ["Netflix", "Disney", "Comcast"],
    "Telecommunications": ["T-Mobile", "AT&T", "Verizon"],
    "Automobiles": ["Ford", "Tesla", "General Motors"],
    "Healthcare": ["UnitedHealth", "Pfizer", "CVS", "Amgen"],
    "Consumer Staples": ["Walmart", "Target", "Coca Cola"],
    "S&P 500": ["S&P500"]
}


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import simps

# File paths - Update these with actual paths
files = {
    "2016": r"C:\Users\shash\OneDrive - Nord Anglia Education\IA\Math\working\stock_changes_2016.csv",
    "2020": r"C:\Users\shash\OneDrive - Nord Anglia Education\IA\Math\working\stock_changes_2020.csv",
    "2024": r"C:\Users\shash\OneDrive - Nord Anglia Education\IA\Math\working\stock_changes_2024.csv"
}


# Define before and after election periods
days_before = 5
days_after = 4 # Election day is included

# Function to compute integration using Simpson's Rule
def compute_integration(data, start, end):
    return simps(data[start:end], dx=1) if len(data[start:end]) > 1 else 0

# Store results
integration_results = {}

# Process each election year
for year, file_path in files.items():
    df = pd.read_csv(file_path)
    df.set_index("Date", inplace=True)
    df_numeric = df.apply(pd.to_numeric, errors="coerce")  # Convert all to numeric

    # Get index ranges
    election_index = days_before  # Assuming election day is at index 5
    start_before = 0
    end_before = election_index

    start_after = election_index + 1
    end_after = start_after + days_after

    # Store integration results for this year
    integration_results[year] = {"Before Election": {}, "After Election": {}}

    for sector, stocks in sectors.items():
        before_integral = 0
        after_integral = 0

        for stock in stocks:
            if stock in df_numeric.columns:
                before_integral += compute_integration(df_numeric[stock].values, start_before, end_before)
                after_integral += compute_integration(df_numeric[stock].values, start_after, end_after)

        integration_results[year]["Before Election"][sector] = before_integral
        integration_results[year]["After Election"][sector] = after_integral

# Convert results to DataFrame
df_results = pd.concat(
    {year: pd.DataFrame(integration_results[year]) for year in files.keys()}, axis=1
)

# Save results to CSV
df_results.to_csv("sectorwise_integration_results.csv")

# Generate sector-wise bar plots
for sector in sectors.keys():
    plt.figure(figsize=(8, 5))
    before_values = [integration_results[year]["Before Election"][sector] for year in files.keys()]
    after_values = [integration_results[year]["After Election"][sector] for year in files.keys()]
    
    x_labels = list(files.keys())  # ["2016", "2020", "2024"]
    x_pos = np.arange(len(x_labels))

    plt.bar(x_pos - 0.2, before_values, width=0.4, color="red", label="Before Election")
    plt.bar(x_pos + 0.2, after_values, width=0.4, color="green", label="After Election")

    plt.xticks(x_pos, x_labels)
    plt.xlabel("Election Year")
    plt.ylabel("Cumulative Percentage Change (Integration)")
    plt.title(f"Cumulative Impact on {sector}: Before vs. After Elections")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.7)

    # Save the figure
    plt.savefig(f"graphs/{sector}_before_after_integration.png")
    plt.close()  # Close to prevent excessive memory use

print("✅ Integration results saved in 'sectorwise_integration_results.csv'.")
print("✅ Sector-wise comparison plots saved as PNG files.")



