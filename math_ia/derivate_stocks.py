import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# File paths
files = {
    "2016":r"C:\Users\shash\OneDrive - Nord Anglia Education\IA\Math\working\stock_changes_2016.csv",
    "2020":r"C:\Users\shash\OneDrive - Nord Anglia Education\IA\Math\working\stock_changes_2020.csv",
    "2024":r"C:\Users\shash\OneDrive - Nord Anglia Education\IA\Math\working\stock_changes_2024.csv"
}

# Sector mappings
sectors = {
    "Technology": ["Alphabet", "Amazon", "AMD", "Meta", "Microsoft", "Nvidia", "Oracle", "Apple"],
    "Finance": ["Goldman Sachs", "JP Morgan", "Bank of America", "Visa", "American Express", "Berkshire Hathaway"],
    "Defense": ["Lockheed Martin", "RTX", "General Dynamics"],
    "Energy": ["ExxonMobil", "Chevron"],
    "Utilities": ["Duke Energy", "Southern Company"],
    "Entertainment": ["Netflix", "Disney", "Comcast", "Paramount"],
    "Telecommunications": ["T-Mobile", "AT&T", "Verizon"],
    "Automobiles": ["Ford", "Tesla", "General Motors", "Toyota"],
    "Healthcare": ["UnitedHealth", "Pfizer", "CVS", "Amgen", "Johnson and Johnson"],
    "Consumer Staples": ["Walmart", "Target", "Coca Cola"],
    "S&P 500": ["S&P500"]
}

# Function to compute first derivative (rate of change of daily percentage change)
def compute_first_derivative(data):
    return np.gradient(data, edge_order=2)  # Computes numerical derivative

# Store results
first_derivative_results = {}

# Process each election year
for year, file_path in files.items():
    df = pd.read_csv(file_path)
    df.set_index("Date", inplace=True)
    df_numeric = df.apply(pd.to_numeric, errors="coerce")  # Convert all to numeric
    
    # Extract -5 to 6 for calculations but only use -4 to 5 for final results
    df_numeric_extended = df_numeric.iloc[-12:]  # Includes -5 and 6
    df_numeric = df_numeric.iloc[-10:]  # Only -4 to 5 for output
    first_derivative_results[year] = {}

    for sector, stocks in sectors.items():
        sector_derivatives = []

        for stock in stocks:
            if stock in df_numeric_extended.columns:
                derivative_values = compute_first_derivative(df_numeric_extended[stock].values)[1:-1]  # Use -5 to 6 but remove them in final output
                sector_derivatives.append(derivative_values)

        # Compute the average first derivative across all stocks in the sector
        if sector_derivatives:
            avg_first_derivative = np.mean(sector_derivatives, axis=0)
            first_derivative_results[year][sector] = avg_first_derivative

# Convert results to DataFrame with correct day labels
days_around_election = np.arange(-4, 6)  # Days from -4 to 5 relative to election

df_first_derivative = pd.concat(
    {year: pd.DataFrame(first_derivative_results[year], index=days_around_election) for year in files.keys()}, axis=1
)
# Save first derivative results to CSV
df_first_derivative.to_csv("sectorwise_first_derivative_results.csv")

# Generate sector-wise first derivative plots with correct x-axis labels
for sector in sectors.keys():
    plt.figure(figsize=(10, 5))

    for year in ["2024", "2020", "2016"]:
        plt.plot(days_around_election, 
                 first_derivative_results[year][sector], 
                 marker='o', linestyle='-', label=f"{year} Election")

    plt.xlabel("Days Relative to Election (0 = Election Day)")
    plt.ylabel("Rate of Change of Percentage Change (First Derivative)")
    plt.title(f"First Derivative Trends for {sector}")
    plt.xticks(days_around_election)  # Ensure correct x-axis labeling
    plt.legend()
    plt.grid(True)

    # Save the figure
    plt.savefig(f"graphs/{sector}_first_derivative.png")
    plt.close()  # Close to prevent excessive memory use

print("✅ First derivative results saved in 'sectorwise_first_derivative_results.csv' with correct day labels.")
print("✅ First derivative trend plots saved as PNG files.")