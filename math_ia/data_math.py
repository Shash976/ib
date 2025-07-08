import pandas as pd
import numpy as np

# Load data
years = [2016, 2020, 2024]
files = {year: fr"C:\Users\shash\OneDrive - Nord Anglia Education\IA\Math\working\stock_changes_{year}.csv" for year in years}

data = {year: pd.read_csv(files[year]) for year in years}


# Define industry classifications
sectors = {
    "Technology": ["Alphabet", "Amazon", "AMD", "Nvidia", "Microsoft", "Apple", "Oracle"],
    "Finance": ["Goldman Sachs", "JP Morgan", "Bank of America", "Visa", "American Express", "Berkshire Hathaway"],
    "Defense": ["Lockheed Martin", "RTX", "General Dynamics"],
    "Energy": ["ExxonMobil", "Chevron"],
    "Utilities": ["Duke Energy", "Southern Company"],
    "Entertainment": ["Netflix", "Disney", "Comcast", "Paramount"],
    "Telecommunications": ["T-Mobile", "AT&T", "Verizon"],
    "Automobiles": ["Ford", "Tesla", "General Motors", "Toyota"],
    "Healthcare": ["UnitedHealth", "Pfizer", "CVS", "Amgen", "Johnson and Johnson"],
    "Consumer Staples": ["Walmart", "Target", "Coca Cola"]
}

# Function to compute acceleration (second derivative)
def calculate_acceleration(df):
    df_sorted = df.sort_values(by="Date")
    acceleration = df_sorted.iloc[:, 1:].diff().diff().dropna()  # Second derivative
    return acceleration.mean()

# Function to compute cumulative impact using the trapezoidal rule
def calculate_cumulative_impact(df):
    df_sorted = df.sort_values(by="Date")
    integration_results = {}
    for col in df_sorted.columns[1:]:
        integration_results[col] = np.trapz(df_sorted[col], dx=1)  # Total movement over time
    return integration_results

# Function to get sector-wise analysis
def get_sector_analysis(year, df):
    sector_analysis = {}
    for sector, companies in sectors.items():
        relevant_cols = [col for col in df.columns if any(company in col for company in companies)]
        if relevant_cols:
            sector_df = df[["Date"] + relevant_cols]
            avg_acceleration = calculate_acceleration(sector_df)
            total_cumulative_impact = calculate_cumulative_impact(sector_df)
            sector_analysis[sector] = {
                "average_acceleration": avg_acceleration.mean(),
                "total_cumulative_impact": sum(total_cumulative_impact.values())
            }
    return sector_analysis

# Perform calculations
results = {}

for year in years:
    df = data[year]
    acceleration = calculate_acceleration(df)
    cumulative_impact = calculate_cumulative_impact(df)
    sector_analysis = get_sector_analysis(year, df)

    results[year] = {
        "acceleration": acceleration,  # Average acceleration (second derivative)
        "cumulative_impact": cumulative_impact,  # Total change over election period
        "sector_analysis": sector_analysis  # Sector-wise analysis
    }

# Display results
for year in years:
    print(f"\n--- {year} Election Impact ---")
    print(f"Overall Average Acceleration (Second Derivative):\n{results[year]['acceleration']}\n")
    print(f"Overall Cumulative Impact (Total Change Over Period):\n{results[year]['cumulative_impact']}\n")

    print(f"Sector-Wise Analysis:")
    for sector, metrics in results[year]["sector_analysis"].items():
        print(f"  {sector}:")
        print(f"    - Average Acceleration: {metrics['average_acceleration']:.6f}")
        print(f"    - Total Cumulative Impact: {metrics['total_cumulative_impact']:.6f}\n")
