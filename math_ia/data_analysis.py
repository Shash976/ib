import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.integrate import simps

# Load data for each election year
def load_data():
    data_2024 = pd.read_csv(r"C:\Users\shash\OneDrive - Nord Anglia Education\IA\Math\working\stock_data_2024.csv", parse_dates=["Date"], index_col="Date")
    data_2020 = pd.read_csv(r"C:\Users\shash\OneDrive - Nord Anglia Education\IA\Math\working\stock_data_2020.csv", parse_dates=["Date"], index_col="Date")
    data_2016 = pd.read_csv(r"C:\Users\shash\OneDrive - Nord Anglia Education\IA\Math\working\stock_data_2016.csv", parse_dates=["Date"], index_col="Date")
    return data_2024, data_2020, data_2016

# Compute cumulative returns using integration
def compute_cumulative_returns(data):
    cumulative_returns = data.cumsum()
    return cumulative_returns

# Compute and visualize rate of change (first derivative)
def plot_rate_of_change(data, year):
    rate_of_change = data.diff()
    plt.figure(figsize=(12, 6))
    for column in rate_of_change.columns:
        plt.plot(rate_of_change.index, rate_of_change[column], label=column)
    plt.axvline(pd.Timestamp(f"{year}-11-05"), color='r', linestyle='--', label="Election Day")
    plt.xlabel("Date")
    plt.ylabel("Rate of Change")
    plt.title(f"Stock Price Rate of Change - {year} Election")
    plt.legend()
    plt.show()

# Plot cumulative returns
def plot_cumulative_returns(cumulative_returns, year):
    plt.figure(figsize=(12, 6))
    for column in cumulative_returns.columns:
        plt.plot(cumulative_returns.index, cumulative_returns[column], label=column)
    plt.axvline(pd.Timestamp(f"{year}-11-05"), color='r', linestyle='--', label="Election Day")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Returns")
    plt.title(f"Cumulative Stock Returns - {year} Election")
    plt.legend()
    plt.show()

# Compare cumulative returns across all elections
def compare_elections(data_2024, data_2020, data_2016):
    cum_2024 = compute_cumulative_returns(data_2024)
    cum_2020 = compute_cumulative_returns(data_2020)
    cum_2016 = compute_cumulative_returns(data_2016)
    
    plt.figure(figsize=(12, 6))
    plt.plot(cum_2024.index, cum_2024.mean(axis=1), label="2024", color='blue')
    plt.plot(cum_2020.index, cum_2020.mean(axis=1), label="2020", color='green')
    plt.plot(cum_2016.index, cum_2016.mean(axis=1), label="2016", color='orange')
    plt.axvline(pd.Timestamp("2024-11-05"), color='r', linestyle='--', label="Election Day")
    plt.xlabel("Date")
    plt.ylabel("Average Cumulative Returns")
    plt.title("Comparison of Stock Market Impact Across Elections")
    plt.legend()
    plt.show()

# Main function to execute analysis
def main():
    data_2024, data_2020, data_2016 = load_data()
    
    # Compute and plot results for each election year
    for data, year in zip([data_2024, data_2020, data_2016], [2024, 2020, 2016]):
        cumulative_returns = compute_cumulative_returns(data)
        plot_rate_of_change(data, year)
        plot_cumulative_returns(cumulative_returns, year)
    
    # Compare all elections
    compare_elections(data_2024, data_2020, data_2016)

# Run analysis
main()
