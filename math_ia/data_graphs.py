import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.misc import derivative
from scipy.integrate import simps

# Load stock market data (Ensure CSV has Date column and stock prices)
data = pd.read_csv(r"C:\Users\shash\OneDrive - Nord Anglia Education\IA\Math\working\stock_changes_2024.csv", parse_dates=["Date"], index_col="Date")

# Plot Line Graph - Stock Price Trends
def plot_line_graph():
    plt.figure(figsize=(12, 6))
    for column in data.columns:
        plt.plot(data.index, data[column], label=column)
    plt.axvline(pd.Timestamp("2024-11-05"), color='r', linestyle='--', label="Election Day")
    plt.xlabel("Date")
    plt.ylabel("Stock Price")
    plt.title("Stock Price Fluctuations Around Elections")
    plt.legend()
    plt.show()

# Plot Bar Chart - Cumulative Change per Sector
def plot_bar_chart():
    cumulative_changes = data.sum()
    plt.figure(figsize=(10, 5))
    cumulative_changes.plot(kind='bar', color='skyblue')
    plt.xlabel("Stock")
    plt.ylabel("Cumulative Percentage Change")
    plt.title("Cumulative Stock Market Impact of Elections")
    plt.show()

# Plot Scatter Plot - Volatility Analysis
def plot_scatter():
    plt.figure(figsize=(10, 5))
    for column in data.columns:
        plt.scatter(data.index, data[column], label=column, alpha=0.5)
    plt.axvline(pd.Timestamp("2024-11-05"), color='r', linestyle='--', label="Election Day")
    plt.xlabel("Date")
    plt.ylabel("Daily Percentage Change")
    plt.title("Stock Market Volatility Around Elections")
    plt.legend()
    plt.show()

# Compute First Derivative - Rate of Change
def compute_derivative():
    derivative_data = data.diff()
    plt.figure(figsize=(12, 6))
    for column in derivative_data.columns:
        plt.plot(derivative_data.index, derivative_data[column], label=column)
    plt.axvline(pd.Timestamp("2024-11-05"), color='r', linestyle='--', label="Election Day")
    plt.xlabel("Date")
    plt.ylabel("Rate of Change")
    plt.title("First Derivative of Stock Prices")
    plt.legend()
    plt.show()

# Plot Heatmap - Sector-wise Stock Impact
def plot_heatmap():
    plt.figure(figsize=(12, 6))
    sns.heatmap(data.T, cmap="coolwarm", annot=True, fmt=".2f")
    plt.title("Stock Market Reaction Across Sectors")
    plt.show()

# Run all functions
plot_line_graph()
plot_bar_chart()
plot_scatter()
compute_derivative()
plot_heatmap()
