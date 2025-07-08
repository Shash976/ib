import os
import pandas as pd


def extract_stock_data(directory, center_date, price_output_file, change_output_file):
    all_files = [f for f in os.listdir(directory) if f.endswith(".csv")]
    price_df = pd.DataFrame()
    change_df = pd.DataFrame()
    
    center_date = pd.to_datetime(center_date)
    
    for file in all_files:
        company_name = file.replace(".csv", "")
        df = pd.read_csv(os.path.join(directory, file), parse_dates=["Date"], dayfirst=False)
        df = df.rename(columns={"Close/Last": company_name})
        df = df[["Date", company_name]]
        
        df[company_name] = df[company_name].astype(str).str.replace('$', '', regex=False).str.replace(',', '', regex=False)
        df[company_name] = pd.to_numeric(df[company_name], errors='coerce')
        
        df = df.sort_values("Date", ascending=False)  # Sort in descending order
        
        if center_date in df["Date"].values:
            center_index = df.index[df["Date"] == center_date][0]
            start_index = max(0, center_index - 10)
            end_index = min(len(df), center_index + 11)
            df = df.iloc[start_index:end_index]
        else:
            continue
        
        price_data = df.copy()
        change_data = df.copy()
        
        change_data[company_name] = change_data[company_name].pct_change().shift(-1) * -1 # Shift up by one row
        
        if price_df.empty:
            price_df = price_data
        else:
            price_df = pd.merge(price_df, price_data, on="Date", how="outer")
        
        if change_df.empty:
            change_df = change_data
        else:
            change_df = pd.merge(change_df, change_data, on="Date", how="outer")
    
    price_df.dropna(inplace=True)
    change_df.dropna(inplace=True)
    
    price_df.to_csv(price_output_file, index=False)
    change_df.to_csv(change_output_file, index=False)
    
    print(f"Price data saved to {price_output_file}")
    print(f"Change data saved to {change_output_file}")
# Example usage
directory = r"C:\Users\shash\Downloads\Stock Data"  # Change this to your folder containing the CSV files
center_date = "2024-11-5"
output_file = r"C:\Users\shash\OneDrive - Nord Anglia Education\IA\Math\working\stock_data_2024.csv"
change_output_file = r"C:\Users\shash\OneDrive - Nord Anglia Education\IA\Math\working\stock_changes_2024.csv"

extract_stock_data(directory, center_date, output_file, change_output_file)

center_date = "2020-11-3"
output_file = r"C:\Users\shash\OneDrive - Nord Anglia Education\IA\Math\working\stock_data_2020.csv"
change_output_file = r"C:\Users\shash\OneDrive - Nord Anglia Education\IA\Math\working\stock_changes_2020.csv"

extract_stock_data(directory, center_date, output_file, change_output_file)

center_date = "2016-11-8"
output_file = r"C:\Users\shash\OneDrive - Nord Anglia Education\IA\Math\working\stock_data_2016.csv"
change_output_file = r"C:\Users\shash\OneDrive - Nord Anglia Education\IA\Math\working\stock_changes_2016.csv"

extract_stock_data(directory, center_date, output_file, change_output_file)