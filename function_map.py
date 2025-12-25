import requests
import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# Get historical data
def get_historical_data(series_ticker, market_ticker, start_ts, end_ts, interval_minutes):
    """
    Fetch historical market candlestick data from Kalshi Elections API.

    Parameters:
        series_ticker (str): Series ticker (e.g. 'KXTIKTOKLEAVE')
        market_ticker (str): Market ticker (e.g. 'KXTIKTOKLEAVE-25DEC')
        start_ts (int): Start timestamp (Unix seconds)
        end_ts (int): End timestamp (Unix seconds)
        interval_minutes (int): Candlestick interval in minutes (1, 60, or 1440)

    Returns:
        pd.DataFrame: DataFrame with timestamps, YES bid/ask close prices, average price, volume, open interest
    """

    url = f'https://api.elections.kalshi.com/trade-api/v2/series/{series_ticker}/markets/{market_ticker}/candlesticks'
    params = {
        "start_ts": start_ts,
        "end_ts": end_ts,
        "period_interval": interval_minutes
    }

    response = requests.get(url, params=params)
    response.raise_for_status()  # Raise error if request failed
    data = response.json()

    candles = data.get("candlesticks", [])
    rows = []

    for c in candles:
        yes_bid = c.get("yes_bid", {})
        yes_ask = c.get("yes_ask", {})

        bid_close = yes_bid.get("close")
        ask_close = yes_ask.get("close")

        # Compute average price only if both exist
        avg_yes_price = (bid_close + ask_close)/2 if (bid_close and ask_close) else None
        rows.append({
            "timestamp": pd.to_datetime(c["end_period_ts"], unit='s'),
            "yes_bid_close": bid_close,
            "yes_ask_close": ask_close,
            "avg_yes_price": avg_yes_price,
            "volume": c.get("volume", 0),
            "open_interest": c.get("open_interest", 0)
        })

    df = pd.DataFrame(rows)
    return df
def plot_spread (dfs, labels):
    plt.figure(figsize=(12,6))
    for i, df in enumerate(dfs):
        plt.plot(df['timestamp'], df['yes_ask_close']-df['yes_bid_close'], label=labels[i], linewidth=2)
    plt.title(f'Spread Over Time')
    plt.xlabel('Time')
    plt.ylabel('Price (in cents)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
def plot_market_data(dfs, labels, price_col='avg_yes_price'):
    """
    Plot avg_yes_price over time for multiple markets.
    dfs: list of pandas DataFrames
    labels: list of strings (same length as dfs)
    """
    plt.figure(figsize=(12, 6))

    for i, df in enumerate(dfs):
        # Ensure the dataframe has the right structure
        if 'timestamp' not in df.columns or price_col not in df.columns:
            print(f"Skipping {labels[i]} (missing columns)")
            continue

        plt.plot(df['timestamp'], df[price_col], label=labels[i], linewidth=2)

    plt.title(f'{price_col} Over Time')
    plt.xlabel('Time')
    plt.ylabel('Price (in cents)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def compute_price_delta(df):
    """
    Takes a dataframe with an 'avg_yes_price' column and computes
    the delta (absolute change) between consecutive rows.

    Returns a new dataframe with 'delta_price' added.
    """
    if 'avg_yes_price' not in df.columns:
        raise ValueError("DataFrame must contain 'avg_yes_price' column.")

    df = df.copy().sort_values("timestamp").reset_index(drop=True)
    df["delta_price"] = df["avg_yes_price"].diff()  # change from previous row
    return df

def plot_market_correlation(df_x, df_y,
                            label_x='Market X',
                            label_y='Market Y',
                            x_col='avg_yes_price',
                            y_col='avg_yes_price',
                            show_trend=True):
    """
    Plot the correlation between two markets' prices (e.g., two stocks).

    Parameters:
        df_x (pd.DataFrame): DataFrame for the x-axis market
        df_y (pd.DataFrame): DataFrame for the y-axis market
        label_x (str): Label for the x-axis market
        label_y (str): Label for the y-axis market
        x_col (str): Column name for x-axis values
        y_col (str): Column name for y-axis values
        show_trend (bool): Whether to plot a trend line
    """
    # Merge on timestamp so we align prices in time
    merged = pd.merge(df_x[['timestamp', x_col]], df_y[['timestamp', y_col]],
                      on='timestamp', suffixes=('_x', '_y')).dropna()

    # Calculate correlation
    corr = merged[f'{x_col}_x'].corr(merged[f'{y_col}_y'])

    plt.figure(figsize=(8, 6))
    plt.scatter(merged[f'{x_col}_x'], merged[f'{y_col}_y'],
                alpha=0.6, edgecolor='k', label=f'ρ = {corr:.2f}')

    if show_trend:
        m, b = np.polyfit(merged[f'{x_col}_x'], merged[f'{y_col}_y'], 1)
        plt.plot(merged[f'{x_col}_x'], m * merged[f'{x_col}_x'] + b,
                 color='red', linewidth=2, label='Trend line')

    plt.title(f'Correlation Between {label_x} and {label_y}')
    plt.xlabel(f'{label_x} ({x_col})')
    plt.ylabel(f'{label_y} ({y_col})')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    print(f"Correlation coefficient (ρ) between {label_x} and {label_y}: {corr:.4f}")

def get_long_term_data(series_ticker, market_ticker, end_ts, months=6, interval_minutes=1, chunk_days=3):
    # Fetch long term historical data using small requests and appending them
    start_ts = end_ts-months*30*24*3600
    data= []
    chunk_seconds = chunk_days*24*3600
    for chunk in range(start_ts, end_ts, chunk_seconds):
        chunk_end = min(chunk+chunk_seconds, end_ts)
        df_chunk = get_historical_data(series_ticker, market_ticker, chunk, chunk_end, interval_minutes)
        if not df_chunk.empty: data.append(df_chunk)
        time.sleep(0.5)
    if data:
        df = pd.concat(data).drop_duplicates(subset='timestamp').sort_values('timestamp')
        return df.reset_index(drop=True)
    else: return pd.DataFrame()
