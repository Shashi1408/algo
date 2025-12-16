from kiteconnect import KiteConnect
import pandas as pd
import datetime as dt
import os
import time
import numpy as np


#generate trading session
access_token = ""     ###updated access token here
key_secret = open("api_key.txt",'r').read().split()
kite = KiteConnect(api_key=key_secret[0])
kite.set_access_token(access_token)

#get dump of all NSE instruments
instrument_dump = kite.instruments("NSE")
instrument_df = pd.DataFrame(instrument_dump)

def instrumentLookup(instrument_df,symbol):
    """Looks up instrument token for a given script from instrument dump"""
    try:
        return instrument_df[instrument_df.tradingsymbol==symbol].instrument_token.values[0]
    except:
        return -1


def fetchOHLC(ticker,interval,duration):
    """extracts historical data and outputs in the form of dataframe"""
    instrument = instrumentLookup(instrument_df,ticker)
    data = pd.DataFrame(kite.historical_data(instrument,dt.date.today()-dt.timedelta(duration), dt.date.today(),interval))
    data.set_index("date",inplace=True)
    return data


def doji(ohlc_df):    
    """returns dataframe with doji candle column"""
    df = ohlc_df.copy()
    avg_candle_size = abs(df["close"] - df["open"]).median()
    df["doji"] = abs(df["close"] - df["open"]) <=  (0.05 * avg_candle_size)
    return df

def maru_bozu(ohlc_df):    
    """returns dataframe with maru bozu candle column"""
    df = ohlc_df.copy()
    avg_candle_size = abs(df["close"] - df["open"]).median()
    df["h-c"] = df["high"]-df["close"]
    df["l-o"] = df["low"]-df["open"]
    df["h-o"] = df["high"]-df["open"]
    df["l-c"] = df["low"]-df["close"]
    df["maru_bozu"] = np.where((df["close"] - df["open"] > 2*avg_candle_size) & \
                               (df[["h-c","l-o"]].max(axis=1) < 0.005*avg_candle_size),"maru_bozu_green",
                               np.where((df["open"] - df["close"] > 2*avg_candle_size) & \
                               (abs(df[["h-o","l-c"]]).max(axis=1) < 0.005*avg_candle_size),"maru_bozu_red",False))
    df.drop(["h-c","l-o","h-o","l-c"],axis=1,inplace=True)
    return df


def hammer(ohlc_df):    
    """returns dataframe with hammer candle column"""
    df = ohlc_df.copy()
    df["hammer"] = (((df["high"] - df["low"])>3*(df["open"] - df["close"])) & \
                   ((df["close"] - df["low"])/(.001 + df["high"] - df["low"]) > 0.6) & \
                   ((df["open"] - df["low"])/(.001 + df["high"] - df["low"]) > 0.6)) & \
                   (abs(df["close"] - df["open"]) > 0.1* (df["high"] - df["low"]))
    return df

def shooting_star(ohlc_df):    
    """returns dataframe with shooting star candle column"""
    df = ohlc_df.copy()
    df["sstar"] = (((df["high"] - df["low"])>3*(df["open"] - df["close"])) & \
                   ((df["high"] - df["close"])/(.001 + df["high"] - df["low"]) > 0.6) & \
                   ((df["high"] - df["open"])/(.001 + df["high"] - df["low"]) > 0.6)) & \
                   (abs(df["close"] - df["open"]) > 0.1* (df["high"] - df["low"]))
    return df


def levels(ohlc_day):    
    """returns pivot point and support/resistance levels"""
    
    high = round(ohlc_day["high"].iloc[-1], 2)
    low = round(ohlc_day["low"].iloc[-1], 2)
    close = round(ohlc_day["close"].iloc[-1], 2)
    
    pivot = round((high + low + close) / 3, 2)
    r1 = round((2 * pivot - low), 2)
    r2 = round((pivot + (high - low)), 2)
    r3 = round((high + 2 * (pivot - low)), 2)
    
    s1 = round((2 * pivot - high), 2)
    s2 = round((pivot - (high - low)), 2)
    s3 = round((low - 2 * (high - pivot)), 2)
    
    return (pivot, r1, r2, r3, s1, s2, s3)

def trend(ohlc_df, n):
    """
    Function to assess the trend by analyzing each candle.
    Determines uptrend or downtrend based on last n candles.
    """
    df = ohlc_df.copy()

    # Create trend flags
    df["up"] = np.where(df["low"] >= df["low"].shift(1), 1, 0)
    df["dn"] = np.where(df["high"] <= df["high"].shift(1), 1, 0)

    # Current candle direction
    last_close = df["close"].iloc[-1]
    last_open = df["open"].iloc[-1]

    # Last n candles slices
    up_sum = df["up"].iloc[-n:].sum()
    dn_sum = df["dn"].iloc[-n:].sum()

    # Uptrend detection
    if last_close > last_open:
        if up_sum >= 0.7 * n:
            return "uptrend"

    # Downtrend detection
    elif last_open > last_close:
        if dn_sum >= 0.7 * n:
            return "downtrend"

    # No clear trend
    return None

def res_sup(ohlc_df, ohlc_day):
    """
    Calculates closest resistance and support levels for the latest candle.
    """
    # Compute mid-level of last candle safely
    last_close = ohlc_df["close"].iloc[-1]
    last_open = ohlc_df["open"].iloc[-1]
    last_high = ohlc_df["high"].iloc[-1]
    last_low = ohlc_df["low"].iloc[-1]

    level = ((last_close + last_open) / 2 + (last_high + last_low) / 2) / 2

    # Extract pivot levels
    p, r1, r2, r3, s1, s2, s3 = levels(ohlc_day)

    # Distance of current level from pivots
    lev_ser = pd.Series(
        [
            level - p,
            level - r1,
            level - r2,
            level - r3,
            level - s1,
            level - s2,
            level - s3
        ],
        index=["p", "r1", "r2", "r3", "s1", "s2", "s3"]
    )

    # Closest support: smallest positive distance
    sup_key = lev_ser[lev_ser > 0].idxmin()

    # Closest resistance: largest negative distance (closest above)
    res_key = lev_ser[lev_ser < 0].idxmax()

    # Map keys to actual pivot values (removes dangerous eval())
    pivot_map = {
        "p": p, "r1": r1, "r2": r2, "r3": r3,
        "s1": s1, "s2": s2, "s3": s3
    }

    return pivot_map[res_key], pivot_map[sup_key]


def candle_type(ohlc_df):    
    """returns the candle type of the last candle of an OHLC DF"""
    candle = None
    if doji(ohlc_df)["doji"].iloc[-1] == True:
        candle = "doji"    
    if maru_bozu(ohlc_df)["maru_bozu"].iloc[-1] == "maru_bozu_green":
        candle = "maru_bozu_green"       
    if maru_bozu(ohlc_df)["maru_bozu"].iloc[-1] == "maru_bozu_red":
        candle = "maru_bozu_red"        
    if shooting_star(ohlc_df)["sstar"].iloc[-1] == True:
        candle = "shooting_star"        
    if hammer(ohlc_df)["hammer"].iloc[-1] == True:
        candle = "hammer"       
    return candle

def candle_pattern(ohlc_df, ohlc_day):    
    """returns the candle pattern identified"""

    pattern = None
    signi = "low"

    # Average candle size
    avg_candle_size = abs(ohlc_df["close"] - ohlc_df["open"]).median()

    # Support & Resistance (correct order returned by your func)
    sup, res = res_sup(ohlc_df, ohlc_day)

    last_close = ohlc_df["close"].iloc[-1]
    last_open = ohlc_df["open"].iloc[-1]
    prev_close = ohlc_df["close"].iloc[-2]
    prev_open = ohlc_df["open"].iloc[-2]
    last_high = ohlc_df["high"].iloc[-1]
    last_low = ohlc_df["low"].iloc[-1]
    prev_high = ohlc_df["high"].iloc[-2]
    prev_low = ohlc_df["low"].iloc[-2]

    # --- Significance check ---
    if (sup - 1.5 * avg_candle_size) < last_close < (sup + 1.5 * avg_candle_size):
        signi = "HIGH"
    if (res - 1.5 * avg_candle_size) < last_close < (res + 1.5 * avg_candle_size):
        signi = "HIGH"

    ctype = candle_type(ohlc_df)

    # --- Bullish Doji ---
    if (
        ctype == "doji"
        and last_close > prev_close
        and last_close > last_open
    ):
        pattern = "doji_bullish"

    # --- Bearish Doji ---
    if (
        ctype == "doji"
        and last_close < prev_close
        and last_close < last_open
    ):
        pattern = "doji_bearish"

    # --- Marubozu ---
    if ctype == "maru_bozu_green":
        pattern = "maru_bozu_bullish"

    if ctype == "maru_bozu_red":
        pattern = "maru_bozu_bearish"

    # --- Hanging Man / Hammer ---
    trend_prev = trend(ohlc_df.iloc[:-1, :], 7)

    if trend_prev == "uptrend" and ctype == "hammer":
        pattern = "hanging_man_bearish"

    if trend_prev == "downtrend" and ctype == "hammer":
        pattern = "hammer_bullish"

    # --- Shooting Star ---
    if trend_prev == "uptrend" and ctype == "shooting_star":
        pattern = "shooting_star_bearish"

    # --- Harami Cross Bearish ---
    if (
        trend_prev == "uptrend"
        and ctype == "doji"
        and last_high < prev_close
        and last_low > prev_open
    ):
        pattern = "harami_cross_bearish"

    # --- Harami Cross Bullish ---
    if (
        trend_prev == "downtrend"
        and ctype == "doji"
        and last_high < prev_open
        and last_low > prev_close
    ):
        pattern = "harami_cross_bullish"

    # --- Bearish Engulfing ---
    if (
        trend_prev == "uptrend"
        and ctype != "doji"
        and last_open > prev_high
        and last_close < prev_low
    ):
        pattern = "engulfing_bearish"

    # --- Bullish Engulfing ---
    if (
        trend_prev == "downtrend"
        and ctype != "doji"
        and last_close > prev_high
        and last_open < prev_low
    ):
        pattern = "engulfing_bullish"

    return f"Significance - {signi}, Pattern - {pattern}"


tickers = ["ZEEL","WIPRO","VEDL","ULTRACEMCO","UPL","TITAN","TECHM","TATASTEEL",
           "TATAMOTORS","TCS","SUNPHARMA","SBIN","SHREECEM","RELIANCE","POWERGRID",
           "ONGC","NESTLEIND","NTPC","MARUTI","M&M","LT","KOTAKBANK","JSWSTEEL","INFY",
           "INDUSINDBK","IOC","ITC","ICICIBANK","HDFC","HINDUNILVR","HINDALCO",
           "HEROMOTOCO","HDFCBANK","HCLTECH","GRASIM","GAIL","EICHERMOT","DRREDDY",
           "COALINDIA","CIPLA","BRITANNIA","INFRATEL","BHARTIARTL","BPCL","BAJAJFINSV",
           "BAJFINANCE","BAJAJ-AUTO","AXISBANK","ASIANPAINT","ADANIPORTS","IDEA",
           "MCDOWELL-N","UBL","NIACL","SIEMENS","SRTRANSFIN","SBILIFE","PNB",
           "PGHH","PFC","PEL","PIDILITIND","PETRONET","PAGEIND","OFSS","NMDC","NHPC",
           "MOTHERSUMI","MARICO","LUPIN","L&TFH","INDIGO","IBULHSGFIN","ICICIPRULI",
           "ICICIGI","HINDZINC","HINDPETRO","HAVELLS","HDFCLIFE","HDFCAMC","GODREJCP",
           "GICRE","DIVISLAB","DABUR","DLF","CONCOR","COLPAL","CADILAHC","BOSCHLTD",
           "BIOCON","BERGEPAINT","BANKBARODA","BANDHANBNK","BAJAJHLDNG","DMART",
           "AUROPHARMA","ASHOKLEY","AMBUJACEM","ADANITRANS","ACC",
           "WHIRLPOOL","WABCOINDIA","VOLTAS","VINATIORGA","VBL","VARROC","VGUARD",
           "UNIONBANK","UCOBANK","TRENT","TORNTPOWER","TORNTPHARM","THERMAX","RAMCOCEM",
           "TATAPOWER","TATACONSUM","TVSMOTOR","TTKPRESTIG","SYNGENE","SYMPHONY",
           "SUPREMEIND","SUNDRMFAST","SUNDARMFIN","SUNTV","STRTECH","SAIL","SOLARINDS",
           "SHRIRAMCIT","SCHAEFFLER","SANOFI","SRF","SKFINDIA","SJVN","RELAXO",
           "RAJESHEXPO","RECLTD","RBLBANK","QUESS","PRESTIGE","POLYCAB","PHOENIXLTD",
           "PFIZER","PNBHOUSING","PIIND","OIL","OBEROIRLTY","NAM-INDIA","NATIONALUM",
           "NLCINDIA","NBCC","NATCOPHARM","MUTHOOTFIN","MPHASIS","MOTILALOFS","MINDTREE",
           "MFSL","MRPL","MANAPPURAM","MAHINDCIE","M&MFIN","MGL","MRF","LTI","LICHSGFIN",
           "LTTS","KANSAINER","KRBL","JUBILANT","JUBLFOOD","JINDALSTEL","JSWENERGY",
           "IPCALAB","NAUKRI","IGL","IOB","INDHOTEL","INDIANB","IBVENTURES","IDFCFIRSTB",
           "IDBI","ISEC","HUDCO","HONAUT","HAL","HEXAWARE","HATSUN","HEG","GSPL",
           "GUJGASLTD","GRAPHITE","GODREJPROP","GODREJIND","GODREJAGRO","GLENMARK",
           "GLAXO","GILLETTE","GMRINFRA","FRETAIL","FCONSUMER","FORTIS","FEDERALBNK",
           "EXIDEIND","ESCORTS","ERIS","ENGINERSIN","ENDURANCE","EMAMILTD","EDELWEISS",
           "EIHOTEL","LALPATHLAB","DALBHARAT","CUMMINSIND","CROMPTON","COROMANDEL","CUB",
           "CHOLAFIN","CHOLAHLDNG","CENTRALBK","CASTROLIND","CANBK","CRISIL","CESC",
           "BBTC","BLUEDART","BHEL","BHARATFORG","BEL","BAYERCROP","BATAINDIA",
           "BANKINDIA","BALKRISIND","ATUL","ASTRAL","APOLLOTYRE","APOLLOHOSP",
           "AMARAJABAT","ALKEM","APLLTD","AJANTPHARM","ABFRL","ABCAPITAL","ADANIPOWER",
           "ADANIGREEN","ADANIGAS","ABBOTINDIA","AAVAS","AARTIIND","AUBANK","AIAENG","3MINDIA"]


def main():
    for ticker in tickers:
        try:
            ohlc = fetchOHLC(ticker, '5minute',5)
            ohlc_day = fetchOHLC(ticker, 'day',30) 
            ohlc_day = ohlc_day.iloc[:-1,:]       
            cp = candle_pattern(ohlc,ohlc_day) 
            print(ticker, ": ",cp)   
        except:
            print("skipping for ",ticker)
        

#######################
# Continuous execution        
starttime=time.time()
timeout = time.time() + 60*60*1  # 60 seconds times 60 meaning the script will run for 1 hr
while time.time() <= timeout:
    try:
        print("passthrough at ",time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time())))
        main()
        time.sleep(300 - ((time.time() - starttime) % 300.0)) # 300 second interval between each new execution
    except KeyboardInterrupt:
        print('\n\nKeyboard exception received. Exiting.')
        exit()


