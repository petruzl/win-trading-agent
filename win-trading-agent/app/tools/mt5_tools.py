import datetime
import random
from typing import Any, Dict

try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False


def get_mt5_candles_and_levels(asset: str, timeframe_minutes: int) -> Dict[str, Any]:
    """Connects to MetaTrader 5, fetches the last 20 candles for the specified asset on the specified timeframe, and calculates the initial support and resistance levels.

    Args:
        asset: The symbol of the asset to fetch candles for (e.g. 'WIN$').
        timeframe_minutes: The timeframe interval in minutes (supported: 1, 5, 15, 30, 60).

    Returns:
        A dictionary containing the status, candlestick data, and calculated support/resistance levels.
    """
    # 1. Map timeframe_minutes to MT5 timeframe constants
    timeframe_map = {
        1: getattr(mt5, "TIMEFRAME_M1", 1) if MT5_AVAILABLE else 1,
        5: getattr(mt5, "TIMEFRAME_M5", 5) if MT5_AVAILABLE else 5,
        15: getattr(mt5, "TIMEFRAME_M15", 15) if MT5_AVAILABLE else 15,
        30: getattr(mt5, "TIMEFRAME_M30", 30) if MT5_AVAILABLE else 30,
        60: getattr(mt5, "TIMEFRAME_H1", 16385) if MT5_AVAILABLE else 60,
    }

    if timeframe_minutes not in timeframe_map:
        return {
            "status": "error",
            "message": f"Unsupported timeframe: {timeframe_minutes} minutes. Supported values are 1, 5, 15, 30, 60.",
        }

    mt5_timeframe = timeframe_map[timeframe_minutes]

    # 2. Attempt real MT5 connection if available
    connected = False
    rates = None
    error_msg = ""

    if MT5_AVAILABLE:
        try:
            import os
            login_env = os.getenv("MT5_LOGIN")
            password = os.getenv("MT5_PASSWORD", "")
            server = os.getenv("MT5_SERVER", "")

            init_success = False
            if login_env:
                try:
                    login = int(login_env)
                    init_success = mt5.initialize(login=login, password=password, server=server)
                except ValueError:
                    error_msg = "MT5_LOGIN environment variable must be a valid integer."
            else:
                init_success = mt5.initialize()

            if init_success:
                # Check if asset exists
                symbol_info = mt5.symbol_info(asset)
                if symbol_info is None:
                    error_msg = f"Symbol '{asset}' not found in MetaTrader 5."
                    mt5.shutdown()
                else:
                    # copy rates from current position
                    rates = mt5.copy_rates_from_pos(asset, mt5_timeframe, 0, 20)
                    if rates is None or len(rates) == 0:
                        error_msg = f"Failed to copy rates for symbol '{asset}' on timeframe M{timeframe_minutes}."
                    else:
                        connected = True
                    mt5.shutdown()
            else:
                error_msg = f"MetaTrader5 initialize() failed. Error code: {mt5.last_error()}"
        except Exception as e:
            error_msg = f"Exception during MT5 communication: {str(e)}"

    # 3. Handle successful MT5 data
    if connected and rates is not None:
        candles = []
        for rate in rates:
            try:
                open_val = float(rate['open'])
                high_val = float(rate['high'])
                low_val = float(rate['low'])
                close_val = float(rate['close'])
                time_val = int(rate['time'])
                vol_val = int(rate['real_volume']) if 'real_volume' in rate.dtype.names else int(rate['tick_volume'])
            except (TypeError, IndexError, ValueError):
                time_val = int(rate[0])
                open_val = float(rate[1])
                high_val = float(rate[2])
                low_val = float(rate[3])
                close_val = float(rate[4])
                vol_val = int(rate[5])

            candles.append({
                "time": datetime.datetime.fromtimestamp(time_val).strftime("%Y-%m-%d %H:%M:%S"),
                "open": open_val,
                "high": high_val,
                "low": low_val,
                "close": close_val,
                "volume": vol_val,
            })

        lows = [c["low"] for c in candles]
        highs = [c["high"] for c in candles]
        support = min(lows)
        resistance = max(highs)

        return {
            "status": "success",
            "asset": asset,
            "timeframe_minutes": timeframe_minutes,
            "simulated": False,
            "candles_count": len(candles),
            "support": support,
            "resistance": resistance,
            "candles": candles,
        }

    # 4. Fallback to Simulated Data
    base_price = 118000.0
    random.seed(42)  # For deterministic mock values
    candles = []
    current_time = datetime.datetime.now()

    for i in range(20):
        bar_time = current_time - datetime.timedelta(minutes=(20 - i) * timeframe_minutes)
        change = random.uniform(-150, 150)
        open_p = base_price
        close_p = base_price + change
        high_p = max(open_p, close_p) + random.uniform(10, 80)
        low_p = min(open_p, close_p) - random.uniform(10, 80)
        volume = random.randint(500, 3000)

        candles.append({
            "time": bar_time.strftime("%Y-%m-%d %H:%M:%S"),
            "open": round(open_p, 2),
            "high": round(high_p, 2),
            "low": round(low_p, 2),
            "close": round(close_p, 2),
            "volume": volume,
        })
        base_price = close_p

    lows = [c["low"] for c in candles]
    highs = [c["high"] for c in candles]
    support = min(lows)
    resistance = max(highs)

    warning_msg = (
        f"Using simulated data fallback. MT5 was not reachable or is not running. "
        f"Reason: {error_msg or 'MetaTrader5 library not installed or not supported.'}"
    )

    return {
        "status": "success",
        "asset": asset,
        "timeframe_minutes": timeframe_minutes,
        "simulated": True,
        "message": warning_msg,
        "candles_count": len(candles),
        "support": support,
        "resistance": resistance,
        "candles": candles,
    }
