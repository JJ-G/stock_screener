import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import json


EMA_COLORS = {
    12: '#FF6B6B',
    20: '#4ECDC4',
    30: '#45B7D1',
    50: '#96CEB4',
    70: '#FFEAA7',
}


def generate_kline_data(df, ema_periods=None):
    """生成K线图数据（返回字典形式，供前端Plotly使用）"""
    if ema_periods is None:
        ema_periods = [12, 20, 30, 50, 70]

    if len(df) == 0:
        return {'x': [], 'open': [], 'high': [], 'low': [], 'close': [], 'emas': {}}

    plot_df = df.copy()
    plot_df = plot_df.sort_values('trade_date').reset_index(drop=True)

    for col in ['open', 'high', 'low', 'close', 'pct_chg']:
        if col in plot_df.columns:
            plot_df[col] = pd.to_numeric(plot_df[col], errors='coerce')

    ema_data = {}
    for p in ema_periods:
        ema_values = plot_df['close'].ewm(span=p, adjust=False).mean()
        ema_data[str(p)] = [round(v, 3) for v in ema_values.tolist()]

    dates = plot_df['trade_date'].dt.strftime('%Y-%m-%d').tolist()

    pct_chg_list = []
    if 'pct_chg' in plot_df.columns:
        pct_chg_list = [round(v, 2) if pd.notna(v) else 0.0 for v in plot_df['pct_chg'].tolist()]
    else:
        pct_chg_list = [round((c / o - 1) * 100, 2) if o else 0.0 for c, o in zip(plot_df['close'], plot_df['open'])]

    return {
        'x': dates,
        'open': plot_df['open'].tolist(),
        'high': plot_df['high'].tolist(),
        'low': plot_df['low'].tolist(),
        'close': plot_df['close'].tolist(),
        'pct_chg': pct_chg_list,
        'emas': ema_data,
    }


def generate_stock_charts(daily_df, weekly_df, monthly_df, ts_code, name="", ema_periods=None, n_days=40, n_weeks=40, n_months=40):
    """生成某只股票的日、周、月K线数据"""
    if ema_periods is None:
        ema_periods = [12, 20, 30, 50, 70]

    stock_daily = daily_df[daily_df['ts_code'] == ts_code].copy()
    stock_daily = stock_daily.sort_values('trade_date').tail(n_days).reset_index(drop=True)

    stock_weekly = weekly_df[weekly_df['ts_code'] == ts_code].copy()
    stock_weekly = stock_weekly.sort_values('trade_date').tail(n_weeks).reset_index(drop=True)

    stock_monthly = monthly_df[monthly_df['ts_code'] == ts_code].copy()
    stock_monthly = stock_monthly.sort_values('trade_date').tail(n_months).reset_index(drop=True)

    daily_data = generate_kline_data(stock_daily, ema_periods)
    weekly_data = generate_kline_data(stock_weekly, ema_periods)
    monthly_data = generate_kline_data(stock_monthly, ema_periods)

    return {
        'daily': daily_data,
        'weekly': weekly_data,
        'monthly': monthly_data,
    }


def get_stock_info_row(daily_df, weekly_df, monthly_df, ts_code, name="", industry=""):
    """获取股票的关键数据，用于结果列表展示"""
    d = daily_df[daily_df['ts_code'] == ts_code].sort_values('trade_date')
    w = weekly_df[weekly_df['ts_code'] == ts_code].sort_values('trade_date')
    m = monthly_df[monthly_df['ts_code'] == ts_code].sort_values('trade_date')

    info = {
        'ts_code': ts_code,
        'name': name,
        'industry': industry,
    }

    if len(d) > 0:
        latest = d.iloc[-1]
        info['close'] = round(latest['close'], 2)
        info['pct_chg'] = round(latest['pct_chg'], 2)
        if 'rsi6' in latest:
            info['rsi6'] = round(latest['rsi6'], 2)
        if 'position_20d' in latest:
            info['position_20d'] = round(latest['position_20d'], 2)
        if 'pct_20d' in latest:
            info['pct_20d'] = round(latest['pct_20d'], 2)
        if 'amp_40d' in latest:
            info['amp_40d'] = round(latest['amp_40d'], 2)
        if 'vol_ratio_5' in latest:
            info['vol_ratio_5'] = round(latest['vol_ratio_5'], 2)
        if 'limit_count_60d' in latest:
            info['limit_count_60d'] = int(latest['limit_count_60d'])

    if len(w) >= 4:
        w_4 = w.tail(4)
        info['pct_4w'] = round((w_4['close'].iloc[-1] / w_4['close'].iloc[0] - 1) * 100, 2)

    if len(d) >= 20:
        info['pct_20d_calc'] = round((d['close'].iloc[-1] / d['close'].iloc[-20] - 1) * 100, 2)

    return info
