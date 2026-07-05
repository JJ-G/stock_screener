import pandas as pd
import re


FILTER_PRESETS = {
    "超跌反弹": {
        "description": "RSI超卖 + 低位 + 跌幅足够 + 股性活跃",
        "conditions": [
            {"field": "rsi6", "op": "<=", "value": 20, "label": "RSI6超卖"},
            {"field": "position_20d", "op": "<=", "value": 20, "label": "20日低位"},
            {"field": "pct_20d", "op": "<=", "value": -10, "label": "20日跌幅>=10%"},
            {"field": "amp_40d", "op": ">=", "value": 40, "label": "40日振幅>=40%"},
            {"field": "close", "op": "<", "value": "ma20", "label": "跌破MA20"},
            {"field": "vol_ratio_5", "op": "<=", "value": 1.0, "label": "缩量"},
            {"field": "limit_count_60d", "op": ">=", "value": 1, "label": "有涨停基因"},
        ]
    },
    "强势突破": {
        "description": "均线多头 + 创新高 + 放量",
        "conditions": [
            {"field": "close", "op": ">", "value": "ma5", "label": "站上MA5"},
            {"field": "close", "op": ">", "value": "ma10", "label": "站上MA10"},
            {"field": "close", "op": ">", "value": "ma20", "label": "站上MA20"},
            {"field": "position_20d", "op": ">=", "value": 80, "label": "20日高位"},
            {"field": "pct_20d", "op": ">=", "value": 10, "label": "20日涨幅>=10%"},
            {"field": "vol_ratio_5", "op": ">=", "value": 1.2, "label": "放量"},
            {"field": "rsi6", "op": "<=", "value": 80, "label": "未严重超买"},
        ]
    },
    "低位横盘": {
        "description": "低位震荡 + 缩量 + 等待突破",
        "conditions": [
            {"field": "position_20d", "op": "<=", "value": 30, "label": "20日低位"},
            {"field": "amp_20d", "op": "<=", "value": 20, "label": "20日振幅<=20%"},
            {"field": "vol_ratio_5", "op": "<=", "value": 0.8, "label": "缩量"},
            {"field": "pct_20d", "op": ">=", "value": -10, "label": "20日跌幅<10%"},
            {"field": "rsi6", "op": ">=", "value": 30, "label": "RSI不超卖"},
        ]
    },
    "涨停回踩": {
        "description": "近期涨停后回调到支撑位",
        "conditions": [
            {"field": "limit_count_60d", "op": ">=", "value": 2, "label": "60日至少2次涨停"},
            {"field": "pct_5d", "op": "<=", "value": -3, "label": "近5日回调>=3%"},
            {"field": "close", "op": ">=", "value": "ma20", "label": "在MA20上方"},
            {"field": "rsi6", "op": ">=", "value": 40, "label": "RSI不太低"},
            {"field": "amp_40d", "op": ">=", "value": 30, "label": "股性活跃"},
        ]
    },
    "涨停潜力": {
        "description": "量稳股活 + 振幅足够 + 有涨停基因",
        "conditions": [
            {"field": "vol_ratio_5", "op": ">=", "value": 0.5, "label": "5日量比>=0.5"},
            {"field": "vol_ratio_5", "op": "<=", "value": 1.5, "label": "5日量比<=1.5（量能温和）"},
            {"field": "amp_20d", "op": ">=", "value": 20, "label": "20日振幅>=20%（股性活跃）"},
            {"field": "pct_20d", "op": ">=", "value": -20, "label": "20日跌幅<20%"},
            {"field": "pct_20d", "op": "<=", "value": 20, "label": "20日涨幅<20%"},
            {"field": "limit_count_60d", "op": ">=", "value": 1, "label": "60日至少1次涨停（有涨停基因）"},
        ]
    },
    "止跌反弹": {
        "description": "连续下跌后止跌 + 缩量 + 有涨停基因",
        "conditions": [
            {"field": "pct_20d", "op": "<=", "value": 0, "label": "20日累计下跌（弱势）"},
            {"field": "down_streak", "op": ">=", "value": 1, "label": "连续下跌>=1天"},
            {"field": "pct_chg", "op": ">=", "value": -2, "label": "当日跌幅<=2%（跌幅收窄）"},
            {"field": "vol_ratio_5", "op": "<=", "value": 1.2, "label": "5日量比<=1.2（缩量止跌）"},
            {"field": "rsi6", "op": "<=", "value": 50, "label": "RSI6<=50（弱势区）"},
            {"field": "amp_20d", "op": ">=", "value": 25, "label": "20日振幅>=25%（股性活）"},
            {"field": "limit_count_60d", "op": ">=", "value": 1, "label": "60日至少1次涨停（有涨停基因）"},
        ]
    },
    "低位缩量涨停": {
        "description": "超跌低位 + 缩量止跌 + 股性活跃 + 有涨停基因",
        "conditions": [
            {"field": "pct_20d", "op": "<=", "value": 0, "label": "20日累计下跌或持平（弱势）"},
            {"field": "position_20d", "op": "<=", "value": 50, "label": "20日位置<=50%（中低位）"},
            {"field": "close", "op": ">=", "value": "ma5", "label": "收盘在MA5上方（止跌站上均线）"},
            {"field": "amp_40d", "op": ">=", "value": 20, "label": "40日振幅>=20%（股性活跃）"},
            {"field": "rsi12", "op": "<=", "value": 60, "label": "RSI12<=60（非超买）"},
            {"field": "vol_ratio_5", "op": "<=", "value": 1.8, "label": "5日量比<=1.8（量能温和）"},
            {"field": "limit_count_60d", "op": ">=", "value": 1, "label": "60日至少1次涨停（有涨停基因）"},
        ]
    },
    "连阳启动": {
        "description": "低位连续小阳线 + RSI回升 + 温和放量 + 涨停基因",
        "conditions": [
            {"field": "up_streak", "op": ">=", "value": 2, "label": "连续上涨>=2天（连阳启动）"},
            {"field": "pct_chg", "op": "<=", "value": 5, "label": "当日涨幅<=5%（尚未加速）"},
            {"field": "position_20d", "op": "<=", "value": 50, "label": "20日位置<=50%（中低位启动）"},
            {"field": "close", "op": ">=", "value": "ma5", "label": "收盘在MA5上方（站上短期均线）"},
            {"field": "rsi6", "op": ">=", "value": 5, "label": "RSI6>=5（已从极度超卖回升）"},
            {"field": "rsi6", "op": "<=", "value": 50, "label": "RSI6<=50（仍处弱势区）"},
            {"field": "vol_ratio_5", "op": "<=", "value": 2.0, "label": "5日量比<=2.0（温和放量）"},
            {"field": "amp_40d", "op": ">=", "value": 20, "label": "40日振幅>=20%（股性活跃）"},
            {"field": "limit_count_60d", "op": ">=", "value": 1, "label": "60日至少1次涨停（有涨停基因）"},
        ]
    },
}


def parse_natural_language(query):
    """简化的自然语言解析，提取关键词映射到预设条件"""
    query_lower = query.lower()

    keywords_map = {
        "超跌": "超跌反弹",
        "超卖": "超跌反弹",
        "反弹": "超跌反弹",
        "低位": "超跌反弹",
        "rsi低": "超跌反弹",
        "突破": "强势突破",
        "强势": "强势突破",
        "创新高": "强势突破",
        "多头": "强势突破",
        "横盘": "低位横盘",
        "震荡": "低位横盘",
        "缩量": "低位横盘",
        "涨停回踩": "涨停回踩",
        "回调": "涨停回踩",
        "回踩": "涨停回踩",
        "涨停潜力": "涨停潜力",
        "涨停": "涨停潜力",
        "量稳": "涨停潜力",
        "股活": "涨停潜力",
        "止跌反弹": "止跌反弹",
        "止跌": "止跌反弹",
        "反弹": "超跌反弹",
        "低位缩量": "低位缩量涨停",
        "低位涨停": "低位缩量涨停",
        "缩量涨停": "低位缩量涨停",
        "连阳": "连阳启动",
        "连阳启动": "连阳启动",
        "连续上涨": "连阳启动",
        "连续小阳": "连阳启动",
    }

    for kw, preset in keywords_map.items():
        if kw in query_lower:
            return preset, FILTER_PRESETS[preset]

    return None, None


def apply_filter(df, condition):
    field = condition.get("field")
    op = condition.get("op")
    value = condition.get("value")

    if field not in df.columns:
        return df, False

    if isinstance(value, str) and value in df.columns:
        compare_col = value
        if op == ">":
            mask = df[field] > df[compare_col]
        elif op == ">=":
            mask = df[field] >= df[compare_col]
        elif op == "<":
            mask = df[field] < df[compare_col]
        elif op == "<=":
            mask = df[field] <= df[compare_col]
        elif op == "==":
            mask = df[field] == df[compare_col]
        else:
            return df, False
    else:
        try:
            num_val = float(value)
        except (ValueError, TypeError):
            return df, False

        if op == ">":
            mask = df[field] > num_val
        elif op == ">=":
            mask = df[field] >= num_val
        elif op == "<":
            mask = df[field] < num_val
        elif op == "<=":
            mask = df[field] <= num_val
        elif op == "==":
            mask = df[field] == num_val
        elif op == "!=":
            mask = df[field] != num_val
        else:
            return df, False

    filtered = df[mask].copy()
    return filtered, True


def screen_stocks(snapshot_df, stock_info_df, conditions=None, preset_name=None):
    """执行选股筛选"""
    df = snapshot_df.copy()

    stock_info_sub = stock_info_df[['ts_code', 'name', 'industry', 'area']].copy()
    df = df.merge(stock_info_sub, on='ts_code', how='left')

    if preset_name and preset_name in FILTER_PRESETS:
        preset = FILTER_PRESETS[preset_name]
        conditions = preset.get("conditions", [])

    if not conditions:
        df['score'] = 0
        return df, df, conditions

    results = []
    passed = df.copy()
    for cond in conditions:
        filtered, ok = apply_filter(passed, cond)
        if ok:
            passed = filtered
        cond['pass_count'] = len(filtered) if ok else len(passed)
        results.append(cond)

    passed['score'] = len(conditions)

    return df, passed, results


def get_all_presets():
    return FILTER_PRESETS
