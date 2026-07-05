# -*- coding: utf-8 -*-
"""
AI智能分析模块
基于多因子评分模型，对筛选结果进行综合评分，挑选潜力Top6并生成分析总结。
"""


def _safe(val, default=0):
    """安全取值，处理 None / NaN"""
    if val is None:
        return default
    try:
        f = float(val)
        if f != f:  # NaN
            return default
        return f
    except (TypeError, ValueError):
        return default


def score_stock(stock):
    """
    多因子综合评分模型。

    评分维度（满分100）：
      1. 低位反弹潜力 (25分)  —— position_20d 越低 + RSI6 越低 = 超卖反弹空间大
      2. 量能配合度   (20分)  —— vol_ratio_5 适中（1.0~2.5）= 温和放量，资金进场
      3. 涨停基因     (20分)  —— limit_count_60d 越多 = 股性活跃，易再次涨停
      4. 趋势动能     (20分)  —— pct_20d 适度反弹 + pct_chg 正 = 上涨动能确认
      5. 振幅健康度   (15分)  —— amp_40d 适中 = 波动健康，不过度投机
    """
    position_20d = _safe(stock.get('position_20d'), 50)
    rsi6 = _safe(stock.get('rsi6'), 50)
    vol_ratio_5 = _safe(stock.get('vol_ratio_5'), 1)
    limit_count = _safe(stock.get('limit_count_60d'), 0)
    pct_20d = _safe(stock.get('pct_20d'), 0)
    pct_chg = _safe(stock.get('pct_chg'), 0)
    amp_40d = _safe(stock.get('amp_40d'), 0)

    reasons = []

    # 1. 低位反弹潜力 (25分)
    # position_20d: 0=最低位, 100=最高位。低位加分
    pos_score = max(0, 25 - position_20d * 0.25)
    # RSI6 超卖区（<30）额外加分
    if rsi6 < 30:
        pos_score += 5
        reasons.append(f"RSI6={rsi6:.1f}处于超卖区，反弹空间大")
    elif rsi6 < 40:
        reasons.append(f"RSI6={rsi6:.1f}偏低，具备反弹潜力")
    pos_score = min(pos_score, 30)
    if position_20d < 20:
        reasons.append(f"20日位置仅{position_20d:.0f}%，处于相对低位")

    # 2. 量能配合度 (20分)
    # vol_ratio_5 1.0~2.5 为温和放量最佳区间
    if 1.0 <= vol_ratio_5 <= 2.5:
        vol_score = 20
        reasons.append(f"量比{vol_ratio_5:.2f}温和放量，资金稳步进场")
    elif 2.5 < vol_ratio_5 <= 4.0:
        vol_score = 14
        reasons.append(f"量比{vol_ratio_5:.2f}明显放量")
    elif 0.5 <= vol_ratio_5 < 1.0:
        vol_score = 12
        reasons.append(f"量比{vol_ratio_5:.2f}缩量整理")
    elif vol_ratio_5 > 4.0:
        vol_score = 8
        reasons.append(f"量比{vol_ratio_5:.2f}放量过大，需警惕")
    else:
        vol_score = 5

    # 3. 涨停基因 (20分)
    # limit_count_60d: 60日内涨停次数
    gene_score = min(limit_count * 5, 20)
    if limit_count >= 3:
        reasons.append(f"60日内涨停{int(limit_count)}次，股性活跃")
    elif limit_count >= 1:
        reasons.append(f"60日内涨停{int(limit_count)}次，具备涨停基因")

    # 4. 趋势动能 (20分)
    # pct_20d 适度反弹（0~15%）最佳；pct_chg 当日正
    if 0 <= pct_20d <= 15:
        trend_score = 16
        if pct_20d > 0:
            reasons.append(f"20日涨幅{pct_20d:.1f}%，温和上行")
    elif -10 <= pct_20d < 0:
        trend_score = 14
        reasons.append(f"20日跌幅{pct_20d:.1f}%，止跌企稳中")
    elif 15 < pct_20d <= 30:
        trend_score = 10
        reasons.append(f"20日涨幅{pct_20d:.1f}%，已有一定涨幅")
    elif pct_20d > 30:
        trend_score = 5
        reasons.append(f"20日涨幅{pct_20d:.1f}%，短期涨幅偏大")
    else:
        trend_score = 8
        reasons.append(f"20日跌幅{pct_20d:.1f}%，仍处下跌趋势")

    # 当日涨幅正向加分
    if pct_chg > 0:
        trend_score += min(pct_chg * 0.5, 4)
    trend_score = min(trend_score, 20)

    # 5. 振幅健康度 (15分)
    # amp_40d 10%~40% 为健康波动区间
    if 10 <= amp_40d <= 40:
        amp_score = 15
        reasons.append(f"40日振幅{amp_40d:.1f}%，波动健康")
    elif 40 < amp_40d <= 60:
        amp_score = 10
        reasons.append(f"40日振幅{amp_40d:.1f}%，波动偏大")
    elif amp_40d > 60:
        amp_score = 5
        reasons.append(f"40日振幅{amp_40d:.1f}%，波动剧烈")
    elif 5 <= amp_40d < 10:
        amp_score = 10
        reasons.append(f"40日振幅{amp_40d:.1f}%，波动较小")
    else:
        amp_score = 5

    total = round(pos_score + vol_score + gene_score + trend_score + amp_score, 1)

    return {
        'score': total,
        'breakdown': {
            '低位反弹': round(pos_score, 1),
            '量能配合': round(vol_score, 1),
            '涨停基因': round(gene_score, 1),
            '趋势动能': round(trend_score, 1),
            '振幅健康': round(amp_score, 1),
        },
        'reasons': reasons,
    }


def analyze_top_stocks(results, top_n=6):
    """
    对筛选结果进行综合评分，返回Top N潜力股票及分析总结。

    Args:
        results: 筛选结果列表（每个元素为股票info字典）
        top_n: 返回前N只

    Returns:
        dict: {
            'top_stocks': [...],   # Top股票列表（含评分与分析理由）
            'summary': str,        # 整体分析总结
            'strategy': str,       # 评分策略说明
        }
    """
    if not results:
        return {
            'top_stocks': [],
            'summary': '当前无筛选结果，无法进行AI分析。',
            'strategy': '',
        }

    scored = []
    for stock in results:
        s = score_stock(stock)
        scored.append({
            'ts_code': stock.get('ts_code', ''),
            'name': stock.get('name', ''),
            'industry': stock.get('industry', ''),
            'close': stock.get('close'),
            'pct_chg': stock.get('pct_chg'),
            'rsi6': stock.get('rsi6'),
            'position_20d': stock.get('position_20d'),
            'pct_20d': stock.get('pct_20d'),
            'amp_40d': stock.get('amp_40d'),
            'vol_ratio_5': stock.get('vol_ratio_5'),
            'limit_count_60d': stock.get('limit_count_60d'),
            'ai_score': s['score'],
            'ai_breakdown': s['breakdown'],
            'ai_reasons': s['reasons'],
        })

    scored.sort(key=lambda x: x['ai_score'], reverse=True)
    top = scored[:top_n]

    # 生成整体分析总结
    summary = _build_summary(scored, top)

    strategy = (
        "多因子综合评分模型（满分100分），包含五大维度：\n"
        "① 低位反弹潜力(25分)：20日位置越低、RSI越低，反弹空间越大\n"
        "② 量能配合度(20分)：量比1.0~2.5温和放量为最佳\n"
        "③ 涨停基因(20分)：60日内涨停次数越多，股性越活跃\n"
        "④ 趋势动能(20分)：20日温和上行+当日收阳为最佳\n"
        "⑤ 振幅健康度(15分)：40日振幅10%~40%为健康波动区间"
    )

    return {
        'top_stocks': top,
        'summary': summary,
        'strategy': strategy,
        'total_analyzed': len(scored),
    }


def _build_summary(all_scored, top):
    """生成整体分析总结文本"""
    total = len(all_scored)
    avg_score = round(sum(s['ai_score'] for s in all_scored) / total, 1) if total else 0

    lines = []
    lines.append(f"基于多因子评分模型对{total}只筛选结果进行综合分析，平均得分{avg_score}分。")
    lines.append("")

    # Top股票亮点
    lines.append(f"【潜力Top{len(top)}精选】")
    for i, s in enumerate(top, 1):
        code_name = f"{s['ts_code']} {s['name'] or ''}"
        lines.append(f"  {i}. {code_name}（{s['industry'] or '-'}）—— 综合评分 {s['ai_score']} 分")
        if s['ai_reasons']:
            lines.append(f"     亮点：{'；'.join(s['ai_reasons'][:3])}")

    lines.append("")

    # 整体特征归纳
    if top:
        avg_rsi = round(sum(_safe(s.get('rsi6'), 50) for s in top) / len(top), 1)
        avg_pos = round(sum(_safe(s.get('position_20d'), 50) for s in top) / len(top), 1)
        avg_vol = round(sum(_safe(s.get('vol_ratio_5'), 1) for s in top) / len(top), 2)
        limit_total = sum(_safe(s.get('limit_count_60d'), 0) for s in top)

        lines.append("【整体特征归纳】")
        lines.append(f"  · 平均RSI6={avg_rsi}，{'超卖反弹特征明显' if avg_rsi < 40 else '中性偏强'}")
        lines.append(f"  · 平均20日位置={avg_pos}%，{'处于低位区间' if avg_pos < 30 else '中位区间'}")
        lines.append(f"  · 平均量比={avg_vol}，{'温和放量' if 1 <= avg_vol <= 2.5 else '量能偏' + ('大' if avg_vol > 2.5 else '小')}")
        lines.append(f"  · Top{len(top)}合计涨停{int(limit_total)}次，股性{'活跃' if limit_total >= 3 else '一般'}")

    lines.append("")
    lines.append("⚠️ 风险提示：以上分析基于历史量化数据，仅供参考，不构成投资建议。")

    return '\n'.join(lines)
