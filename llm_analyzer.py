# -*- coding: utf-8 -*-
"""
大模型分析模块
调用大模型对筛选结果进行智能分析，挑选潜力Top6股票。
兼容 OpenAI API 格式（支持 teajoin 等第三方聚合平台）。
"""

import json
import requests


SYSTEM_PROMPT = """你是一位资深的A股量化分析师，擅长从技术面、量能、股性等多维度综合研判股票。
你的任务是：根据用户提供的一组股票量化数据，从中挑选出最具上涨潜力的6只股票，并给出详细分析理由。

分析时请重点关注以下维度：
1. **位置优势**：20日位置（position_20d）越低，RSI6越小，说明超跌反弹空间越大
2. **量能配合**：量比（vol_ratio_5）在1.0~2.5之间为温和放量，是资金进场的健康信号
3. **涨停基因**：60日涨停数（limit_count_60d）越多，股性越活跃，越容易再次涨停
4. **趋势动能**：20日涨跌幅（pct_20d）温和上行（0~15%）优于大幅上涨或下跌
5. **振幅健康**：40日振幅（amp_40d）在10%~40%之间波动健康

输出必须是严格的JSON格式，结构如下：
{
  "top_stocks": [
    {
      "rank": 1,
      "ts_code": "000001.SZ",
      "reason": "综合分析理由，2-3句话，突出核心逻辑"
    },
    ...
  ],
  "summary": "整体分析总结，100字左右，概括这批股票的整体特征和投资建议",
  "highlights": [
    "亮点1",
    "亮点2",
    "亮点3"
  ]
}

注意：
- top_stocks 必须恰好6只，按潜力从高到低排序（rank=1为最优）
- 数据都来自A股沪深主板，价格单位是元，涨跌幅是百分比
- 不要编造数据，所有分析都要基于提供的股票数据
- 回复中只需输出JSON，不要有任何额外的解释文字"""


def build_user_prompt(stock_data, preset_name="", conditions=None):
    """构建用户提示词，把筛选结果数据传给大模型"""
    lines = []
    lines.append(f"【选股策略】{preset_name or '自定义筛选'}")
    if conditions:
        lines.append("【筛选条件】")
        for c in conditions:
            label = c.get('label', '')
            count = c.get('pass_count', '')
            if label and count:
                lines.append(f"  - {label}（通过{count}只）")
            elif label:
                lines.append(f"  - {label}")
    lines.append("")
    lines.append(f"【候选股票清单】共{len(stock_data)}只")
    lines.append("每只股票的量化指标如下：")
    lines.append("")

    for i, s in enumerate(stock_data, 1):
        code = s.get('ts_code', '')
        name = s.get('name', '')
        industry = s.get('industry', '')
        close = s.get('close', '-')
        pct_chg = s.get('pct_chg', '-')
        rsi6 = s.get('rsi6', '-')
        pos20 = s.get('position_20d', '-')
        pct20 = s.get('pct_20d', '-')
        amp40 = s.get('amp_40d', '-')
        vol_ratio = s.get('vol_ratio_5', '-')
        limit_cnt = s.get('limit_count_60d', '-')

        lines.append(f"{i}. {code} {name}（{industry}）")
        lines.append(f"   现价:{close} 日涨跌:{pct_chg}% RSI6:{rsi6}")
        lines.append(f"   20日位置:{pos20}% 20日涨跌:{pct20}% 40日振幅:{amp40}%")
        lines.append(f"   5日量比:{vol_ratio} 60日涨停数:{limit_cnt}")
        lines.append("")

    lines.append("请基于以上数据，综合分析挑选出最具上涨潜力的6只股票，按潜力从高到低排序。")
    lines.append("输出严格JSON格式，不要其他文字。")

    return '\n'.join(lines)


def call_llm(api_key, base_url, model, stock_data, preset_name="", conditions=None, timeout=60):
    """
    调用大模型进行股票分析

    Args:
        api_key: API密钥
        base_url: API基础地址（如 https://api.teajoin.com/v1）
        model: 模型名称
        stock_data: 股票数据列表
        preset_name: 策略名称
        conditions: 筛选条件列表
        timeout: 超时时间（秒）

    Returns:
        dict: 解析后的JSON结果
    """
    if not api_key:
        raise ValueError("请先配置 API Key")

    if not base_url:
        base_url = "https://api.deepseek.com"

    # 规范化 base_url：确保末尾有斜杠
    if not base_url.endswith('/'):
        base_url = base_url + '/'

    # 拼接 chat/completions 端点
    # DeepSeek: https://api.deepseek.com/ -> https://api.deepseek.com/chat/completions
    # OpenAI:   https://api.openai.com/v1/ -> https://api.openai.com/v1/chat/completions
    url = base_url + 'chat/completions'

    user_prompt = build_user_prompt(stock_data, preset_name, conditions)

    headers = {
        'Content-Type': 'application/json',
        'Authorization': f'Bearer {api_key}',
    }

    payload = {
        'model': model,
        'messages': [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': user_prompt},
        ],
        'temperature': 0.3,
        'max_tokens': 2000,
    }

    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()

    content = data['choices'][0]['message']['content'].strip()

    # 尝试解析JSON，处理可能的markdown代码块包裹
    if content.startswith('```'):
        content = content.strip('`')
        if content.lower().startswith('json'):
            content = content[4:]
        content = content.strip()

    try:
        result = json.loads(content)
    except json.JSONDecodeError:
        # 尝试从文本中提取JSON
        start = content.find('{')
        end = content.rfind('}')
        if start >= 0 and end > start:
            result = json.loads(content[start:end+1])
        else:
            raise ValueError(f"大模型返回内容无法解析为JSON: {content[:200]}")

    return result
