"""matplotlib 中文字体探测与注册。

历史上为规避中文字体缺失，图表全用 S1/E1 英文编号，看图要对照 charts.md 翻译。
本机系统中文字体其实齐全（SimHei / 微软雅黑 / 宋体），这个妥协无技术必要。
本模块按优先级探测系统中文字体并注册到 matplotlib，让图能直接显示中文。

Plotly 用浏览器字体渲染中文，不需要本模块；这里主要服务仍产 matplotlib PNG 的
build_charts.py 等旧脚本，顺手消除英文编号妥协的根源。
"""
from __future__ import annotations

import matplotlib
import matplotlib.font_manager as fm

# 优先级：黑体类（无衬线、图表清晰）优先，其次衬线宋体兜底
_CANDIDATES = ["SimHei", "Microsoft YaHei", "SimSun", "STHeiti", "WenQuanYi Zen Hei"]


def find_chinese_font() -> str | None:
    """返回系统中第一个可用的中文字体名，找不到返回 None。"""
    available = {f.name for f in fm.fontManager.ttflist}
    for name in _CANDIDATES:
        if name in available:
            return name
    return None


def setup_chinese_font() -> str | None:
    """探测并把中文字体注册到 matplotlib 全局 rcParams。

    返回选中的字体名；全部探测失败时回退默认字体并返回 None（不抛错，
    调用方可据此决定是否退回英文标签）。同时关掉 Unicode 负号，避免负号显示成方框。
    """
    font = find_chinese_font()
    if font is not None:
        matplotlib.rcParams["font.sans-serif"] = [font] + matplotlib.rcParams.get(
            "font.sans-serif", []
        )
        matplotlib.rcParams["axes.unicode_minus"] = False
    return font
