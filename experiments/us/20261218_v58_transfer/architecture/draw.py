from pathlib import Path
from html import escape
from playwright.sync_api import sync_playwright
from PIL import Image

p = Path(__file__).parent
W, H = 1600, 2070
navy = "#102e48"
blue = "#24599b"
teal = "#00796f"
purple = "#6849a4"
gold = "#a75312"
grey = "#465f72"
s = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">'
]


def rect(x, y, w, h, c, outline="none", r=16):
    s.append(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}" stroke="{outline}" stroke-width="2"/>'
    )


def txt(x, y, v, size=23, c=navy, b=0, align="start"):
    s.append(
        f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{700 if b else 400}" text-anchor="{align}">{escape(v)}</text>'
    )


def line(points, c=grey, arr=True, th=3):
    pts = " ".join(f"{x},{y}" for x, y in points)
    s.append(
        f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="{th}" stroke-linejoin="round"/>'
    )
    if arr:
        (u, v), (x, y) = points[-2:]
        a = 90 if y > v else -90 if y < v else 0 if x > u else 180
        s.append(
            f'<path d="M0 0 L-14 -7 L-14 7 Z" fill="{c}" transform="translate({x},{y}) rotate({a})"/>'
        )


def heading(y, n, title, sub, c):
    rect(54, y - 32, 59, 43, c, r=10)
    txt(83, y, n, 25, "white", 1, "middle")
    txt(131, y, title, 31, c, 1)
    txt(1544, y, sub, 21, grey, 0, "end")


def card(x, y, w, h, title, items, c=blue, fill="#edf4fc"):
    rect(x, y, w, h, fill)
    txt(x + 23, y + 39, title, 26, c, 1)
    for i, v in enumerate(items):
        txt(x + 23, y + 79 + i * 34, v, 22)


def mid(x, y, v, size=22, c=navy, b=0):
    txt(x, y, v, size, c, b, "middle")


rect(0, 0, W, H, "#ffffff", r=0)
rect(0, 0, W, 154, navy, r=0)
txt(55, 48, "GNSS   /   ZWD　　时空联合模型　　•　　美国逐小时方案", 22, "#96dfd1", 1)
txt(53, 116, "天顶湿延迟场重建与概率预报", 49, "white", 1)
txt(1540, 109, "v5.6  主干    +    v5.8  条件校准", 26, "#ffffff", 1, "end")
heading(
    214,
    "01",
    "两次起报共享同一套网络参数",
    "t 为当前起报时刻    ·    R 为参考站数    ·    N 为预测站数",
    blue,
)
rect(54, 239, 1492, 96, "#f1f5f8")
txt(77, 276, "参考站输入", 23, blue, 1)
txt(234, 276, "连续 337 个整点的 ZWD、缺测标记与 8 维静态地理特征", 23)
txt(77, 313, "预测站输入", 23, blue, 1)
txt(
    234,
    313,
    "坐标、高程、地形及海岸信息，另提供 UTC 时钟。预测站实测仅用于监督和评分。",
    22,
)
for x in [280, 1320]:
    line([(x, 335), (x, 373)], blue)
card(
    54,
    374,
    450,
    186,
    "上次起报  ·  t − 1",
    [
        "窗口  t−336 至 t−1，336 帧",
        "预测站先验轨迹及其不确定性",
        "参考站对 t 的一步预报",
    ],
    blue,
)
card(
    555,
    374,
    490,
    186,
    "计算参考站创新量",
    [
        "当前实测减去上次的一步预报",
        "保留有效观测，按预测尺度标准化",
        "生成节点改正量和协方差更新特征",
    ],
    gold,
    "#fff3e6",
)
card(
    1096,
    374,
    450,
    186,
    "本次起报  ·  t",
    [
        "窗口  t−335 至 t，336 帧",
        "在编码后注入节点改正量",
        "生成当前及未来六小时的初值",
    ],
    blue,
)
line([(504, 467), (555, 467)], gold)
line([(1045, 467), (1096, 467)], gold)
line([(800, 335), (800, 374)], gold)
line([(1320, 560), (1320, 592)], blue)
line([(54, 469), (25, 469), (25, 1631), (54, 1631)], gold)
s.append(
    '<text transform="translate(32 1270) rotate(-90)" font-size="20" fill="#a75312" text-anchor="middle" stroke="white" stroke-width="8" paint-order="stroke">上次起报的预测轨迹与先验信息</text>'
)
heading(
    625,
    "02",
    "共享主干  /  参考站时空编码",
    "每次起报执行一次    ·    下图展开本次起报",
    teal,
)
rect(54, 650, 720, 350, "#eaf7f4")
txt(79, 692, "长历史  ·  多分辨率分片自注意力", 27, teal, 1)
txt(80, 735, "历史分段", 20, grey)
txt(291, 735, "每片长度", 20, grey)
txt(449, 735, "片数", 20, grey)
txt(559, 735, "共 35 个片段", 20, grey)
for i, (a, w, n) in enumerate(
    [("0–24 h", 2, 12), ("24–72 h", 6, 8), ("72–168 h", 12, 8), ("168–336 h", 24, 7)]
):
    y = 771 + 35 * i
    txt(81, y, a, 22)
    txt(294, y, str(w) + " h", 22)
    txt(455, y, str(n), 22)
    for j in range(n):
        rect(
            551 + j * 16,
            y - 17,
            12,
            18,
            ["#00796f", "#208f83", "#49a799", "#70bcb0"][i],
            r=3,
        )
txt(80, 926, "32 维嵌入 + 位置编码 → 双头注意力（每头 16 维）", 22)
txt(80, 965, "按地理特征、可用率和近期表征加权四个窗口 → 96 维", 22, teal, 1)
rect(825, 650, 721, 350, "#eaf7f4")
txt(850, 692, "短历史  ·  逐帧图消息与 LSTM", 27, teal, 1)
txt(850, 734, "最近 7 帧提取 ZWD、差分、可用性与时钟特征", 22)
for i in range(7):
    x = 891 + i * 97
    rect(x - 32, 761, 64, 43, "#ffffff", "#a5d3cb", 9)
    mid(x, 790, "t" if i == 6 else "t−" + str(6 - i), 19, teal, 1)
    if i < 6:
        line([(x + 32, 782), (x + 63, 782)], teal, True, 2)
txt(850, 846, "单帧嵌入 + 长历史背景 + 地理编码 → 96 维", 22)
txt(850, 885, "16 个邻站交换图消息，双头汇聚 → 32 维", 22)
txt(850, 924, "拼接 96 + 32 维特征 → LSTM（128 → 96）", 22)
txt(850, 965, "末帧隐藏态融合图消息、地理与长历史残差", 22, teal, 1)
line([(774, 846), (825, 846)], teal)
line([(1185, 1000), (1185, 1039)], teal)
rect(54, 1039, 1492, 75, teal)
mid(
    800,
    1087,
    "参考站隐藏态  [B, R, 96]     +     本次节点改正量  [B, R, 96]     →     空间查询的键和值",
    26,
    "white",
    1,
)
line([(800, 1114), (800, 1154)], teal)
heading(
    1190,
    "03",
    "按位置与预报时效查询空间场",
    "h = 0, 1, …, 6 小时    ·    七个时效直接输出",
    blue,
)
card(
    54,
    1218,
    439,
    205,
    "预测站查询  Q",
    [
        "预测站地理编码与 UTC 时钟",
        "从 64 个候选参考站读取信息",
        "结合高差与观测距今时间",
        "估计初始状态和有效传播方向",
    ],
)
card(
    539,
    1218,
    526,
    205,
    "8 个尺度的空间注意力",
    [
        "尺度参数（km）",
        "15  /  25  /  40  /  55  /  75  /  100  /  140  /  200",
        "沿学习方向按时效偏移查询位置",
        "融合内容相似度、距离与观测新鲜度",
    ],
)
card(
    1111,
    1218,
    435,
    205,
    "联合预测头",
    [
        "多尺度聚合与高程改正",
        "每个目标、每个时效构建上下文",
        "输出均值、尺度、时间相关参数",
        "以及 16 维空间相关因子",
    ],
)
line([(493, 1320), (539, 1320)], blue)
line([(1065, 1320), (1111, 1320)], blue)
line([(1328, 1423), (1328, 1447), (710, 1447), (710, 1527)], blue)
heading(
    1498,
    "04",
    "跨起报更新与联合概率输出",
    "B 为批量大小    ·    校准保持均值和相关矩阵不变",
    purple,
)
card(
    54,
    1527,
    705,
    214,
    "对齐上次轨迹并融合创新量",
    [
        "上次 +1 至 +6 h  ↔  本次 0 至 +5 h",
        "本次 +6 h 无重叠先验，轨迹差项置零",
        "局地 16 站创新量 + 低秩协方差条件改正",
        "融合方差缩减、地理特征和网络上下文",
    ],
    purple,
    "#f3effc",
)
card(
    817,
    1527,
    729,
    214,
    "主干输出  ·  v5.6 control",
    [
        "μ  均值、σ  尺度、ρ  时间相关参数     [B, N, 7]",
        "F  低秩空间相关因子                         [B, N, 7, 16]",
        "26 维更新输入 → 19 维输出，修正 μ、σ 和 F",
        "ρ  保留本次预测头的输出",
    ],
    purple,
    "#f3effc",
)
line([(759, 1631), (817, 1631)], purple)
line([(1180, 1741), (1180, 1781)], purple)
rect(54, 1781, 1492, 143, "#f3effc")
txt(78, 1822, "条件 Student-t 校准  ·  v5.8", 26, purple, 1)
txt(78, 1861, "7 个时效 × 5 个预测尺度分组 → 35 个系数，自由度约 8.55", 22)
txt(78, 1899, "按组调整分布尺度，保留站间及跨时相关结构", 22)
line([(810, 1852), (884, 1852)], purple)
txt(920, 1822, "最终产品", 26, purple, 1)
txt(920, 1861, "当前重建与未来 1–6 h 的 ZWD 概率预报", 22)
txt(920, 1899, "单站预测区间、时空协方差与二元误差椭圆", 22)
line([(54, 1960), (1546, 1960)], "#ccd8e1", False, 2)
txt(55, 2001, "适用范围", 21, navy, 1)
txt(
    182,
    2001,
    "美国逐小时版本。两次起报联合计算，未使用预测站历史实测，也未启用额外移动传播分支。",
    21,
    grey,
)
txt(55, 2039, "代码依据", 21, navy, 1)
txt(
    182,
    2039,
    "encoders.py    /    model.py    /    scale.py    /    joint.py    /    flow56.py    /    calibrate58.py",
    20,
    grey,
)
s.append("</svg>")
svg = "".join(s)
(p / "architecture.svg").write_text(svg, encoding="utf8")
with sync_playwright() as api:
    browser = api.chromium.launch(channel="msedge", headless=True)
    page = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=1.5)
    page.set_content(
        f"<style>@page{{margin:0}}body{{margin:0}}svg{{display:block}}</style>" + svg
    )
    page.evaluate("document.fonts.ready")
    print(
        page.evaluate(
            """Array.from(document.querySelectorAll('text')).map(x=>[x.textContent,x.getBBox().x+x.getBBox().width]).filter(x=>x[1]>1550)"""
        )
    )
    page.screenshot(path=str(p / "architecture.png"))
    page.pdf(
        path=str(p / "architecture.pdf"),
        width=f"{W}px",
        height=f"{H}px",
        print_background=True,
    )
    browser.close()
(Path("artifacts/ground_field_v2/v58_transfer")).mkdir(parents=True, exist_ok=True)
Image.open(p / "architecture.png").resize((880, 1139)).save(
    "artifacts/ground_field_v2/v58_transfer/arch_preview.png"
)
