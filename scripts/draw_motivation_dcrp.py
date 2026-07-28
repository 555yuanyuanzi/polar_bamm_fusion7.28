from pathlib import Path
import math

from PIL import Image, ImageDraw, ImageFont


OUT = Path("figures/motivation_dcrp.png")
OUT.parent.mkdir(exist_ok=True)

W, H = 2400, 1350
img = Image.new("RGB", (W, H), "#f7f9fc")
d = ImageDraw.Draw(img)

FONT_PATH = r"C:\Windows\Fonts\SourceHanSansSC-Medium.ttf"


def font(size):
    return ImageFont.truetype(FONT_PATH, size)


F_TITLE = font(58)
F_SUB = font(30)
F_PANEL = font(38)
F_MID = font(30)
F_TEXT = font(26)
F_SMALL = font(22)
F_TINY = font(19)

INK = "#172033"
MUTED = "#5b677a"
BLUE = "#2f6fed"
BLUE2 = "#eaf2ff"
ORANGE = "#e97b22"
ORANGE2 = "#fff2e5"
RED = "#d94b4b"
RED2 = "#ffecec"
GREEN = "#1f9d69"
GREEN2 = "#e8f7ef"


def rounded_box(xy, radius=18, fill="white", outline="#c9d3e2", width=3):
    d.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def center_text(text, cx, cy, fnt, fill=INK):
    d.text((cx, cy), text, font=fnt, fill=fill, anchor="mm")


def multiline_center(lines, cx, y, fnt, fill=INK, gap=8):
    yy = y
    for line in lines:
        d.text((cx, yy), line, font=fnt, fill=fill, anchor="ma")
        yy += fnt.size + gap
    return yy


def arrow(x1, y1, x2, y2, color=INK, width=5, head=18):
    d.line((x1, y1, x2, y2), fill=color, width=width)
    angle = math.atan2(y2 - y1, x2 - x1)
    p1 = (
        x2 - head * math.cos(angle - math.pi / 6),
        y2 - head * math.sin(angle - math.pi / 6),
    )
    p2 = (
        x2 - head * math.cos(angle + math.pi / 6),
        y2 - head * math.sin(angle + math.pi / 6),
    )
    d.polygon([(x2, y2), p1, p2], fill=color)


def draw_feature_patch(x, y, w, h, blur=False):
    rounded_box((x, y, x + w, y + h), radius=16, fill="#ffffff", outline="#d5deeb", width=2)
    for i in range(1, 5):
        xx = x + i * w / 5
        d.line((xx, y + 8, xx, y + h - 8), fill="#edf1f7", width=2)
    for j in range(1, 4):
        yy = y + j * h / 4
        d.line((x + 8, yy, x + w - 8, yy), fill="#edf1f7", width=2)
    d.line((x + 45, y + h - 45, x + w - 45, y + 45), fill=BLUE, width=8)
    if blur:
        for off, col in [(24, "#e9a160"), (48, "#f0c08f"), (-24, "#e9a160")]:
            d.line((x + 45 + off, y + h - 45, x + w - 45 + off, y + 45), fill=col, width=7)
        pts = []
        for t in range(0, 180, 8):
            pts.append((x + 60 + t, y + 55 + math.sin(t / 13) * 14))
        d.line(pts, fill=RED, width=4)


def small_token(text, x, y, fill, outline):
    bbox = d.textbbox((0, 0), text, font=F_SMALL)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    rounded_box((x, y, x + tw + 28, y + th + 18), radius=12, fill=fill, outline=outline, width=2)
    d.text((x + 14, y + 9), text, font=F_SMALL, fill=INK)


d.text((W / 2, 58), "运动模糊在网络内部造成的双重退化效应", font=F_TITLE, fill=INK, anchor="ma")
d.text((W / 2, 128), "DCRP-Net：退化感知特征校准与可靠传播", font=F_SUB, fill=MUTED, anchor="ma")

margin = 90
gap = 45
panel_w = (W - 2 * margin - 2 * gap) // 3
panel_h = 980
py = 210
pxs = [margin, margin + panel_w + gap, margin + 2 * (panel_w + gap)]

panel_defs = [
    ("(a) 块内特征歧义", ORANGE2, ORANGE),
    ("(b) 跨层传播污染", RED2, RED),
    ("(c) 本文：校准与可靠传播", GREEN2, GREEN),
]
for i, (title, fill, outline) in enumerate(panel_defs):
    x = pxs[i]
    rounded_box((x, py, x + panel_w, py + panel_h), radius=28, fill=fill, outline=outline, width=4)
    center_text(title, x + panel_w / 2, py + 50, F_PANEL)

# (a) Intra-block ambiguity
x = pxs[0]
draw_feature_patch(x + 95, py + 130, panel_w - 190, 240, blur=True)
center_text("局部复原块面对混合响应", x + panel_w / 2, py + 420, F_MID)
small_token("真实边缘", x + 88, py + 465, BLUE2, BLUE)
small_token("运动拖影", x + 292, py + 465, ORANGE2, ORANGE)
small_token("伪高频", x + 505, py + 465, RED2, RED)
rounded_box((x + 105, py + 565, x + panel_w - 105, py + 700), radius=18, fill="white", outline="#d8b26c", width=3)
center_text("普通局部变换", x + panel_w / 2, py + 600, F_MID)
center_text("难以判断：结构 or 退化？", x + panel_w / 2, py + 650, F_TEXT, fill=MUTED)
arrow(x + panel_w / 2, py + 705, x + panel_w / 2, py + 790, color=ORANGE, width=5)
rounded_box((x + 120, py + 790, x + panel_w - 120, py + 900), radius=18, fill="#fffaf5", outline=ORANGE, width=3)
multiline_center(["风险：拖影被误增强", "或真实边缘被过平滑"], x + panel_w / 2, py + 820, F_TEXT, gap=6)

# (b) Cross-layer contamination
x = pxs[1]
rounded_box((x + 70, py + 150, x + 250, py + 240), radius=16, fill="white", outline=BLUE, width=3)
center_text("Encoder", x + 160, py + 180, F_MID)
center_text("浅层特征", x + 160, py + 215, F_SMALL, fill=MUTED)
rounded_box((x + panel_w - 250, py + 150, x + panel_w - 70, py + 240), radius=16, fill="white", outline=GREEN, width=3)
center_text("Decoder", x + panel_w - 160, py + 180, F_MID)
center_text("重建特征", x + panel_w - 160, py + 215, F_SMALL, fill=MUTED)
arrow(x + 250, py + 195, x + panel_w - 250, py + 195, color=RED, width=6)
d.text((x + panel_w / 2, py + 145), "direct skip", font=F_SMALL, fill=RED, anchor="ma")
rounded_box((x + 145, py + 310, x + panel_w - 145, py + 455), radius=20, fill="white", outline=RED, width=3)
multiline_center(["浅层跳连特征", "结构细节 + 模糊残影 + 错位边缘"], x + panel_w / 2, py + 335, F_TEXT, gap=9)
arrow(x + panel_w / 2, py + 455, x + panel_w / 2, py + 565, color=RED, width=5)
rounded_box((x + 115, py + 565, x + panel_w - 115, py + 730), radius=18, fill="#fff8f8", outline=RED, width=3)
multiline_center(["无选择传播", "退化响应进入解码器"], x + panel_w / 2, py + 600, F_MID, gap=10)
draw_feature_patch(x + 150, py + 800, panel_w - 300, 120, blur=True)
center_text("重建污染 / 重影", x + panel_w / 2, py + 955, F_TEXT, fill=RED)

# (c) DCRP-Net
x = pxs[2]
rounded_box((x + 75, py + 135, x + panel_w - 75, py + 285), radius=20, fill="white", outline=ORANGE, width=3)
center_text("BAMM：块内特征校准", x + panel_w / 2, py + 170, F_MID)
multiline_center(["方向卷积 + 空洞卷积", "通道调制 + 空间门控"], x + panel_w / 2, py + 205, F_SMALL, fill=MUTED, gap=4)
arrow(x + panel_w / 2, py + 285, x + panel_w / 2, py + 370, color=ORANGE, width=5)
rounded_box((x + 120, py + 370, x + panel_w - 120, py + 455), radius=16, fill=ORANGE2, outline=ORANGE, width=2)
center_text("重整块内歧义特征", x + panel_w / 2, py + 413, F_MID)

rounded_box((x + 75, py + 535, x + panel_w - 75, py + 725), radius=20, fill="white", outline=GREEN, width=3)
center_text("RDPB / DFPB-Fusion", x + panel_w / 2, py + 570, F_MID)
multiline_center(["解码器特征作结构参照", "位置校准 + 置信调制 + 低置信抑制"], x + panel_w / 2, py + 608, F_SMALL, fill=MUTED, gap=4)
rounded_box((x + 115, py + 750, x + 255, py + 815), radius=12, fill=BLUE2, outline=BLUE, width=2)
center_text("Encoder", x + 185, py + 782, F_TINY)
rounded_box((x + panel_w - 255, py + 750, x + panel_w - 115, py + 815), radius=12, fill=GREEN2, outline=GREEN, width=2)
center_text("Decoder", x + panel_w - 185, py + 782, F_TINY)
arrow(x + 255, py + 782, x + panel_w - 255, py + 782, color=GREEN, width=4)
d.text((x + panel_w / 2, py + 748), "可靠细节传播", font=F_SMALL, fill=GREEN, anchor="ma")
rounded_box((x + 125, py + 870, x + panel_w - 125, py + 970), radius=18, fill=GREEN2, outline=GREEN, width=3)
multiline_center(["输出：结构细节增强", "模糊污染传播减少"], x + panel_w / 2, py + 900, F_TEXT, gap=6)

rounded_box((120, 1240, W - 120, 1315), radius=22, fill="white", outline="#cfd8e6", width=3)
d.text((W / 2, 1278), "核心动机：运动模糊不仅污染输入图像，也污染块内特征变换与跨层信息流。", font=F_MID, fill=INK, anchor="mm")

img.save(OUT, dpi=(220, 220))
print(OUT.resolve())
