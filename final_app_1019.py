import os, io, json, math, zipfile
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import segmentation_models_pytorch as smp
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.patches import Arc

# ---------------------------
# Page setup
# ---------------------------
st.set_page_config(page_title="Spine Angle Analyzer AI", page_icon="🦴", layout="wide")
# --- Global typography ---
st.markdown("""
<style>
html, body, .block-container { font-size: 19px; }
h1, .stMarkdown h1 { font-size: 34px !important; }
h2, .stMarkdown h2 { font-size: 26px !important; }
.stButton > button, .stDownloadButton > button { font-size: 17px !important; }
</style>
""", unsafe_allow_html=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FEMUR_IMG_SIZE = 512      # femur head model input size (square warp)
LUMBAR_SIZE    = 256      # lumbar line model input size (letterbox square)

# ---------------------------
# Femur head model (2-chan UNet-ish with ResNet34 encoder)
# ---------------------------
# === replace existing SmallUNet2 & load_femur_model ===
class SmallUNet2(nn.Module):
    def __init__(self, in_ch=1, out_ch=2):
        super().__init__()
        backbone = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        orig = backbone.conv1
        new_conv = nn.Conv2d(in_ch, orig.out_channels, orig.kernel_size, orig.stride, orig.padding,
                             bias=(orig.bias is not None))
        with torch.no_grad():
            w = orig.weight.mean(dim=1, keepdim=True).repeat(1, in_ch, 1, 1)  # RGB 평균으로 초기화
            new_conv.weight.copy_(w)
            if orig.bias is not None: new_conv.bias.copy_(orig.bias)
        backbone.conv1 = new_conv

        self.enc = nn.Sequential(*list(backbone.children())[:-2])
        self.up1 = nn.ConvTranspose2d(512,256,2,2)
        self.up2 = nn.ConvTranspose2d(256,128,2,2)
        self.up3 = nn.ConvTranspose2d(128,64,2,2)
        self.up4 = nn.ConvTranspose2d(64,32,2,2)
        self.out = nn.Conv2d(32, out_ch, 1)

    def forward(self, x):
        x = self.enc(x)
        x = F.relu(self.up1(x))
        x = F.relu(self.up2(x))
        x = F.relu(self.up3(x))
        x = F.relu(self.up4(x))
        x = F.interpolate(x, (FEMUR_IMG_SIZE, FEMUR_IMG_SIZE), mode='bilinear', align_corners=False)
        return self.out(x)

class SmallUNet22(nn.Module):
    def __init__(self, in_ch=1, out_ch=22, img_size=256):
        super().__init__()
        self.img_size = img_size
        backbone = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        orig = backbone.conv1
        new_conv = nn.Conv2d(in_ch, orig.out_channels, orig.kernel_size, orig.stride, orig.padding,
                             bias=(orig.bias is not None))
        with torch.no_grad():
            w = orig.weight.mean(dim=1, keepdim=True).repeat(1, in_ch, 1, 1)
            new_conv.weight.copy_(w)
            if orig.bias is not None: new_conv.bias.copy_(orig.bias)
        backbone.conv1 = new_conv
        self.enc = nn.Sequential(*list(backbone.children())[:-2])  # (B,512,H/32,W/32)
        self.up1 = nn.ConvTranspose2d(512,256,2,2)
        self.up2 = nn.ConvTranspose2d(256,128,2,2)
        self.up3 = nn.ConvTranspose2d(128,64,2,2)
        self.up4 = nn.ConvTranspose2d(64,32,2,2)
        self.out = nn.Conv2d(32, out_ch, 1)

    def forward(self, x):
        x = self.enc(x)
        x = F.relu(self.up1(x)); x = F.relu(self.up2(x))
        x = F.relu(self.up3(x)); x = F.relu(self.up4(x))
        x = F.interpolate(x, (self.img_size, self.img_size), mode='bilinear', align_corners=False)
        return self.out(x)  # (B,22,H,W)
    

@st.cache_resource(show_spinner=False)
def load_femur_model(weights_path: str):
    m = SmallUNet2(in_ch=1, out_ch=2).to(DEVICE)
    sd = torch.load(weights_path, map_location=DEVICE)  # 저장 시 state_dict만 저장했을 것
    m.load_state_dict(sd)
    m.eval()
    return m

def femur_infer_simple(model, gray):
    H0, W0 = gray.shape[:2]
    img = cv2.resize(gray, (FEMUR_IMG_SIZE, FEMUR_IMG_SIZE)).astype(np.float32)/255.0
    tens = torch.from_numpy(img[None, None, ...]).float().to(DEVICE)  # (1,1,512,512)
    with torch.no_grad():
        phm = model(tens).squeeze(0).detach().cpu().numpy()  # (2,512,512)
    pts = []
    for c in range(2):
        y, x = np.unravel_index(np.argmax(phm[c]), phm[c].shape)
        pts.append((float(x), float(y)))
    pts = np.array(pts, dtype=np.float32)
    pts[:, 0] *= W0 / float(FEMUR_IMG_SIZE)
    pts[:, 1] *= H0 / float(FEMUR_IMG_SIZE)
    order = np.argsort(pts[:, 0])  # x 기준 좌/우
    left  = tuple(map(float, pts[order[0]]))
    right = tuple(map(float, pts[order[1]]))
    return left, right

# ---------------------------
# Lumbar line model (SMP Unet, 1-channel heatmap)
# ---------------------------
@st.cache_resource(show_spinner=False)
def load_lumbar_model(weights_path: str):
    m = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        decoder_use_batchnorm=True,
        decoder_attention_type="scse",
        decoder_channels=(256,128,64,32,16),
        in_channels=3,
        classes=1,
        activation="sigmoid"
    ).to(DEVICE)
    for p in m.encoder.parameters(): p.requires_grad = False
    sd = torch.load(weights_path, map_location=DEVICE)
    m.load_state_dict(sd)
    m.eval()
    return m

def preprocess_letterbox(gray: np.ndarray, size=LUMBAR_SIZE):
    """Letterbox to square, keep aspect ratio, return tensor and meta."""
    H0, W0 = gray.shape[:2]
    s = min(size/float(W0), size/float(H0))
    newW, newH = int(round(W0*s)), int(round(H0*s))
    resized = cv2.resize(gray, (newW, newH), interpolation=cv2.INTER_LINEAR)
    canvas  = np.zeros((size, size), dtype=resized.dtype)
    pad_x   = (size-newW)//2
    pad_y   = (size-newH)//2
    canvas[pad_y:pad_y+newH, pad_x:pad_x+newW] = resized
    img3 = cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)
    tens = torch.from_numpy(img3).float().permute(2,0,1).unsqueeze(0)/255.0
    meta = dict(mode="letterbox", W0=W0, H0=H0, scale=s, pad_x=pad_x, pad_y=pad_y)
    return tens.to(DEVICE), meta

def extract_lines_from_heatmap(heatmap, num_lines=11, threshold=0.5):
    """Find long axes of connected components."""
    if isinstance(heatmap, torch.Tensor):
        heatmap = heatmap.squeeze(0).detach().cpu().numpy()
    _, binm = cv2.threshold((heatmap*255).astype(np.uint8), int(threshold*255), 255, cv2.THRESH_BINARY)
    n, labels, *_ = cv2.connectedComponentsWithStats(binm, connectivity=8)
    lines = []
    for lbl in range(1, n):
        mask = (labels == lbl).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            lines.append(None); continue
        pts = np.vstack(contours).squeeze(axis=1)
        if len(pts) < 2:
            lines.append(None); continue
        d = np.linalg.norm(pts[:, None] - pts, axis=2)
        i, j = np.unravel_index(np.argmax(d), d.shape)
        p1, p2 = tuple(pts[i]), tuple(pts[j])
        lines.append((p1[0], p1[1], p2[0], p2[1]))
    while len(lines) < num_lines: lines.append(None)
    return lines[:num_lines]

@st.cache_resource(show_spinner=False)
def load_lumbar_point_model(weights_path: str):
    m = SmallUNet22(in_ch=1, out_ch=22, img_size=LUMBAR_SIZE).to(DEVICE)
    sd = torch.load(weights_path, map_location=DEVICE)
    m.load_state_dict(sd, strict=True)
    m.eval()
    return m

# (2) letterbox: 1채널 텐서로 (B,1,256,256)
def preprocess_letterbox_point(gray: np.ndarray, size=LUMBAR_SIZE):
    H0, W0 = gray.shape[:2]
    s = min(size/float(W0), size/float(H0))
    newW, newH = int(round(W0*s)), int(round(H0*s))
    resized = cv2.resize(gray, (newW, newH), interpolation=cv2.INTER_LINEAR)
    canvas  = np.zeros((size, size), dtype=resized.dtype)
    pad_x   = (size-newW)//2
    pad_y   = (size-newH)//2
    canvas[pad_y:pad_y+newH, pad_x:pad_x+newW] = resized
    tens = torch.from_numpy(canvas).float()[None, None, ...]/255.0  # (1,1,H,W)
    meta = dict(mode="letterbox", W0=W0, H0=H0, scale=s, pad_x=pad_x, pad_y=pad_y)
    return tens.to(DEVICE), meta

# (3) heatmap argmax → (22,2) (x,y)
def heat_argmax(heat_22):  # (22,256,256) or torch Tensor
    if isinstance(heat_22, torch.Tensor):
        heat_22 = heat_22.detach().cpu().numpy()
    C,H,W = heat_22.shape
    idx = heat_22.reshape(C,-1).argmax(-1)
    ys = (idx // W).astype(np.float32); xs = (idx % W).astype(np.float32)
    return np.stack([xs, ys], axis=-1)  # (22,2)

# (4) 22개 포인트 → 11개 라인 (좌->우)
def pair_to_lines(pts22):
    lines=[]
    for k in range(11):
        L = pts22[2*k]; R = pts22[2*k+1]
        if L[0] <= R[0]: lines.append((tuple(L), tuple(R)))
        else:            lines.append((tuple(R), tuple(L)))
    return lines

# (5) 256 좌표 → 원본 좌표
def map_lines_to_original(lines_lr, meta):
    out = []
    s, px, py = meta["scale"], meta["pad_x"], meta["pad_y"]
    for (lx,ly),(rx,ry) in lines_lr:
        out.append((((lx-px)/s, (ly-py)/s), ((rx-px)/s, (ry-py)/s)))
    return out

def sort_lines_top_to_bottom(lines):
    valid = [l for l in lines if l is not None]
    valid.sort(key=lambda l: min(l[1], l[3]))  # y ascending
    lr = []
    for x1,y1,x2,y2 in valid:
        lr.append(((x1,y1),(x2,y2)) if x1 <= x2 else ((x2,y2),(x1,y1)))
    return lr

def map_lines_to_original(lines_lr, meta):
    out = []
    s, px, py = meta["scale"], meta["pad_x"], meta["pad_y"]
    for (lx,ly),(rx,ry) in lines_lr:
        out.append((((lx-px)/s, (ly-py)/s), ((rx-px)/s, (ry-py)/s)))
    return out

# ---------------------------
# Geometry & drawing
# ---------------------------
def _to_vec(a, b): return np.array([b[0]-a[0], b[1]-a[1]], dtype=float)
def _norm(v): n=np.linalg.norm(v); return v/n if n>1e-8 else v*0
def _angle_between(v1, v2):
    n1, n2 = _norm(v1), _norm(v2)
    return math.degrees(math.acos(float(np.clip(np.dot(n1, n2), -1.0, 1.0))))
def _line_midpoint(p, q): return ((p[0]+q[0])/2.0, (p[1]+q[1])/2.0)
def angle_between_lines(p1, p2, q1, q2):
    th = _angle_between(_to_vec(p1,p2), _to_vec(q1,q2))
    return min(th, 180.0 - th)
def line_intersection(p1, p2, q1, q2):
    x1,y1=p1; x2,y2=p2; x3,y3=q1; x4,y4=q2
    denom=(x1-x2)*(y3-y4)-(y1-y2)*(x3-x4)
    if abs(denom)<1e-9: return None
    px=((x1*y2-y1*x2)*(x3-x4)-(x1-x2)*(x3*y4-y3*x4))/denom
    py=((x1*y2-y1*x2)*(y3-y4)-(y1-y2)*(x3*y4-y3*x4))/denom
    return (float(px), float(py))
def extend_line_through_points(p1, p2, L):
    v=_to_vec(p1,p2); n=np.linalg.norm(v)
    if n<1e-9: return p1,p2
    u=v/n
    return (p1[0]-u[0]*L, p1[1]-u[1]*L), (p1[0]+u[0]*L, p1[1]+u[1]*L)

def compute_SS_PI_PT(left, right, fh_left, fh_right, lines_orig=None):
    v_plate = _to_vec(left, right)
    mp = _line_midpoint(left, right)
    mf = _line_midpoint(fh_left, fh_right)
    SS = min(_angle_between(v_plate, np.array([1.0,0.0])), 180.0 - _angle_between(v_plate, np.array([1.0,0.0])))
    v_normal = np.array([-v_plate[1], v_plate[0]])
    PI = min(_angle_between(_to_vec(mp, mf), v_normal), 180.0 - _angle_between(_to_vec(mp, mf), v_normal))
    PT = min(_angle_between(_to_vec(mf, mp), np.array([0.0,-1.0])), 180.0 - _angle_between(_to_vec(mf, mp), np.array([0.0,-1.0])))
    out = {"SS":SS, "PI":PI, "PT":PT, "mid_plate":mp, "mid_fh":mf,
           "v_plate":v_plate, "v_normal":v_normal, "v_mplate_to_fh":_to_vec(mp,mf),
           "v_fh_to_plate":_to_vec(mf,mp), "v_vertical":np.array([0.0,-1.0])}
    if lines_orig and len(lines_orig)>=5:
        (S1L,S1R)=lines_orig[-1]; (L4L,L4R)=lines_orig[-5]; (L1L,L1R)=lines_orig[0]
        out.update({
            "S1_line":(S1L,S1R),
            "L4sup_line":(L4L,L4R),
            "L4sup_vs_S1_angle": angle_between_lines(L4L,L4R,S1L,S1R),
            "L4sup_S1_intersection": line_intersection(L4L,L4R,S1L,S1R),
            "L1sup_line":(L1L,L1R),
            "L1sup_vs_S1_angle": angle_between_lines(L1L,L1R,S1L,S1R),
            "L1sup_S1_intersection": line_intersection(L1L,L1R,S1L,S1R)
        })
    else:
        out.update({"S1_line":None, "L4sup_line":None, "L4sup_vs_S1_angle":None, "L4sup_S1_intersection":None,
                    "L1sup_line":None, "L1sup_vs_S1_angle":None, "L1sup_S1_intersection":None})
    return out

def _deg(v): return math.degrees(math.atan2(v[1], v[0]))
def _minor_span(a1, a2):
    a1=(a1+360)%360; a2=(a2+360)%360; d=(a2-a1+360)%360
    return (a1, a1+d) if d<=180 else (a2, a2+((a1-a2+360)%360))
def _add_arc(ax, center, v_from, v_to, r, color, label, lw=2.0, k=1.10):
    th1, th2 = _minor_span(_deg(v_from), _deg(v_to))
    arc = Arc(center, 2*r, 2*r, angle=0, theta1=th1, theta2=th2, color=color, lw=lw)
    ax.add_patch(arc)
    mid=(th1+th2)/2
    ax.text(center[0]+r*math.cos(math.radians(mid))*k,
            center[1]+r*math.sin(math.radians(mid))*k,
            label, color=color, ha='center', va='center', weight='bold')

import io, matplotlib.pyplot as plt
from matplotlib.patches import Arc
import matplotlib.patheffects as pe

def draw_overlay(gray, left, right, fh_left, fh_right, angles, all_lines=None):
    H, W = gray.shape[:2]
    fig = plt.figure(figsize=(W/100, H/100), dpi=100)
    ax = plt.Axes(fig, [0, 0, 1, 1])
    fig.add_axes(ax)
    ax.imshow(gray, cmap='gray')
    ax.set_axis_off()

    # ===== 스타일 & 색 =====
    # 굵기
    LW_GUIDE    = 2.6
    LW_SELECTED = 4.4
    LW_PI_PT    = 3.6
    ARC_LW      = 3.4

    # 형광 팔레트
    COL_ENDPLATE   = '#FF3B3B'   # 강한 레드
    COL_HORIZON    = '#33A1FF'   # 형광 파랑
    COL_NORMAL     = '#FF00FF'   # 핫핑크(법선/수직)
    COL_PI         = '#FFA500'   # 네온 오렌지
    COL_PT         = '#39FF14'   # 네온 라임
    COL_L4         = '#00FFFF'   # 네온 시안
    COL_L1         = '#1BE7FF'   # 밝은 시안-블루
    COL_S1         = '#FFF200'   # 네온 옐로

    # 외곽선 효과(모든 선/텍스트)
    stroke_sel   = [pe.Stroke(linewidth=LW_SELECTED+2.0, foreground='black'), pe.Normal()]
    stroke_guide = [pe.Stroke(linewidth=LW_GUIDE+1.8,  foreground='black'), pe.Normal()]
    stroke_pi    = [pe.Stroke(linewidth=LW_PI_PT+1.8,  foreground='black'), pe.Normal()]
    stroke_arc   = [pe.Stroke(linewidth=ARC_LW+1.8,    foreground='black'), pe.Normal()]
    text_fx      = [pe.withStroke(linewidth=3.0, foreground='black')]

    # 길이 등
    seg_len = max(H, W) * 0.60
    r_mp, r_mf = H * 0.12, H * 0.14

    # ===== 유틸 =====
    def _to_vec(a,b): return np.array([b[0]-a[0], b[1]-a[1]], float)
    def _deg(v): return math.degrees(math.atan2(v[1], v[0]))
    def _minor_span(a1,a2):
        a1=(a1+360)%360; a2=(a2+360)%360; d=(a2-a1+360)%360
        return (a1, a1+d) if d<=180 else (a2, a2+((a1-a2+360)%360))
    def _add_arc(ax, center, v_from, v_to, r, color, label):
        th1, th2 = _minor_span(_deg(v_from), _deg(v_to))
        arc = Arc(center, 2*r, 2*r, angle=0, theta1=th1, theta2=th2, color=color, lw=ARC_LW)
        arc.set_path_effects(stroke_arc); ax.add_patch(arc)
        mid=(th1+th2)/2
        tx = center[0]+r*math.cos(math.radians(mid))*1.08
        ty = center[1]+r*math.sin(math.radians(mid))*1.08
        ax.text(tx, ty, label, color=color, fontsize=18, weight='bold',
                ha='center', va='center', path_effects=text_fx)

    def _extend(p1, p2, L):
        v = _to_vec(p1,p2); n = np.linalg.norm(v)
        if n < 1e-9: return p1, p2
        u = v/n
        return (p1[0]-u[0]*L, p1[1]-u[1]*L), (p1[0]+u[0]*L, p1[1]+u[1]*L)

    # ===== 각종 벡터/점 =====
    mp   = angles["mid_plate"]; mf = angles["mid_fh"]
    v_plate = angles["v_plate"]; v_normal = angles["v_normal"]
    v_m2f = angles["v_mplate_to_fh"]; v_fh2mp = angles["v_fh_to_plate"]
    v_vert = angles["v_vertical"]

    # ===== 배경 보조선(연한 빨강) =====
    if all_lines:
        for (lx,ly),(rx,ry) in all_lines:
            ln, = ax.plot([lx,rx],[ly,ry], '-', lw=1.8, color='#ff7a7a', alpha=0.45)
            ln.set_path_effects([pe.Stroke(linewidth=2.8, foreground='black', alpha=0.25), pe.Normal()])

    # ===== 메인 구성 =====
    # 선택 endplate
    ln, = ax.plot([left[0], right[0]],[left[1], right[1]], '-', lw=LW_SELECTED, color=COL_ENDPLATE)
    ln.set_path_effects(stroke_sel)

    # 수평선(SS)
    ln, = ax.plot([0, W],[mp[1], mp[1]], linestyle=(0,(10,8)), lw=LW_GUIDE, color=COL_HORIZON)
    ln.set_path_effects(stroke_guide)

    # 법선(보라 계열)
    n = v_normal/(np.linalg.norm(v_normal)+1e-9)
    p0n = (mp[0]-n[0]*seg_len, mp[1]-n[1]*seg_len)
    p1n = (mp[0]+n[0]*seg_len, mp[1]+n[1]*seg_len)
    ln, = ax.plot([p0n[0],p1n[0]],[p0n[1],p1n[1]], linestyle=(0,(10,8)), lw=LW_GUIDE, color=COL_NORMAL)
    ln.set_path_effects(stroke_guide)

    # PI/PT 구성선
    ln, = ax.plot([mp[0],mf[0]],[mp[1],mf[1]], '-', lw=LW_PI_PT, color=COL_PI)
    ln.set_path_effects(stroke_pi)
    vv = v_vert/(np.linalg.norm(v_vert)+1e-9)
    p0v = (mf[0]-vv[0]*seg_len, mf[1]-vv[1]*seg_len)
    p1v = (mf[0]+vv[0]*seg_len, mf[1]+vv[1]*seg_len)
    ln, = ax.plot([p0v[0],p1v[0]],[p0v[1],p1v[1]], linestyle=(0,(10,8)), lw=LW_GUIDE, color=COL_NORMAL)
    ln.set_path_effects(stroke_guide)

    # femur 포인트 — 글로우(크게) + 흰 링 + 형광 속점
    def _neon_point(x, y, col_hex):
        # 글로우
        ax.scatter([x],[y], s=260, c=col_hex, alpha=0.25, zorder=6)
        # 흰 링
        ax.scatter([x],[y], s=180, facecolors='none', edgecolors='white', linewidths=2.2, zorder=7)
        # 속 점
        ax.scatter([x],[y], s=110, c=col_hex, edgecolors='black', linewidths=0.8, zorder=8)
    _neon_point(fh_left[0],  fh_left[1],  '#00F5FF')   # 형광 시안
    _neon_point(fh_right[0], fh_right[1], '#00F5FF')
    # 기준점들
    ax.scatter([mf[0]],[mf[1]], s=120, c='gold', edgecolors='black', linewidths=0.9, zorder=8)
    ax.scatter([mp[0]],[mp[1]], s=120, c='white', edgecolors='black', linewidths=0.9, zorder=8)

    # 아크(SS/PI/PT)
    _add_arc(ax, mp, v_plate, np.array([1.0,0.0]), r_mp, COL_HORIZON, f"{angles['SS']:.1f}°")
    _add_arc(ax, mp, v_m2f,  v_normal,              r_mp*1.25, COL_PI,     f"{angles['PI']:.1f}°")
    _add_arc(ax, mf, v_fh2mp, v_vert,               r_mf,       COL_PT,     f"{angles['PT']:.1f}°")

    # ===== L4sup_vs_S1 / L1sup_vs_S1 =====
    def _draw_level_pair(line_pair, color, label, arc_r):
        if not line_pair or not angles.get("S1_line"): return
        (Lx1, Ly1), (Lx2, Ly2) = line_pair
        (Sx1, Sy1), (Sx2, Sy2) = angles["S1_line"]

        # 원래 선 + 연장선
        ln, = ax.plot([Lx1, Lx2],[Ly1, Ly2], '-', lw=LW_PI_PT, color=color, alpha=0.95)
        ln.set_path_effects(stroke_pi)
        a,b = _extend((Lx1,Ly1), (Lx2,Ly2), max(H,W))
        ln2, = ax.plot([a[0], b[0]],[a[1], b[1]], ':', lw=LW_GUIDE, color=color, alpha=0.9)
        ln2.set_path_effects(stroke_guide)

        ln, = ax.plot([Sx1, Sx2],[Sy1, Sy2], '-', lw=LW_PI_PT, color=COL_S1, alpha=0.95)
        ln.set_path_effects(stroke_pi)
        a,b = _extend((Sx1,Sy1), (Sx2,Sy2), max(H,W))
        ln2, = ax.plot([a[0], b[0]],[a[1], b[1]], ':', lw=LW_GUIDE, color=COL_S1, alpha=0.9)
        ln2.set_path_effects(stroke_guide)

        # 교점 + 아크
        xpt = angles.get(f"{label}_S1_intersection")
        ang = angles.get(f"{label}_vs_S1_angle")
        if xpt is not None and ang is not None:
            ax.scatter([xpt[0]],[xpt[1]], s=140, c=color, edgecolors='black', linewidths=0.9, zorder=9)
            _add_arc(ax, xpt, _to_vec(xpt, (Lx2, Ly2)), _to_vec(xpt, (Sx2, Sy2)), arc_r, color, f"{ang:.1f}°")

    _draw_level_pair(angles.get("L4sup_line"), COL_L4, "L4sup", r_mp*1.10)
    _draw_level_pair(angles.get("L1sup_line"), COL_L1, "L1sup", r_mp*0.95)

    # 상단 제목
    ax.text(W/2, H*0.05, f"SS={angles['SS']:.1f}°, PI={angles['PI']:.1f}°, PT={angles['PT']:.1f}°",
            color='white', ha='center', va='center', fontsize=20, weight='bold', path_effects=text_fx)

    buf = io.BytesIO()
    fig.savefig(buf, format="jpg", dpi=300)
    plt.close(fig); buf.seek(0)
    return buf

# ---------------------------
# VIA CSV builder
# ---------------------------
def make_via_row(filename, file_size, region_id=None, cx=None, cy=None,
                 name="point", attrs=None, region_count=None, file_attrs=None):
    if file_attrs is not None:
        return {
            "filename": filename, "file_size": file_size,
            "file_attributes": json.dumps(file_attrs),
            "region_count": "", "region_id": "",
            "region_shape_attributes": "{}", "region_attributes": "{}"
        }
    shape = {"name": name}
    if name == "point":
        shape.update({"cx": int(round(cx)), "cy": int(round(cy))})
    return {
        "filename": filename, "file_size": file_size,
        "file_attributes": "{}",
        "region_count": region_count if region_count is not None else "",
        "region_id": region_id,
        "region_shape_attributes": json.dumps(shape),
        "region_attributes": json.dumps(attrs or {})
    }

def _round_or_blank(x, nd=3): return None if x is None else round(float(x), nd)

def build_via_dataframe(image_filename, image_bytes, lines_orig, femur_left, femur_right, angles):
    file_size = len(image_bytes)
    rows, region_id = [], 0
    pts = []
    for (lx,ly),(rx,ry) in lines_orig:
        pts += [("pred_left", lx, ly), ("pred_right", rx, ry)]
    point_regions_count = len(pts) + 2
    for k,(tag,x,y) in enumerate(pts):
        rows.append(make_via_row(
            image_filename, file_size, region_id, x, y,
            name="point", attrs={"type":tag, "order":k},
            region_count=point_regions_count if region_id==0 else None
        ))
        region_id += 1
    for tag,(x,y) in [("femur_left", femur_left), ("femur_right", femur_right)]:
        rows.append(make_via_row(image_filename, file_size, region_id, x, y, name="point", attrs={"type":tag}))
        region_id += 1
    angle_payload = {
        "SS": _round_or_blank(angles.get("SS")),
        "PI": _round_or_blank(angles.get("PI")),
        "PT": _round_or_blank(angles.get("PT")),
        "L4sup_vs_S1": _round_or_blank(angles.get("L4sup_vs_S1_angle")),
        "L1sup_vs_S1": _round_or_blank(angles.get("L1sup_vs_S1_angle")),
    }
    rows.append(make_via_row(image_filename, file_size, file_attrs=angle_payload))
    df = pd.DataFrame(rows, columns=["filename","file_size","file_attributes","region_count","region_id","region_shape_attributes","region_attributes"])
    return df

# ---------------------------
# UI
# ---------------------------
st.sidebar.title("Settings")
FEMUR_CKPT  = st.sidebar.text_input("Femur model checkpoint path", "femur_1019.pth")
LUMBAR_CKPT = st.sidebar.text_input("Lumbar model checkpoint path", "lumbar_point.pth")
#bottom_mask_ratio = st.sidebar.slider("Bottom mask ratio (femur input)", 0.0, 0.6, 0.20, 0.01)
line_thresh = st.sidebar.slider("Line heatmap threshold", 0.10, 0.90, 0.50, 0.05)
which_line = st.sidebar.selectbox("Which endplate for SS/PI/PT", ["bottom","top","index"], index=0)
line_index = st.sidebar.number_input("If 'index', choose (top=0)", min_value=0, max_value=20, value=10, step=1)
st.sidebar.caption(f"Device: **{DEVICE}**")

st.title("🦴 Spine Angle Analyzer AI")
st.caption("Upload lateral lumbar X-ray images (JPG/PNG). The app predicts femur head points and lumbar endplates, computes SS/PI/PT, and lets you download an annotated image and a VIA-format CSV.")
# Keep results between reruns (e.g., when pressing download buttons)
if "results" not in st.session_state:
    st.session_state.results = []   # list of dicts, one per image

# === Sidebar preview width (both columns 동일 적용) ===
preview_w = st.sidebar.slider("Preview width (px)", 600, 1200, 900, 10)

uploaded = st.file_uploader("Upload JPG images", type=["jpg","jpeg","png"], accept_multiple_files=True)
run = st.button("Run inference", type="primary", use_container_width=True)

# ---------- Run & Save to session ----------
if run and uploaded:
    with st.spinner("Loading models..."):
        femur_model = load_femur_model(FEMUR_CKPT)
        lumbar_model = load_lumbar_point_model(LUMBAR_CKPT)

    results = []  # temp

    for up in uploaded:
        fname = up.name
        img_bytes = np.frombuffer(up.read(), dtype=np.uint8)
        gray = cv2.imdecode(img_bytes, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            st.warning(f"Failed to read {fname}")
            continue

        # ---- femur
        femur_left, femur_right = femur_infer_simple(femur_model, gray)

        # ---- lumbar (포인트 예측으로 변경)
        tens, meta = preprocess_letterbox_point(gray, size=LUMBAR_SIZE)
        with torch.no_grad():
            pred = lumbar_model(tens)[0]         # (22,256,256)
        pts22 = heat_argmax(pred)                # (22,2) in 256-space
        lines_256 = pair_to_lines(pts22)         # 11 lines (좌->우)
        lines_orig= map_lines_to_original(lines_256, meta)

        # choose line
        if which_line=="bottom":   L,R = lines_orig[-1]
        elif which_line=="top":    L,R = lines_orig[0]
        else:                      L,R = lines_orig[int(np.clip(line_index,0,len(lines_orig)-1))]

        angles = compute_SS_PI_PT(L, R, femur_left, femur_right, lines_orig=lines_orig)

        # overlay (PNG bytes)
        png_buf = draw_overlay(gray, L, R, femur_left, femur_right, angles, all_lines=lines_orig)
        annotated_bytes = png_buf.getvalue()

        # VIA CSV bytes
        df = build_via_dataframe(fname, img_bytes, lines_orig, femur_left, femur_right, angles)
        csv_bytes = df.to_csv(index=False, encoding="utf-8").encode("utf-8")

        # 원본 이미지를 그대로 표시하려면 배열/바이트 보관
        # (np array를 그냥 st.image에 넘겨도 됨)
        results.append({
            "name": fname,
            "gray": gray,                          # np.ndarray
            "overlay": annotated_bytes,            # bytes
            "csv": csv_bytes,                      # bytes
            "angles": angles,
            "femur_left": femur_left,
            "femur_right": femur_right
        })

    # 세션에 저장 → 이후 버튼 클릭으로 rerun되어도 유지
    st.session_state.results = results
    st.success("Inference finished.")

# ---------- Always render whatever is in session ----------
if st.session_state.results:
    # ZIP 묶기 (세션의 결과로 즉석 생성)
    import io, zipfile, os
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for r in st.session_state.results:
            stem, _ = os.path.splitext(r["name"])
            zf.writestr(f"{stem}_overlay.png", r["overlay"])
            zf.writestr(f"{stem}_labels.csv", r["csv"])
    zip_buf.seek(0)

    for i, r in enumerate(st.session_state.results):
        # 고정 너비 대신 컬럼 너비를 꽉 채우기
        col1, col2 = st.columns([1, 1], gap="large")  # 동일 폭
        with col1:
            st.image(r["gray"], caption=f"{r['name']} (original)", use_container_width=True)
            st.markdown(
                f"**Femur L/R (orig):** "
                f"{tuple(map(lambda v: round(v,1), r['femur_left']))} / "
                f"{tuple(map(lambda v: round(v,1), r['femur_right']))}"
            )
        with col2:
            st.image(r["overlay"], caption=f"Annotated — SS={r['angles']['SS']:.1f}°, "
                                        f"PI={r['angles']['PI']:.1f}°, "
                                        f"PT={r['angles']['PT']:.1f}°",
                    use_container_width=True)  # <= 포인트
            c1, c2 = st.columns(2)
            with c1:
                st.download_button("⬇️ Annotated PNG",
                                   data=r["overlay"],
                                   file_name=f"{os.path.splitext(r['name'])[0]}_overlay.png",
                                   mime="image/png",
                                   key=f"dl_img_{i}",
                                   use_container_width=True)
            with c2:
                st.download_button("⬇️ VIA CSV",
                                   data=r["csv"],
                                   file_name=f"{os.path.splitext(r['name'])[0]}_labels.csv",
                                   mime="text/csv",
                                   key=f"dl_csv_{i}",
                                   use_container_width=True)

    st.download_button("⬇️ Download ALL (ZIP)",
                       data=zip_buf.getvalue(),
                       file_name="spine_results.zip",
                       mime="application/zip",
                       key="dl_zip_all",
                       use_container_width=True)
elif run and not uploaded:
    st.warning("이미지를 먼저 업로드하세요.")