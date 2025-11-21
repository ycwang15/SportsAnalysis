
import os, glob, cv2, math, json
import numpy as np
from ultralytics import YOLO

# ---------- 配置 ----------
SRC = "/Users/lawrence/Desktop/sports analysis/data out/screenshot2.png"  # 单图或文件夹
OUT = "runs/detect/roi_detect"
MODEL = "yolo11l.pt"
CONF = 0.20
IOU_NMS = 0.80                 # 单窗内NMS阈值（与你那版保持一致）
IMGSZ_TILE = 1280              # 单块窗口送入模型的尺寸
TILE_W, TILE_H = 1280, 720     # 滑窗的宽高
OVERLAP = 0.5                  # 滑窗重叠比例（0.5=50% 重叠）
DRAW_THICK = 2

# ROI 相关
ROI_JSON = "roi_points.json"   # 由 pick_roi.py 产生 {"poly_points": [[x,y],...]}
KEEP_Y_START_FRAC = 0.35       # 兜底：仅保留下方 65%（上半看台屏蔽）
ROI_DILATE_PX = 6              # ROI 边界外扩，避免切边丢框
# --------------------------

os.makedirs(OUT, exist_ok=True)
model = YOLO(MODEL)

def list_imgs(p):
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".png")
    if os.path.isdir(p):
        files = []
        for e in exts:
            files += glob.glob(os.path.join(p, f"*{e}"))
        return sorted(files)
    return [p]

def gen_tiles(w, h, tw, th, overlap):
    sx = max(1, int(tw*(1-overlap)))
    sy = max(1, int(th*(1-overlap)))
    xs = list(range(0, max(1, w-tw+1), sx))
    ys = list(range(0, max(1, h-th+1), sy))
    if xs[-1] != w - tw: xs.append(w - tw)
    if ys[-1] != h - th: ys.append(h - th)
    return [(x,y,tw,th) for y in ys for x in xs]

def bbox_iou_xyxy(b1, B):
    x1 = np.maximum(b1[0], B[:,0]); y1 = np.maximum(b1[1], B[:,1])
    x2 = np.minimum(b1[2], B[:,2]); y2 = np.minimum(b1[3], B[:,3])
    inter = np.maximum(0, x2-x1) * np.maximum(0, y2-y1)
    a1 = (b1[2]-b1[0])*(b1[3]-b1[1]); a2 = (B[:,2]-B[:,0])*(B[:,3]-B[:,1])
    return inter / np.maximum(1e-6, a1 + a2 - inter)

def wbf(boxes, scores, iou_thr=0.55, skip_box_thr=0.0):
    boxes = np.array(boxes, float); scores = np.array(scores, float)
    order = np.argsort(scores)[::-1]
    used = np.zeros(len(order), dtype=bool)
    fused_boxes, fused_scores = [], []
    for i, idx in enumerate(order):
        if used[i] or scores[idx] < skip_box_thr: continue
        cluster = [idx]; used[i] = True
        for j in range(i+1, len(order)):
            if used[j]: continue
            if bbox_iou_xyxy(boxes[idx], boxes[order[j]][None,:])[0] >= iou_thr:
                cluster.append(order[j]); used[j] = True
        b = boxes[cluster]; s = scores[cluster]
        w = s / (s.sum() + 1e-6)
        fused = (b * w[:,None]).sum(axis=0)
        fused_boxes.append(fused.tolist()); fused_scores.append(float(s.mean()))
    return fused_boxes, fused_scores

def build_roi_mask(h, w):
    mask = np.zeros((h, w), np.uint8)
    # 下半部分矩形兜底
    y0 = int(h * KEEP_Y_START_FRAC)
    cv2.rectangle(mask, (0, y0), (w-1, h-1), 255, -1)
    # 多边形（如果有）
    if os.path.exists(ROI_JSON):
        try:
            pts = json.load(open(ROI_JSON))["poly_points"]
            poly = np.array(pts, np.int32)
            poly_mask = np.zeros_like(mask)
            cv2.fillPoly(poly_mask, [poly], 255)
            mask = cv2.bitwise_or(mask, poly_mask)
        except Exception as e:
            print("ROI_JSON parse error:", e)
    if ROI_DILATE_PX > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ROI_DILATE_PX, ROI_DILATE_PX))
        mask = cv2.dilate(mask, k, iterations=1)
    return mask

for p in list_imgs(SRC):
    img = cv2.imread(p)
    if img is None:
        print("skip invalid:", p); continue
    H, W = img.shape[:2]
    roi_mask_full = build_roi_mask(H, W)
    tiles = gen_tiles(W, H, TILE_W, TILE_H, OVERLAP)

    all_boxes, all_scores = [], []
    for (x,y,tw,th) in tiles:
        crop = img[y:y+th, x:x+tw]
        roi_tile = roi_mask_full[y:y+th, x:x+tw]

        # 把滑窗中非 ROI 的区域置黑后再送入模型（减少观众/看台误检）
        crop_masked = crop.copy()
        crop_masked[roi_tile == 0] = 0

        res = model.predict(
            source=crop_masked, imgsz=IMGSZ_TILE, conf=CONF,
            iou=IOU_NMS, classes=[0], verbose=False
        )[0]

        if res.boxes is None or len(res.boxes)==0: continue
        xyxy = res.boxes.xyxy.cpu().numpy()
        scrs = res.boxes.conf.cpu().numpy()

        # 先把小窗坐标映回原图
        xyxy[:,[0,2]] += x; xyxy[:,[1,3]] += y

        # 只保留“框中心在 ROI 内”的目标（再次过滤，安全）
        kept = []
        for box, sc in zip(xyxy, scrs):
            cx = int((box[0]+box[2])/2); cy = int((box[1]+box[3])/2)
            if 0 <= cx < W and 0 <= cy < H and roi_mask_full[cy, cx] > 0:
                kept.append((box, sc))
        if not kept: continue

        kb, ks = zip(*kept)
        all_boxes.extend([b.tolist() for b in kb])
        all_scores.extend(list(ks))

    if not all_boxes:
        print("no det:", p); continue

    # 跨窗融合（WBF）
    fused_boxes, fused_scores = wbf(all_boxes, all_scores, iou_thr=0.55, skip_box_thr=0.0)

    vis = img.copy()
    for (x1,y1,x2,y2), s in zip(fused_boxes, fused_scores):
        cv2.rectangle(vis, (int(x1),int(y1)), (int(x2),int(y2)), (255,0,0), DRAW_THICK)

    out = os.path.join(OUT, os.path.splitext(os.path.basename(p))[0] + "_tile_roi.jpg")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cv2.imwrite(out, vis)
    print("saved:", out)
