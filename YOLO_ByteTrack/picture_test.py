import os, glob, cv2, math
import numpy as np
from ultralytics import YOLO

# ---------- 配置 ----------
SRC = "/Users/lawrence/Desktop/sports analysis/data out/screenshot2.png"    
OUT = "runs/detect/tile_wbf"
MODEL = "yolo11l.pt"
CONF = 0.20
IOU_NMS = 0.90             # 单窗内NMS的阈值（更高以保留重叠目标）
IMGSZ_TILE = 1280          # 单块窗口送入模型的尺寸
TILE_W, TILE_H = 1280, 720 # 滑窗的宽高（按源图比例自己改）
OVERLAP = 0.5              # 滑窗重叠比例；0.5=50% 重叠
DRAW_THICK = 2
# -------------------------

os.makedirs(OUT, exist_ok=True)
model = YOLO(MODEL)

def list_imgs(p):
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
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
    # 确保右/下边缘覆盖
    if xs[-1] != w - tw: xs.append(w - tw)
    if ys[-1] != h - th: ys.append(h - th)
    return [(x,y,tw,th) for y in ys for x in xs]

def nms(boxes, scores, iou_thr=0.65):
    idxs = np.argsort(scores)[::-1]
    keep = []
    while len(idxs):
        i = idxs[0]
        keep.append(i)
        if len(idxs) == 1:
            break
        ious = bbox_iou_xyxy(boxes[i], boxes[idxs[1:]])
        idxs = idxs[1:][ious < iou_thr]
    return keep

def bbox_iou_xyxy(b1, B):
    x1 = np.maximum(b1[0], B[:,0]); y1 = np.maximum(b1[1], B[:,1])
    x2 = np.minimum(b1[2], B[:,2]); y2 = np.minimum(b1[3], B[:,3])
    inter = np.maximum(0, x2-x1) * np.maximum(0, y2-y1)
    a1 = (b1[2]-b1[0])*(b1[3]-b1[1]); a2 = (B[:,2]-B[:,0])*(B[:,3]-B[:,1])
    return inter / np.maximum(1e-6, a1 + a2 - inter)

def wbf(boxes, scores, iou_thr=0.55, skip_box_thr=0.0):
    # 简化版 WBF：把 IoU 高于阈值的框聚成簇，按分数加权平均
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

for p in list_imgs(SRC):
    img = cv2.imread(p)
    if img is None:
        print("skip invalid:", p); continue
    H, W = img.shape[:2]
    tiles = gen_tiles(W, H, TILE_W, TILE_H, OVERLAP)

    all_boxes, all_scores = [], []
    for (x,y,tw,th) in tiles:
        crop = img[y:y+th, x:x+tw]
        res = model.predict(source=crop, imgsz=IMGSZ_TILE, conf=CONF,
                            iou=IOU_NMS, classes=[0], verbose=False)[0]
        if res.boxes is None or len(res.boxes)==0: continue
        xyxy = res.boxes.xyxy.cpu().numpy()
        scrs = res.boxes.conf.cpu().numpy()
        # 映回原图坐标
        xyxy[:,[0,2]] += x; xyxy[:,[1,3]] += y
        all_boxes.extend(xyxy.tolist()); all_scores.extend(scrs.tolist())

    if not all_boxes:
        print("no det:", p); continue

    # 跨窗融合（WBF：保留相邻重复框的多个目标，不易被压掉）
    fused_boxes, fused_scores = wbf(all_boxes, all_scores, iou_thr=0.55, skip_box_thr=0.0)

    vis = img.copy()
    for (x1,y1,x2,y2), s in zip(fused_boxes, fused_scores):
        cv2.rectangle(vis, (int(x1),int(y1)), (int(x2),int(y2)), (255,0,0), DRAW_THICK)
    out = os.path.join(OUT, os.path.splitext(os.path.basename(p))[0] + "_tile.jpg")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cv2.imwrite(out, vis)
    print("saved:", out)
