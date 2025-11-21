# track_tile_wbf_roi.py
import os, json, cv2, numpy as np
from ultralytics import YOLO
import supervision as sv

# ============ 配置（保持与你的检测参数一致） ============
VIDEO_IN  = "/Users/lawrence/Desktop/sports analysis/data out/game.mp4"  # ← 输入 mp4
VIDEO_OUT = "/Users/lawrence/Desktop/sports analysis/runs/track/out.mp4" # ← 输出 mp4
MODEL     = "yolo11l.pt"
CONF      = 0.20
IOU_NMS   = 0.80                           # 单窗内 NMS 阈值
IMGSZ_TILE = 1280                          # 单窗送入模型的尺寸
TILE_W, TILE_H = 1280, 720                 # 滑窗宽高
OVERLAP   = 0.5                            # 滑窗重叠
DRAW_THICK = 2

# ROI
ROI_JSON  = "/YOLO_ByteTrack/roi_points.json"              # 交互式选点保存的多边形
KEEP_Y_START_FRAC = 0.35                   # 下方保留 65% 兜底
ROI_DILATE_PX = 6

# ByteTrack 参数（与检测参数独立）
BYTE_TRACK_CONF     = 0.10                 # 低分阈值（追踪接入）
BYTE_TRACK_IOU      = 0.30                 # 匹配 IOU 阈值
TRACK_BUFFER        = 30                   # 遮挡缓冲帧
# ==========================================================

print(f"[info] ultralytics=ultralytics | supervision={sv.__version__}")

os.makedirs(os.path.dirname(VIDEO_OUT), exist_ok=True)
model = YOLO(MODEL)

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
    # 简化版 WBF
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
    return np.array(fused_boxes, float), np.array(fused_scores, float)

def build_roi_mask(h, w):
    mask = np.zeros((h, w), np.uint8)
    y0 = int(h * KEEP_Y_START_FRAC)
    cv2.rectangle(mask, (0, y0), (w-1, h-1), 255, -1)
    if os.path.exists(ROI_JSON):
        try:
            pts = json.load(open(ROI_JSON))["poly_points"]
            poly = np.array(pts, np.int32)
            poly_mask = np.zeros_like(mask)
            cv2.fillPoly(poly_mask, [poly], 255)
            mask = cv2.bitwise_or(mask, poly_mask)
        except Exception as e:
            print("[warn] ROI_JSON parse error:", e)
    if ROI_DILATE_PX > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ROI_DILATE_PX, ROI_DILATE_PX))
        mask = cv2.dilate(mask, k, iterations=1)
    return mask

def detect_one_frame(img, roi_mask_full):
    H, W = img.shape[:2]
    tiles = gen_tiles(W, H, TILE_W, TILE_H, OVERLAP)
    all_boxes, all_scores = [], []
    for (x,y,tw,th) in tiles:
        crop = img[y:y+th, x:x+tw]
        roi_tile = roi_mask_full[y:y+th, x:x+tw]
        crop_masked = crop.copy()
        crop_masked[roi_tile == 0] = 0

        res = model.predict(
            source=crop_masked, imgsz=IMGSZ_TILE, conf=CONF,
            iou=IOU_NMS, classes=[0], verbose=False
        )[0]

        if res.boxes is None or len(res.boxes)==0:
            continue
        xyxy = res.boxes.xyxy.cpu().numpy()
        scrs = res.boxes.conf.cpu().numpy()
        xyxy[:,[0,2]] += x; xyxy[:,[1,3]] += y

        for box, sc in zip(xyxy, scrs):
            cx = int((box[0]+box[2])/2); cy = int((box[1]+box[3])/2)
            if 0 <= cx < W and 0 <= cy < H and roi_mask_full[cy, cx] > 0:
                all_boxes.append(box.tolist()); all_scores.append(float(sc))

    if not all_boxes:
        return np.empty((0,4), float), np.empty((0,), float)

    fused_boxes, fused_scores = wbf(all_boxes, all_scores, iou_thr=0.55, skip_box_thr=0.0)
    return fused_boxes, fused_scores

def create_tracker(FPS):
    # 1) 短名字
    try:
        return sv.ByteTrack(
            track_thresh=BYTE_TRACK_CONF,
            match_thresh=BYTE_TRACK_IOU,
            track_buffer=TRACK_BUFFER,
            frame_rate=FPS
        )
    except TypeError:
        pass
    # 2) 全写名字
    try:
        return sv.ByteTrack(
            track_threshold=BYTE_TRACK_CONF,
            match_threshold=BYTE_TRACK_IOU,
            track_buffer=TRACK_BUFFER,
            frame_rate=FPS
        )
    except TypeError:
        pass
    # 3) 兜底
    tr = sv.ByteTrack()
    for k,v in {
        "track_thresh": BYTE_TRACK_CONF, "track_threshold": BYTE_TRACK_CONF,
        "match_thresh": BYTE_TRACK_IOU, "match_threshold": BYTE_TRACK_IOU,
        "track_buffer": TRACK_BUFFER, "frame_rate": FPS
    }.items():
        if hasattr(tr, k): setattr(tr, k, v)
    return tr

def detections_empty_fallback():
    try:
        return sv.Detections.empty()
    except AttributeError:
        return sv.Detections(
            xyxy=np.empty((0,4), float),
            confidence=np.empty((0,), float),
            class_id=np.empty((0,), int)
        )

def draw_ids_on_tracks(scene, tracks, color=(255, 0, 0), thickness=1, text_scale=0.5):
    """
    在 BoxAnnotator 画好框之后，手动把 'ID x' 写上去。
    兼容 supervision 0.26.1（不使用 labels 参数）。
    """
    if len(tracks) == 0:
        return scene
    for box, tid in zip(tracks.xyxy, getattr(tracks, "tracker_id", [])):
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.putText(scene, f"ID {int(tid)}", (x1, max(0, y1-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, text_scale, color, thickness, cv2.LINE_AA)
    return scene

def main():
    cap = cv2.VideoCapture(VIDEO_IN)
    assert cap.isOpened(), f"cannot open {VIDEO_IN}"
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    FPS = cap.get(cv2.CAP_PROP_FPS) or 30.0

    roi_mask_full = build_roi_mask(H, W)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(VIDEO_OUT, fourcc, FPS, (W, H))

    tracker = create_tracker(FPS)
    # 0.26.1：BoxAnnotator 只传 thickness
    box_annotator = sv.BoxAnnotator(thickness=DRAW_THICK)

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_idx += 1

        boxes, scores = detect_one_frame(frame, roi_mask_full)

        if len(boxes):
            dets = sv.Detections(
                xyxy=boxes,
                confidence=scores,
                class_id=np.zeros(len(boxes), dtype=int)
            )
        else:
            dets = detections_empty_fallback()

        tracks = tracker.update_with_detections(dets)

        # 先画框
        annotated = box_annotator.annotate(scene=frame.copy(), detections=tracks)
        # 再把 ID 文字贴上去（兼容 0.26.1，无 labels 参数）
        annotated = draw_ids_on_tracks(annotated, tracks, color=(255,0,0), thickness=1, text_scale=0.5)

        writer.write(annotated)
        if frame_idx % 30 == 0:
            print(f"[info] processed frame {frame_idx}")

    cap.release()
    writer.release()
    print("[done] saved:", os.path.abspath(VIDEO_OUT))

if __name__ == "__main__":
    main()
