# pick_roi.py
import cv2, json, os

IMG = "/Users/lawrence/Desktop/sports analysis/data out/screenshot2.png"   # ←换成你的样例图
OUT_JSON = "/Users/lawrence/Desktop/sports analysis/YOLO_ByteTrack/roi_points.json"            # 结果文件
WIN = "Click ROI (clockwise). ENTER=save, BACKSPACE=undo, q=quit"

pts = []
img = cv2.imread(IMG); assert img is not None, "bad image path"
vis = img.copy()

def redraw():
    tmp = vis.copy()
    # 画已经点击的点与线
    for i,p in enumerate(pts):
        cv2.circle(tmp, p, 4, (0,0,255), -1)
        if i>0: cv2.line(tmp, pts[i-1], pts[i], (0,0,255), 2)
    # 闭合预览
    if len(pts) > 2: cv2.line(tmp, pts[-1], pts[0], (0,0,255), 2)
    cv2.imshow(WIN, tmp)

def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        pts.append((x,y)); redraw()

cv2.namedWindow(WIN, cv2.WINDOW_NORMAL); cv2.resizeWindow(WIN, 1280, 720)
cv2.setMouseCallback(WIN, on_mouse)
redraw()

while True:
    k = cv2.waitKey(50) & 0xFF
    if k == 13:  # ENTER 保存
        if len(pts) >= 3:
            with open(OUT_JSON, "w") as f:
                json.dump({"poly_points": pts}, f)
            print("saved:", os.path.abspath(OUT_JSON))
        else:
            print("need >=3 points")
    elif k == 8:  # BACKSPACE 撤销
        if pts: pts.pop(); redraw()
    elif k == ord('q'):
        break

cv2.destroyAllWindows()
