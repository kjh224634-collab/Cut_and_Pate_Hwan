"""
OK→NG Cut‑and‑Paste (Bolt→Hole) – Python UI Tool
-------------------------------------------------
A small, self‑contained Python app for pixel‑level, polygon‑guided patch replacement:
- Load an OK image (bolt installed) and an NG image (hole visible).
- Draw a polygon on the OK image where the bolt should be removed (target region).
- Draw a polygon on the NG image around the hole patch (source region).
- Compose: paste the NG hole patch onto the OK image at the target region.
- Options: Poisson seamless clone (cv2.seamlessClone) or simple alpha blend with feather.
- Manual offset (dx, dy) and scale slider to fine‑tune placement.
- Save the composed image.

Dependencies
------------
Python 3.8+
Pillow, OpenCV, numpy

Install:
    pip install pillow opencv-python numpy

Run:
    python ok_ng_cutpaste.py

Hotkeys
-------
- Left click: add polygon vertex
- Right click: undo last point
- ENTER: close polygon
- BACKSPACE: clear polygon

Notes
-----
- Images should be roughly aligned (same view). Use dx/dy/scale to fine‑tune.
- For best borders, try Seamless Clone; if artifacts, switch to Alpha Blend and adjust feather.
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import numpy as np
import cv2

# ------------------------- Utility helpers -------------------------

def pil_to_cv(im: Image.Image):
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)

def cv_to_pil(im: np.ndarray):
    return Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))

def polygon_to_mask(h, w, polygon_pts):
    mask = np.zeros((h, w), dtype=np.uint8)
    if len(polygon_pts) >= 3:
        pts = np.array(polygon_pts, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
    return mask

def bbox_from_polygon(poly):
    pts = np.array(poly, dtype=np.int32)
    x, y, w, h = cv2.boundingRect(pts)
    return x, y, w, h

# Simple alpha blend with feather (mask in [0,255])
def alpha_blend(dst, src, mask, x, y, feather=5):
    h, w = dst.shape[:2]
    sh, sw = src.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + sw), min(h, y + sh)
    if x1 <= x0 or y1 <= y0:
        return dst.copy()
    dst_roi = dst[y0:y1, x0:x1]
    sx0, sy0 = x0 - x, y0 - y
    sx1, sy1 = sx0 + (x1 - x0), sy0 + (y1 - y0)
    src_roi = src[sy0:sy1, sx0:sx1]
    msk_roi = mask[sy0:sy1, sx0:sx1]
    if feather > 0:
        k = int(max(1, 2 * (feather // 2) + 1))
        msk_roi = cv2.GaussianBlur(msk_roi, (k, k), 0)
    m = (msk_roi.astype(np.float32) / 255.0)[..., None]
    out = (src_roi.astype(np.float32) * m + dst_roi.astype(np.float32) * (1 - m)).astype(np.uint8)
    result = dst.copy()
    result[y0:y1, x0:x1] = out
    return result

# Poisson seamless clone

def poisson_clone(dst, src, mask, center_xy):
    try:
        blended = cv2.seamlessClone(src, dst, mask, center_xy, cv2.MIXED_CLONE)
        return blended
    except cv2.error as e:
        print("[seamlessClone] Error:", e)
        return dst.copy()

# ------------------------- Canvas widget -------------------------

class ImagePolygonCanvas(tk.Frame):
    def __init__(self, master, title):
        super().__init__(master)
        self.title = title
        self.image_path = None
        self.im_pil = None
        self.im_disp = None  # resized for canvas
        self.scale = 1.0
        self.offset = (0, 0)
        self.points = []  # polygon points in display coords
        self.closed = False

        self.header = ttk.Label(self, text=title, font=("Segoe UI", 11, "bold"))
        self.header.pack(anchor="w", padx=8, pady=4)

        self.canvas = tk.Canvas(self, bg="#222", width=640, height=480, highlightthickness=1, highlightbackground="#555")
        self.canvas.pack(fill="both", expand=True)

        btns = tk.Frame(self)
        btns.pack(fill="x", pady=6)
        ttk.Button(btns, text="Open Image", command=self.open_image).pack(side="left", padx=4)
        ttk.Button(btns, text="Undo", command=self.undo_point).pack(side="left", padx=4)
        ttk.Button(btns, text="Clear", command=self.clear_polygon).pack(side="left", padx=4)
        ttk.Button(btns, text="Close Polygon (ENTER)", command=self.close_polygon).pack(side="left", padx=4)

        self.canvas.bind("<Button-1>", self.on_left_click)
        self.canvas.bind("<Button-3>", self.on_right_click)
        self.canvas.bind("<Configure>", self.on_resize)
        self.canvas.bind("<Return>", lambda e: self.close_polygon())
        self.canvas.bind("<BackSpace>", lambda e: self.clear_polygon())

    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff")])
        if not path:
            return
        self.image_path = path
        self.im_pil = Image.open(path).convert("RGB")
        self.fit_to_canvas()
        self.points.clear()
        self.closed = False
        self.redraw()

    def fit_to_canvas(self):
        if self.im_pil is None:
            return
        cw = self.canvas.winfo_width() or 640
        ch = self.canvas.winfo_height() or 480
        iw, ih = self.im_pil.size
        scale = min(cw / iw, ch / ih)
        scale = min(scale, 1.0)
        self.scale = scale
        nw, nh = int(iw * scale), int(ih * scale)
        self.im_disp = self.im_pil.resize((nw, nh), Image.LANCZOS)
        self.offset = ((cw - nw) // 2, (ch - nh) // 2)

    def on_resize(self, event):
        if self.im_pil is None:
            return
        self.fit_to_canvas()
        self.redraw()

    def display_to_image_coords(self, x, y):
        ox, oy = self.offset
        ix = int((x - ox) / self.scale)
        iy = int((y - oy) / self.scale)
        return ix, iy

    def image_to_display_coords(self, x, y):
        ox, oy = self.offset
        dx = int(x * self.scale + ox)
        dy = int(y * self.scale + oy)
        return dx, dy

    def on_left_click(self, event):
        if self.im_pil is None:
            return
        if self.closed:
            return
        self.points.append((event.x, event.y))
        self.redraw()

    def on_right_click(self, event):
        self.undo_point()

    def undo_point(self):
        if self.points:
            self.points.pop()
            self.closed = False
            self.redraw()

    def clear_polygon(self):
        self.points.clear()
        self.closed = False
        self.redraw()

    def close_polygon(self):
        if len(self.points) >= 3:
            self.closed = True
            self.redraw()

    def get_polygon_image_coords(self):
        if self.im_pil is None or len(self.points) < 3:
            return []
        # map display points -> image coords
        poly_img = [self.display_to_image_coords(x, y) for (x, y) in self.points]
        return poly_img

    def redraw(self):
        self.canvas.delete("all")
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        # draw background image
        if self.im_disp is not None:
            self.tkimg = ImageTk.PhotoImage(self.im_disp)
            ox, oy = self.offset
            self.canvas.create_image(ox, oy, image=self.tkimg, anchor="nw")
        # draw polygon
        if self.points:
            # lines
            for i in range(1, len(self.points)):
                self.canvas.create_line(*self.points[i-1], *self.points[i], fill="#00eaff", width=2)
            # closing edge
            if self.closed:
                self.canvas.create_line(*self.points[-1], *self.points[0], fill="#00eaff", width=2)
            # vertices
            for (x, y) in self.points:
                self.canvas.create_oval(x-3, y-3, x+3, y+3, outline="#00eaff", fill="#00eaff")
        # title overlay
        self.canvas.create_text(8, ch-8, text=f"{self.title}  |  Left: add  Right: undo  ENTER: close  BKSP: clear",
                                anchor="sw", fill="#ddd", font=("Segoe UI", 9))

# ------------------------- Main App -------------------------

class CutPasteApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("OK→NG Cut-and-Paste (Bolt→Hole)")
        self.geometry("1200x750")

        self.notebook = ttk.Notebook(self)
        self.ok_view = ImagePolygonCanvas(self.notebook, "OK Image – target region (bolt area)")
        self.ng_view = ImagePolygonCanvas(self.notebook, "NG Image – source patch (hole area)")
        self.notebook.add(self.ok_view, text="OK Image")
        self.notebook.add(self.ng_view, text="NG Image")
        self.notebook.pack(fill="both", expand=True)

        # Controls
        ctrl = ttk.Frame(self)
        ctrl.pack(fill="x", padx=8, pady=6)

        # Placement
        ttk.Label(ctrl, text="dx:").pack(side="left")
        self.dx = tk.IntVar(value=0)
        tk.Scale(ctrl, from_=-200, to=200, orient="horizontal", variable=self.dx, length=200, command=lambda e: self.update_preview()).pack(side="left", padx=(0,12))

        ttk.Label(ctrl, text="dy:").pack(side="left")
        self.dy = tk.IntVar(value=0)
        tk.Scale(ctrl, from_=-200, to=200, orient="horizontal", variable=self.dy, length=200, command=lambda e: self.update_preview()).pack(side="left", padx=(0,12))

        ttk.Label(ctrl, text="scale:").pack(side="left")
        self.scale_factor = tk.DoubleVar(value=1.0)
        tk.Scale(ctrl, from_=0.5, to=1.5, resolution=0.01, orient="horizontal", variable=self.scale_factor, length=200, command=lambda e: self.update_preview()).pack(side="left", padx=(0,12))

        self.use_seamless = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl, text="Seamless Clone (Poisson)", variable=self.use_seamless, command=self.update_preview).pack(side="left", padx=8)

        ttk.Label(ctrl, text="Feather(px)").pack(side="left")
        self.feather = tk.IntVar(value=6)
        tk.Scale(ctrl, from_=0, to=25, orient="horizontal", variable=self.feather, length=160, command=lambda e: self.update_preview()).pack(side="left", padx=(0,12))

        ttk.Button(ctrl, text="Compose / Preview", command=self.compose).pack(side="left", padx=6)
        ttk.Button(ctrl, text="Save Result", command=self.save_result).pack(side="left", padx=6)

        # Preview area
        self.preview_panel = tk.Label(self, bd=1, relief="sunken")
        self.preview_panel.pack(fill="both", expand=False, padx=8, pady=8)

        self.result_cv = None

    def get_ok_ng_images(self):
        if self.ok_view.im_pil is None or self.ng_view.im_pil is None:
            messagebox.showwarning("Images missing", "Please open both OK and NG images.")
            return None, None
        return pil_to_cv(self.ok_view.im_pil), pil_to_cv(self.ng_view.im_pil)

    def compose(self):
        ok_cv, ng_cv = self.get_ok_ng_images()
        if ok_cv is None:
            return
        ok_poly = self.ok_view.get_polygon_image_coords()
        ng_poly = self.ng_view.get_polygon_image_coords()
        if len(ok_poly) < 3 or len(ng_poly) < 3:
            messagebox.showwarning("Polygon missing", "Please draw and close polygons on both images.")
            return

        # Build masks in image coords
        H, W = ok_cv.shape[:2]
        ok_mask = polygon_to_mask(H, W, ok_poly)
        Hn, Wn = ng_cv.shape[:2]
        ng_mask_full = polygon_to_mask(Hn, Wn, ng_poly)

        # Crop source patch from NG
        xg, yg, wg, hg = bbox_from_polygon(ng_poly)
        src_patch = ng_cv[yg:yg+hg, xg:xg+wg].copy()
        src_mask = ng_mask_full[yg:yg+hg, xg:xg+wg].copy()

        # Resize source to target bbox
        xt, yt, wt, ht = bbox_from_polygon(ok_poly)
        scale = self.scale_factor.get()
        tw, th = max(1, int(wt * scale)), max(1, int(ht * scale))
        src_resized = cv2.resize(src_patch, (tw, th), interpolation=cv2.INTER_CUBIC)
        mask_resized = cv2.resize(src_mask, (tw, th), interpolation=cv2.INTER_NEAREST)

        # Placement position (top-left) with offsets
        dx, dy = int(self.dx.get()), int(self.dy.get())
        place_x = xt + dx + (wt - tw)//2
        place_y = yt + dy + (ht - th)//2

        # Compose
        dst = ok_cv.copy()
        if self.use_seamless.get():
            # Prepare for seamlessClone needs 3-ch mask and center point
            # Build a full-size src canvas at placement for better blending
            # Instead, use seamlessClone with patch sized src and mask, supply center
            center = (int(place_x + tw/2), int(place_y + th/2))
            # seamlessClone requires mask 3-ch or 1-ch 8bit – it takes 1-ch
            try:
                dst = poisson_clone(dst, src_resized, mask_resized, center)
            except Exception as e:
                print("Seamless clone failed, fallback to alpha blend:", e)
                dst = alpha_blend(dst, src_resized, mask_resized, place_x, place_y, feather=self.feather.get())
        else:
            dst = alpha_blend(dst, src_resized, mask_resized, place_x, place_y, feather=self.feather.get())

        # Optionally, mask out the OK bolt region before composite to avoid bleed
        # (uncomment below to erase OK region to background before paste)
        # bg = dst.copy()
        # bg[ok_mask > 0] = 0
        # dst = alpha_blend(bg, dst, ok_mask, 0, 0, feather=0)

        self.result_cv = dst
        self.update_preview()

    def update_preview(self):
        if self.result_cv is None and self.ok_view.im_pil is not None:
            # Show OK as placeholder
            img = self.ok_view.im_pil
        elif self.result_cv is None:
            return
        else:
            img = cv_to_pil(self.result_cv)
        # Fit preview
        pw, ph = self.preview_panel.winfo_width() or 1000, 300
        iw, ih = img.size
        scale = min(pw/iw, ph/ih)
        scale = min(scale, 1.0)
        disp = img.resize((int(iw*scale), int(ih*scale)), Image.LANCZOS)
        self.prev_tk = ImageTk.PhotoImage(disp)
        self.preview_panel.configure(image=self.prev_tk)

    def save_result(self):
        if self.result_cv is None:
            messagebox.showinfo("No result", "Please compose first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG","*.png"),("JPEG","*.jpg;*.jpeg"),("BMP","*.bmp")])
        if not path:
            return
        cv2.imwrite(path, self.result_cv)
        messagebox.showinfo("Saved", f"Saved to: {path}")

if __name__ == "__main__":
    app = CutPasteApp()
    app.mainloop()
