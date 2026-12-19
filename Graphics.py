"""ЛР 7. Изменение размеров изображения с применением алгоритмов улучшения качества.
Мой вариант: сравнение методов ближайшего соседа и бикубического сглаживания.

Интерфейс: все элементы управления — в узкой полоске сверху, 
ниже только два результата («Ближайший сосед» и «Бикубическое сглаживание»).
Оригинал не выводится, сохранения нет.
«Сбросить к оригиналу» возвращает стандартный масштаб ×1.00 и центр изображения.

Как смотреть: изображения показываются в натуральную величину пикселей результата
(видимый фрагмент). Перетаскивание мышью — обзор, колесо — масштаб (значение
показывается у слайдера и в строке статуса).

Все алгоритмы написаны вручную (numpy — контейнер массивов, cv2 — только чтение).
"""
import os
import shutil
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2                    # только imread / resize при загрузке
import numpy as np            # массивы изображений

MAX_SIDE = 1280               # макс. сторона исходника после загрузки
SCALE_MIN, SCALE_MAX = 0.25, 8.0
BG, CARD, ACCENT, TEXT, MUTED = "#eef1f5", "#ffffff", "#3b6ea5", "#22303c", "#6b7a88"


# ================================================================ ЗАГРУЗКА / ФОРМАТ
def load_image(path):
    """Читает файл в float32 (H, W, 3), каналы RGB:
    cv2.imread, а при кириллице в пути — копия во временный файл."""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:                       # путь с кириллицей на Windows
        ext = os.path.splitext(path)[1]
        fd, tmp = tempfile.mkstemp(suffix=ext)
        os.close(fd)
        try:
            shutil.copyfile(path, tmp)
            bgr = cv2.imread(tmp, cv2.IMREAD_COLOR)
        finally:
            os.remove(tmp)
    if bgr is None:
        raise ValueError("Не удалось декодировать изображение")
    h, w = bgr.shape[:2]
    scale = min(1.0, MAX_SIDE / max(h, w))
    if scale < 1.0:
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)),
                         interpolation=cv2.INTER_AREA)
    return bgr[:, :, ::-1].astype(np.float32)      # BGR -> RGB


def to_photo(arr):
    """Массив -> tk.PhotoImage через PPM (P6), без PIL
    Бикубика может выходить за 0..255, поэтому здесь округляем и обрезаем"""
    u8 = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    h, w = u8.shape[:2]
    header = b"P6 %d %d 255\n" % (w, h)
    return tk.PhotoImage(data=header + np.ascontiguousarray(u8).tobytes(), format="PPM")


# ================================================================ АЛГОРИТМЫ МАСШТАБИРОВАНИЯ
def sample_nearest(a, xs, ys):
    """Ближайший сосед: берётся цвет ближайшего пиксела исходника
    I'(x', y') = I(round(x'/s), round(y'/s))"""
    h, w = a.shape[:2]

    # Округляем дробные X-координаты и Y-координаты до ближайшего целого, 
    # переводим в целые числа и обрезаем по границам исходника
    ix = np.clip(np.floor(xs + 0.5).astype(int), 0, w - 1)
    iy = np.clip(np.floor(ys + 0.5).astype(int), 0, h - 1)
    # Собираем итоговую двумерную матрицу пикселей через индексацию NumPy 
    # Выражение iy[:, None] превращает список строк в вертикальный столбец
    # ix[None, :] — в горизонтальную строку
    # На их пересечении формируется сетка нужного фрагмента, куда подставляются RGB-цвета из массива a
    return a[iy[:, None], ix[None, :]]


def sample_bicubic(a, xs, ys):
    """Бикубическая интерполяция по 16 соседним узлам (окно 4x4)"""
    h, w = a.shape[:2]

    # Отбрасываем дробную часть, находя координаты опорного верхнего левого пикселя ячейки 
    x_base = np.floor(xs).astype(np.int32)
    y_base = np.floor(ys).astype(np.int32)

    # Относительные координаты внутри ячейки [0, 1)
    dx = (xs - x_base).astype(np.float32)[None, :]   # (1, nx)
    dy = (ys - y_base).astype(np.float32)[:, None]   # (ny, 1)

    # Превращаем массивы базовых индексов в строку и столбец для удобной индексации
    xb = x_base[None, :]
    yb = y_base[:, None]

    # Находим индексы 4 столбцов и 4 строк вокруг искомой точки, обрезая их по границам исходника
    xm1 = np.clip(xb - 1, 0, w - 1)     # x - 1
    x0 = np.clip(xb, 0, w - 1)          # x
    x1 = np.clip(xb + 1, 0, w - 1)      # x + 1
    x2 = np.clip(xb + 2, 0, w - 1)      # x + 2

    ym1 = np.clip(yb - 1, 0, h - 1)     # y - 1
    y0 = np.clip(yb, 0, h - 1)          # y
    y1 = np.clip(yb + 1, 0, h - 1)      # y + 1
    y2 = np.clip(yb + 2, 0, h - 1)      # y + 2

    # Значения функции f(y, x) в 16 узлах
    # Извлекаем из исходного изображения значения RGB-цветов в 16 соседних пикселях, которые будут участвовать в интерполяции
    f_00 = a[y0, x0]        # f(0, 0)
    f_01 = a[y0, x1]        # f(0, 1)
    f_10 = a[y1, x0]        # f(1, 0)
    f_11 = a[y1, x1]        # f(1, 1)
    f_0n1 = a[y0, xm1]      # f(0, -1)
    f_n10 = a[ym1, x0]      # f(-1, 0)
    f_1n1 = a[y1, xm1]      # f(1, -1)
    f_n11 = a[ym1, x1]      # f(-1, 1)
    f_02 = a[y0, x2]        # f(0, 2)
    f_20 = a[y2, x0]        # f(2, 0)
    f_n1m1 = a[ym1, xm1]    # f(-1, -1)
    f_12 = a[y1, x2]        # f(1, 2)
    f_21 = a[y2, x1]        # f(2, 1)
    f_m12 = a[ym1, x2]      # f(-1, 2)
    f_2n1 = a[y2, xm1]      # f(2, -1)
    f_22 = a[y2, x2]        # f(2, 2)

    # 16 весов: произведения кубических полиномов от dx и dy
    b1 = 0.25 * (dx - 1.0) * (dx - 2.0) * (dx + 1.0) * (dy - 1.0) * (dy - 2.0) * (dy + 1.0)
    b2 = -0.25 * dx * (dx + 1.0) * (dx - 2.0) * (dy - 1.0) * (dy - 2.0) * (dy + 1.0)
    b3 = -0.25 * dy * (dx - 1.0) * (dx - 2.0) * (dx + 1.0) * (dy + 1.0) * (dy - 2.0)
    b4 = 0.25 * dx * dy * (dx + 1.0) * (dx - 2.0) * (dy + 1.0) * (dy - 2.0)
    b5 = -(1.0 / 12.0) * dx * (dx - 1.0) * (dx - 2.0) * (dy - 1.0) * (dy - 2.0) * (dy + 1.0)
    b6 = -(1.0 / 12.0) * dy * (dx - 1.0) * (dx - 2.0) * (dx + 1.0) * (dy - 1.0) * (dy - 2.0)
    b7 = (1.0 / 12.0) * dx * dy * (dx - 1.0) * (dx - 2.0) * (dy + 1.0) * (dy - 2.0)
    b8 = (1.0 / 12.0) * dx * dy * (dx + 1.0) * (dx - 2.0) * (dy - 1.0) * (dy - 2.0)
    b9 = (1.0 / 12.0) * dx * (dx - 1.0) * (dx + 1.0) * (dy - 1.0) * (dy - 2.0) * (dy + 1.0)
    b10 = (1.0 / 12.0) * dy * (dx - 1.0) * (dx - 2.0) * (dx + 1.0) * (dy - 1.0) * (dy + 1.0)
    b11 = (1.0 / 36.0) * dx * dy * (dx - 1.0) * (dx - 2.0) * (dy - 1.0) * (dy - 2.0)
    b12 = -(1.0 / 12.0) * dx * dy * (dx - 1.0) * (dx + 1.0) * (dy + 1.0) * (dy - 2.0)
    b13 = -(1.0 / 12.0) * dx * dy * (dx + 1.0) * (dx - 2.0) * (dy - 1.0) * (dy + 1.0)
    b14 = -(1.0 / 36.0) * dx * dy * (dx - 1.0) * (dx + 1.0) * (dy - 1.0) * (dy - 2.0)
    b15 = -(1.0 / 36.0) * dx * dy * (dx - 1.0) * (dx - 2.0) * (dy - 1.0) * (dy + 1.0)
    b16 = (1.0 / 36.0) * dx * dy * (dx - 1.0) * (dx + 1.0) * (dy - 1.0) * (dy + 1.0)

    # взвешенная сумма 16 узлов 
    out = (
        b1[:, :, None] * f_00
        + b2[:, :, None] * f_01
        + b3[:, :, None] * f_10
        + b4[:, :, None] * f_11
        + b5[:, :, None] * f_0n1
        + b6[:, :, None] * f_n10
        + b7[:, :, None] * f_1n1
        + b8[:, :, None] * f_n11
        + b9[:, :, None] * f_02
        + b10[:, :, None] * f_20
        + b11[:, :, None] * f_n1m1
        + b12[:, :, None] * f_12
        + b13[:, :, None] * f_21
        + b14[:, :, None] * f_m12
        + b15[:, :, None] * f_2n1
        + b16[:, :, None] * f_22
    )
    return out



# ================================================================ ПРИЛОЖЕНИЕ
class Application:
    """Сверху — узкая полоска со всеми элементами управления, ниже — два
    результата в пикселях результата (1:1). Обзор перетаскиванием,
    масштаб колесом / слайдером / спинбоксом / быстрыми кнопками."""

    def __init__(self, root):
        self.root = root
        root.title("ЛР 7 — Масштабирование: ближайший сосед и бикубическое сглаживание")
        root.geometry("1400x860")
        root.minsize(1024, 680)
        root.configure(bg=BG)
        self.img = None           # исходник (не показывается, только используется)
        self.file_name = ""
        self.cx = self.cy = 0.0   # центр обзора в координатах ИСХОДНИКА
        self._scale = None         # масштаб последнего рендера
        self._photos = {}         # ссылки на PhotoImage, иначе Tk их удалит
        self._drag = None
        self._render_job = None
        self.scale_var = tk.DoubleVar(value=1.0)
        self._style()
        self._build()
        self.scale_var.trace_add("write", self._on_scale_change)
        root.bind_all("<Control-KeyPress>", self._on_ctrl_keypress)
        root.bind_all("<MouseWheel>", self._route_wheel)
        root.bind_all("<Button-4>", self._route_wheel)   # Linux
        root.bind_all("<Button-5>", self._route_wheel)
        self._render()

    def _on_ctrl_keypress(self, event):
        if event.keycode in (79, 32):   # O: Windows VK=79, X11 keycode=32
            self.open_image()
            return "break"

    def _route_wheel(self, event):
        """Колесо мыши над результатами — масштаб."""
        w = self.root.winfo_containing(event.x_root, event.y_root)
        if w not in (self.cv_n, self.cv_b):
            return None
        if event.num == 4 or event.delta > 0:
            self._zoom(1.1)
        elif event.num == 5 or event.delta < 0:
            self._zoom(1 / 1.1)
        return "break"

    # ---------- оформление ----------
    def _style(self):
        s = ttk.Style()
        s.theme_use("clam")
        s.configure(".", background=BG, foreground=TEXT, font=("Segoe UI", 9))
        s.configure("Toolbar.TFrame", background=CARD, relief="solid", borderwidth=1)
        s.configure("TLabel", background=CARD, foreground=TEXT)
        s.configure("Status.TLabel", background=BG, foreground=MUTED)
        s.configure("Value.TLabel", background=CARD, foreground=ACCENT,
                    font=("Segoe UI", 11, "bold"))
        s.configure("TLabelframe", background=CARD, relief="solid", borderwidth=1)
        s.configure("TLabelframe.Label", background=CARD, foreground=ACCENT,
                    font=("Segoe UI", 9, "bold"))
        s.configure("TButton", background="#dce3ea", padding=(8, 4), borderwidth=0)
        s.map("TButton", background=[("active", "#c5d0db"), ("pressed", "#aeb9c5")])
        s.configure("Accent.TButton", background=ACCENT, foreground="white")
        s.map("Accent.TButton", background=[("active", "#2f5b8a"), ("pressed", "#254a73")])
        s.configure("TScale", background=CARD)

    # ---------- построение интерфейса ----------
    def _build(self):
        # ---- узкая полоска управления сверху ----
        bar = ttk.Frame(self.root, style="Toolbar.TFrame", padding=(10, 6))
        bar.pack(side=tk.TOP, fill=tk.X, padx=10, pady=(10, 6))
        ttk.Button(bar, text="Открыть", style="Accent.TButton",
                   command=self.open_image).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(bar, text="Сбросить к оригиналу",
                   command=self.reset).pack(side=tk.LEFT)
        ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y,
                                                    padx=12, pady=2)
        ttk.Label(bar, text="Масштаб:").pack(side=tk.LEFT)
        self.scale_lbl = ttk.Label(bar, text="×1.00", style="Value.TLabel", width=6)
        self.scale_lbl.pack(side=tk.LEFT, padx=(4, 8))
        ttk.Scale(bar, from_=SCALE_MIN, to=SCALE_MAX, variable=self.scale_var,
                  orient=tk.HORIZONTAL, length=230).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Spinbox(bar, from_=SCALE_MIN, to=SCALE_MAX, increment=0.05, width=7,
                    textvariable=self.scale_var).pack(side=tk.LEFT, padx=(0, 10))
        for text, val in (("×0.5", 0.5), ("×1", 1.0), ("×2", 2.0), ("×4", 4.0)):
            ttk.Button(bar, text=text, width=5,
                       command=lambda v=val: self.scale_var.set(v)
                       ).pack(side=tk.LEFT, padx=2)

        # ---- строка статуса снизу ----
        status = ttk.Frame(self.root)
        status.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(0, 6))
        self.info = tk.StringVar(value="Ctrl+O — открыть изображение.")
        ttk.Label(status, textvariable=self.info, style="Status.TLabel").pack(side=tk.LEFT)

        # ---- два результата на всё оставшееся место ----
        main = ttk.Frame(self.root)
        main.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 6))
        main.columnconfigure(0, weight=1, uniform="view")
        main.columnconfigure(1, weight=1, uniform="view")
        main.rowconfigure(0, weight=1)
        self.cv_n = self._column(main, 0, "Ближайший сосед")
        self.cv_b = self._column(main, 1, "Бикубическое сглаживание")
        for cv in (self.cv_n, self.cv_b):
            cv.bind("<ButtonPress-1>", self.on_press)
            cv.bind("<B1-Motion>", self.on_drag)
            cv.bind("<ButtonRelease-1>", self.on_release)
            cv.bind("<Configure>", self.on_resize)

    def _column(self, parent, col, title):
        box = ttk.LabelFrame(parent, text=f" {title} ")
        box.grid(row=0, column=col, sticky="nsew",
                 padx=(0, 4) if col == 0 else (4, 0))
        cv = tk.Canvas(box, bg="#dfe5eb", highlightthickness=0, cursor="fleur",
                       width=300, height=200)
        cv.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
        return cv

    # ---------- файлы / сброс ----------
    def open_image(self):
        path = filedialog.askopenfilename(
            title="Выберите изображение",
            filetypes=[("Изображения", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                       ("Все файлы", "*.*")])
        if not path:
            return
        try:
            self.img = load_image(path)
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось загрузить изображение:\n{e}")
            return
        self.file_name = os.path.basename(path)
        self.reset()

    def reset(self):
        """«Сбросить к оригиналу»: стандартный масштаб ×1.00 и центр изображения."""
        if self.img is None:
            return
        h, w = self.img.shape[:2]
        self.cx, self.cy = w / 2, h / 2
        self.scale_var.set(1.0)
        self._render()

    # ---------- масштаб ----------
    def _on_scale_change(self, *_):
        try:
            s = float(self.scale_var.get())
        except tk.TclError:
            return
        s2 = self.clamp_scale(s)
        if s2 != s:
            self.scale_var.set(s2)  # Tcl не перезапускает trace внутри самого себя
            s = s2
        self.scale_lbl.config(text=f"×{s:.2f}")
        self._schedule()

    def _zoom(self, factor):
        """Колесо мыши: один щелчок ≈ ×1.1 (значение видно в полоске сверху)."""
        try:
            s = float(self.scale_var.get())
        except tk.TclError:
            return
        new_s = round(self.clamp_scale(s * factor), 2)
        if new_s != s:
            self.scale_var.set(new_s)

    def clamp_scale(self, s):
        return min(SCALE_MAX, max(SCALE_MIN, s))
    
    # ---------- обзор (перетаскивание) ----------
    def on_press(self, event):
        if self.img is None or self._scale is None:
            return
        self._drag = (event.x, event.y, self.cx, self.cy)

    def on_drag(self, event):
        if self._drag is None or self._scale is None:
            return
        x0, y0, cx0, cy0 = self._drag
        s = self._scale
        h, w = self.img.shape[:2]
        self.cx = min(w, max(0.0, cx0 - (event.x - x0) / s))
        self.cy = min(h, max(0.0, cy0 - (event.y - y0) / s))
        self._schedule()

    def on_release(self, event):
        self._drag = None

    # ---------- рендеринг ----------
    def _schedule(self, delay=25):
        """Отложенная перерисовка: серия событий сливается в одну (debounce)."""
        if self._render_job is not None:
            self.root.after_cancel(self._render_job)
        self._render_job = self.root.after(delay, self._render)

    def _render(self):
        if self._render_job is not None:
            self.root.after_cancel(self._render_job)
            self._render_job = None

        if self.img is None:
            for cv, txt in ((self.cv_n, "Откройте изображение (Ctrl+O)"),
                            (self.cv_b, "Здесь будет результат")):
                cv.delete("all")
                cw, ch = cv.winfo_width(), cv.winfo_height()
                cv.create_text(max(cw // 2, 10), max(ch // 2, 10), fill=MUTED,
                               font=("Segoe UI", 12), text=txt)
            return
        
        try:
            s = float(self.scale_var.get())
        except tk.TclError:
            return
        
        h, w = self.img.shape[:2]
        # Вычисляем размеры результата (nw, nh) в пикселях результата (видимый фрагмент)
        nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
        self._scale = s                 # Сохраняем применённый масштаб для перетаскивания

        for cv, fn, key in ((self.cv_n, sample_nearest, "nearest"),
                            (self.cv_b, sample_bicubic, "bicubic")):
            cw, ch = cv.winfo_width(), cv.winfo_height()        # размеры видимой области в пикселях результата
            if cw <= 1 or ch <= 1:
                continue

            # какой кусок результата виден: центр обзора -> индексы результата
            # Находим левую и правую границы видимой области на увеличенной картинке
            i0 = int(np.clip(round(self.cx * s - cw / 2), 0, max(0, nw - cw)))
            j0 = int(np.clip(round(self.cy * s - ch / 2), 0, max(0, nh - ch)))

            # Определяем реальную ширину и высоту куска, который нужно отобразить
            # Если картинка больше окна, берётся размер окна (cw, ch)
            # если картинка уменьшена и целиком влезает в окно — берётся размер самой картинки (nw, nh)
            pw, ph = min(cw, nw), min(ch, nh)

            # Создаёт массив экранных X-координат [i0, i0+1, ..., i0+pw-1] и делит каждую на масштаб s
            # Получается список дробных координат в исходном изображении (x = x' / s).
            xs = np.arange(i0, i0 + pw) / s
            # Также для y-координат
            ys = np.arange(j0, j0 + ph) / s

            photo = to_photo(fn(self.img, xs, ys))             # 1:1, без дополнительного сглаживания
            self._photos[key] = photo
            # Центрируем изображение в видимой области (если картинка меньше окна)
            # Вычисляем отступы слева и сверху
            ox, oy = (cw - pw) // 2, (ch - ph) // 2
            cv.delete("all")
            cv.create_image(ox, oy, image=photo, anchor=tk.NW)
        self.info.set(f"{self.file_name} — {w}×{h} → {nw}×{nh} px   "
                      f"(масштаб ×{s:.2f})")

    def on_resize(self, event):
        self._schedule(100)


def main():
    root = tk.Tk()
    Application(root)
    root.mainloop()


if __name__ == "__main__":
    main()