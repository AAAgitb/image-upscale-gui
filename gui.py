import os
import tkinter as tk
from tkinter import filedialog, ttk, simpledialog, messagebox
from pathlib import Path
import re

from PIL import Image, ImageTk

from ConfigStore import UserConfig, value_debug
from cugan import cugan_start

OUTOUT_TYPE = [".png", ".jpg", "as is"] #extension allowed for output

PREVIEW_W = 220
PREVIEW_H = 180


def clean_path(text):
    cleaned = text.strip().strip('"').strip("'")
    return Path(cleaned) if cleaned else None

def get_cugan_model_scale(model_path, parent=None):
    """Return 2, 3 or 4 (from the file name, or asked from the user).
    Returns None if the user cancels the dialog."""
    match = re.search(r'up([2-4])x', os.path.basename(model_path).lower())
    if match:
        return int(match.group(1))

    while True:
        scale = simpledialog.askstring(
            "Input model scale",
            f"Could not auto-detect scale from model filename: {os.path.basename(model_path)}\n"
            "The file name might be modified, please input the scale of the loaded model "
            "(2x, 3x or 4x).\nOnly input the integer:",
            parent=parent,
        )

        if scale is None:  # Cancel / closed the dialog
            return None
        scale = scale.strip()
        if scale in ("2", "3", "4"):
            return int(scale)

        messagebox.showerror("Invalid Input",
                             "Invalid input, please type the integer (2, 3, or 4) only",
                             parent=parent)

def bootstrap():
    if not UserConfig.input_path or not os.path.exists(UserConfig.input_path):
        messagebox.showerror("Invalid input", "Please select an existing input image.")
        return
    if not UserConfig.model_path or not os.path.isfile(UserConfig.model_path):
        messagebox.showerror("Invalid model", "Please select an existing .pth model.")
        return
    if not UserConfig.output_folder:
        messagebox.showerror("Invalid output", "Please select an output folder.")
        return

    # Pass the live Tk root so the scale dialog is attached to the GUI.
    # Without an explicit parent, Tk can leave the dialog behind the main window.
    parent = tk._default_root
    UserConfig.model_scale = get_cugan_model_scale(UserConfig.model_path, parent=parent)
    if UserConfig.model_scale is None:
        return

    result = cugan_start(UserConfig)
    if result == -1:
        messagebox.showerror("Error", "The input or output path is invalid.")
        return

    if result["errors"]:
        details = "\n".join(
            f"{name}: {message}" for name, message in result["errors"]
        )
        messagebox.showerror(
            "Processing failed",
            f"Processed {result['processed']} file(s).\n\n{details}",
        )
        return

    if result["processed"]:
        outputs = "\n".join(result["outputs"])
        messagebox.showinfo(
            "Done",
            f"Saved {result['processed']} file(s):\n{outputs}",
        )
    else:
        messagebox.showerror("Error", "No supported image was processed.")


class MyGUI:
    def __init__(self, root=None):
        self.root = root or tk.Tk()
        self.root.title("UpscalerGUI")
        self.root.resizable(False, False)

        self.input_var = tk.StringVar()
        self.model_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.ext_var = tk.StringVar(value=".png")
        self.preview_img = None

        self.build_window()

        if root is None:
            self.root.mainloop()

    def build_window(self):
        main = ttk.Frame(self.root, padding=12)
        main.grid(row=0, column=0)

        ttk.Label(main, text="Input image").grid(row=0, column=0, sticky="w")
        ttk.Entry(main, textvariable=self.input_var, width=48).grid(
            row=1, column=0, columnspan=2, sticky="we", pady=(2, 8)
        )
        ttk.Button(main, text="Browse...", command=self.load_img).grid(
            row=1, column=2, padx=(6, 0), pady=(2, 8)
        )

        ttk.Label(main, text="Model (.pth)").grid(row=2, column=0, sticky="w")
        ttk.Entry(main, textvariable=self.model_var, width=48).grid(
            row=3, column=0, columnspan=2, sticky="we", pady=(2, 8)
        )
        ttk.Button(main, text="Browse...", command=self.load_model).grid(
            row=3, column=2, padx=(6, 0), pady=(2, 8)
        )

        middle = ttk.Frame(main)
        middle.grid(row=4, column=0, columnspan=3, sticky="we", pady=8)

        preview_frame = tk.Frame(
            middle,
            width=PREVIEW_W,
            height=PREVIEW_H,
            relief="solid",
            borderwidth=1,
        )
        preview_frame.pack_propagate(False)
        preview_frame.pack(side="left", padx=(0, 16))
        self.preview_label = tk.Label(
            preview_frame, text="Input image preview"
        )
        self.preview_label.pack(expand=True, fill="both")

        sliders = ttk.Frame(middle)
        sliders.pack(side="left", fill="y")
        self.cachemode = self.make_slider(
            sliders, "Cache mode", 0, 2, 1, 0, self.slide_cache_mode
        )
        self.tilemode = self.make_slider(
            sliders, "Tile mode", 0, 5, 1, 2, self.slide_tile_mode
        )
        self.alpha = self.make_slider(
            sliders, "Alpha", 0, 2, 0.1, 1, self.slide_alpha
        )

        ttk.Label(main, text="Output folder").grid(row=5, column=0, sticky="w")
        ttk.Entry(main, textvariable=self.output_var, width=48).grid(
            row=6, column=0, columnspan=2, sticky="we", pady=(2, 8)
        )
        ttk.Button(main, text="Browse...", command=self.browse_folder).grid(
            row=6, column=2, padx=(6, 0), pady=(2, 8)
        )

        ttk.Label(main, text="Extension").grid(row=7, column=0, sticky="w")
        ttk.Combobox(
            main,
            textvariable=self.ext_var,
            values=OUTOUT_TYPE,
            state="readonly",
            width=12,
        ).grid(row=8, column=0, sticky="w", pady=(2, 0))

        ttk.Button(main, text="Run",command=bootstrap).grid(row=9,column=0, sticky="w",pady=(2,0))

        self.input_var.trace_add("write", self.on_input_change)
        self.model_var.trace_add("write", self.on_model_change)
        self.output_var.trace_add("write", self.on_output_change)
        self.ext_var.trace_add("write", self.on_ext_change)

        self.input_var.set(os.fspath(UserConfig.input_path or ""))
        self.model_var.set(os.fspath(UserConfig.model_path or ""))
        self.output_var.set(os.fspath(UserConfig.output_folder or ""))
        self.ext_var.set(UserConfig.output_ext)

    def make_slider(
        self, parent, label, low, high, resolution, default, command
    ):
        frame = ttk.Frame(parent)
        frame.pack(fill="x", pady=4)
        ttk.Label(frame, text=label).pack(anchor="w")
        scale = tk.Scale(
            frame,
            from_=low,
            to=high,
            resolution=resolution,
            orient="horizontal",
            length=260,
            tickinterval=1,
            command=command,
        )
        scale.set(default)
        scale.pack(fill="x")
        return scale

    def on_input_change(self, *_args):
        path = clean_path(self.input_var.get())
        UserConfig.input_path = path
        self.update_preview(path)

    def on_model_change(self, *_args):
        UserConfig.model_path = clean_path(self.model_var.get())

    def on_output_change(self, *_args):
        UserConfig.output_folder = clean_path(self.output_var.get())

    def on_ext_change(self, *_args):
        UserConfig.output_ext = self.ext_var.get()

    def load_img(self):
        path = filedialog.askopenfilename(
            title="Select an input image",
            filetypes=[
                ("Images", "*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.input_var.set(path)

    def load_model(self):
        path = filedialog.askopenfilename(
            title="Select a model",
            filetypes=[("PyTorch model", "*.pth"), ("All files", "*.*")],
        )
        if path:
            self.model_var.set(path)

    def browse_folder(self):
        path = filedialog.askdirectory(title="Select an output folder")
        if path:
            self.output_var.set(path)

    def update_preview(self, path):
        if not path or not os.path.isfile(path):
            self.preview_img = None
            self.preview_label.config(
                image="", text="Input image preview"
            )
            return

        try:
            with Image.open(path) as image:
                image.thumbnail((PREVIEW_W - 4, PREVIEW_H - 4))
                self.preview_img = ImageTk.PhotoImage(image)
            self.preview_label.config(image=self.preview_img, text="")
        except (OSError, ValueError):
            self.preview_img = None
            self.preview_label.config(
                image="", text="Cannot preview this image"
            )

    def slide_cache_mode(self, value):
        UserConfig.cache_mode = int(float(value))

    def slide_tile_mode(self, value):
        UserConfig.tile_mode = int(float(value))

    def slide_alpha(self, value):
        UserConfig.alpha = float(value)


def run_gui():
    root = tk.Tk()
    MyGUI(root)
    root.mainloop()
