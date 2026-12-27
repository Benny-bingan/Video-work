"""Video work: desktop capture, high-five event clips, and session compilation."""
from __future__ import annotations

import collections
import datetime as dt
import os
import queue
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk

from recognition_box import RecognitionBox


class VideoWorkApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Video work")
        root.geometry("1180x720")
        root.minsize(900, 560)
        self.out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recordings")
        os.makedirs(self.out_dir, exist_ok=True)
        self.cap = None
        self.running = True
        self.recording = False
        self.processing = False
        self.start_time = None
        self.frames = collections.deque()  # (monotonic timestamp, BGR frame)
        self.buffer_lock = threading.Lock()
        self.last_preview = 0.0
        self.latest_lock = threading.Lock()
        self.latest_frame = None
        self.latest_timestamp = 0.0
        self.buffer_until = 0.0
        self.last_buffer_sample = 0.0
        self.capture_fps = 40.0
        self.clip_condition = threading.Condition()
        self.pending_clips = 0
        self.clips = []
        self.event_queue = queue.Queue()
        self.recognizer = RecognitionBox()
        self.frame_no = 0
        self.last_recognition = 0.0
        self.last_event = 0.0
        self.frame_no = self._next_clip_number()
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.worker = threading.Thread(target=self._capture_loop, daemon=True)
        self.worker.start()
        self.recognition_worker = threading.Thread(target=self._recognition_loop, daemon=True)
        self.recognition_worker.start()
        self._tick()
        self.refresh_files()

    def _build_ui(self):
        self.root.configure(bg="#111827")
        top = tk.Frame(self.root, bg="#111827", height=42)
        top.pack(fill="x")
        tk.Label(top, text="VIDEO WORK", fg="#e5e7eb", bg="#111827", font=("Segoe UI", 11, "bold")).pack(side="left", padx=14, pady=10)
        tk.Button(top, text="—", command=self.root.iconify, width=4).pack(side="right", padx=4, pady=5)
        tk.Button(top, text="□", command=self._toggle_max, width=4).pack(side="right", padx=4, pady=5)
        tk.Button(top, text="×", command=self.close, width=4).pack(side="right", padx=4, pady=5)
        body = tk.Frame(self.root, bg="#111827")
        body.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        body.columnconfigure(0, weight=4)
        body.columnconfigure(1, weight=1, minsize=190)
        body.rowconfigure(0, weight=1)
        left = tk.Frame(body, bg="#030712")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.preview = tk.Label(left, bg="#030712", fg="#9ca3af", text="正在打开摄像头…", font=("Segoe UI", 16))
        self.preview.pack(fill="both", expand=True)
        controls = tk.Frame(left, bg="#111827")
        controls.pack(fill="x", pady=10)
        self.begin_btn = tk.Button(controls, text="开始记录", command=self.start_recording, bg="#2563eb", fg="white", font=("Segoe UI", 12), padx=18, pady=8)
        self.begin_btn.pack(side="left", padx=8)
        self.end_btn = tk.Button(controls, text="结束记录", command=self.stop_recording, state="disabled", bg="#dc2626", fg="white", font=("Segoe UI", 12), padx=18, pady=8)
        self.end_btn.pack(side="left", padx=8)
        self.status = tk.StringVar(value="预览中。开始记录后将识别白球被击飞。")
        tk.Label(controls, textvariable=self.status, bg="#111827", fg="#d1d5db", anchor="w").pack(side="left", fill="x", expand=True, padx=10)
        self.progress = ttk.Progressbar(left, mode="determinate", maximum=100)
        self.progress.pack(fill="x", padx=10, pady=(0, 10))
        right = tk.Frame(body, bg="#1f2937")
        right.grid(row=0, column=1, sticky="nsew")
        tk.Label(right, text="视频文件", bg="#1f2937", fg="white", font=("Segoe UI", 13, "bold")).pack(anchor="w", padx=12, pady=12)
        self.file_list = tk.Listbox(right, bg="#111827", fg="#e5e7eb", selectbackground="#2563eb", borderwidth=0, font=("Segoe UI", 10))
        self.file_list.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.file_list.bind("<Double-Button-1>", self.open_selected)

    def _toggle_max(self):
        self.root.state("normal" if self.root.state() == "zoomed" else "zoomed")

    def _capture_loop(self):
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        if not self.cap.isOpened():
            self.event_queue.put(("error", "无法打开摄像头。请检查连接或关闭正在占用摄像头的程序。"))
            return
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 40)
        reported_fps = self.cap.get(cv2.CAP_PROP_FPS)
        if reported_fps and 1 <= reported_fps <= 120:
            self.capture_fps = min(40.0, reported_fps)
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(.05)
                continue
            now = time.monotonic()
            with self.latest_lock:
                self.latest_frame = frame.copy()
                self.latest_timestamp = now
            if (self.recording or now <= self.buffer_until) and now - self.last_buffer_sample >= 1.0 / self.capture_fps:
                self.last_buffer_sample = now
                with self.buffer_lock:
                    self.frames.append((now, frame.copy()))
                    while self.frames and now - self.frames[0][0] > 5.25:
                        self.frames.popleft()
            if now - self.last_preview >= 1 / 30:
                self.last_preview = now
                self.event_queue.put(("frame", frame))
            time.sleep(.001)
        if self.cap:
            self.cap.release()

    def _recognition_loop(self):
        """Run recognition at the camera's requested 40 fps without blocking capture."""
        while self.running:
            if self.recording:
                with self.latest_lock:
                    frame = self.latest_frame.copy() if self.latest_frame is not None else None
                    timestamp = self.latest_timestamp
                if frame is not None and timestamp - self.last_recognition >= 1.0 / self.capture_fps:
                    self.last_recognition = timestamp
                    if timestamp - self.last_event > 2 and self.recognizer.detect(frame):
                        self.last_event = timestamp
                        self.buffer_until = max(self.buffer_until, timestamp + 2.2)
                        with self.clip_condition:
                            self.pending_clips += 1
                        self.event_queue.put(("event", (timestamp, frame)))
            time.sleep(.01)

    def start_recording(self):
        if self.processing or self.recording:
            return
        if not self.cap or not self.cap.isOpened():
            messagebox.showerror("摄像头不可用", "请先连接并启用摄像头。")
            return
        with self.buffer_lock:
            self.frames.clear()
        self.clips.clear()
        self.start_time = dt.datetime.now()
        self.recording = True
        self.begin_btn.configure(state="disabled")
        self.end_btn.configure(state="normal")
        self.status.set(f"记录中，识别白色高尔夫球被击飞（目标 {self.capture_fps:.0f} fps）。")

    def stop_recording(self):
        if not self.recording:
            return
        self.recording = False
        self.end_btn.configure(state="disabled")
        self.processing = True
        self.status.set("视频处理中…")
        self.progress.configure(value=0)
        threading.Thread(target=self._finish_session, daemon=True).start()

    def _capture_clip(self, event_time, event_frame):
        # Let the two seconds after the action enter the ring, then write the 5-second window.
        deadline = event_time + 2.2
        while self.running and time.monotonic() < deadline:
            time.sleep(.04)
        try:
            with self.buffer_lock:
                candidates = [(t, f.copy()) for t, f in self.frames if event_time - 3.0 <= t <= event_time + 2.0]
            if not candidates:
                candidates = [(event_time, event_frame)]
            self.frame_no += 1
            path = os.path.join(self.out_dir, f"{self.frame_no}.mp4")
            self._write_video(path, [f for _, f in candidates], fps=self.capture_fps)
            self.clips.append(path)
            self.event_queue.put(("files", None))
        finally:
            with self.clip_condition:
                self.pending_clips -= 1
                self.clip_condition.notify_all()

    @staticmethod
    def _write_video(path, frames, fps=30.0):
        if not frames:
            return
        h, w = frames[0].shape[:2]
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        try:
            for frame in frames:
                if frame.shape[:2] != (h, w):
                    frame = cv2.resize(frame, (w, h))
                writer.write(frame)
        finally:
            writer.release()

    def _finish_session(self):
        # Preserve post-event footage and wait until every triggered clip is written.
        with self.clip_condition:
            while self.pending_clips:
                self.clip_condition.wait(timeout=.25)
        paths = list(self.clips)
        if paths:
            first = self.start_time.strftime("%Y%m%d-%H%M%S")
            out = os.path.join(self.out_dir, f"{first}-全程记录.mp4")
            sources = [cv2.VideoCapture(p) for p in paths]
            good = [s for s in sources if s.isOpened()]
            if good:
                w = int(good[0].get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(good[0].get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = float(good[0].get(cv2.CAP_PROP_FPS)) or self.capture_fps
                writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                total = max(1, sum(int(s.get(cv2.CAP_PROP_FRAME_COUNT)) for s in good))
                done = 0
                for src in good:
                    while True:
                        ok, frame = src.read()
                        if not ok:
                            break
                        if frame.shape[:2] != (h, w):
                            frame = cv2.resize(frame, (w, h))
                        writer.write(frame)
                        done += 1
                        self.event_queue.put(("progress", int(done * 100 / total)))
                writer.release()
            for s in sources:
                s.release()
        self.event_queue.put(("done", None))

    def _tick(self):
        try:
            while True:
                kind, value = self.event_queue.get_nowait()
                if kind == "frame":
                    self._show_frame(value)
                elif kind == "event":
                    threading.Thread(target=self._capture_clip, args=value, daemon=True).start()
                elif kind == "error":
                    self.preview.configure(text=value)
                    self.status.set(value)
                elif kind == "progress":
                    self.progress.configure(value=value)
                elif kind == "done":
                    self.processing = False
                    self.begin_btn.configure(state="normal")
                    self.status.set("处理完成。" if self.clips else "处理完成：本次未检测到白球被击飞。")
                    self.refresh_files()
                elif kind == "files":
                    self.refresh_files()
        except queue.Empty:
            pass
        if self.running:
            self.root.after(20, self._tick)

    def _show_frame(self, frame):
        width = max(320, self.preview.winfo_width())
        height = max(240, self.preview.winfo_height())
        h, w = frame.shape[:2]
        scale = min(width / w, height / h)
        rgb = cv2.cvtColor(cv2.resize(frame, (int(w * scale), int(h * scale))), cv2.COLOR_BGR2RGB)
        image = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.preview.configure(image=image, text="")
        self.preview.image = image

    def _next_clip_number(self):
        numbers = []
        for name in os.listdir(self.out_dir):
            stem, ext = os.path.splitext(name)
            if ext.lower() == ".mp4" and stem.isdigit():
                numbers.append(int(stem))
        return max(numbers, default=0)

    def refresh_files(self):
        self.file_list.delete(0, tk.END)
        for name in sorted(os.listdir(self.out_dir), reverse=True):
            if name.lower().endswith((".mp4", ".avi", ".mov")):
                self.file_list.insert(tk.END, name)

    def open_selected(self, _event=None):
        selected = self.file_list.curselection()
        if selected:
            os.startfile(os.path.join(self.out_dir, self.file_list.get(selected[0])))

    def close(self):
        self.running = False
        self.root.after(100, self.root.destroy)


if __name__ == "__main__":
    root = tk.Tk()
    VideoWorkApp(root)
    root.mainloop()




