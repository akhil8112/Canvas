import atexit
import os
import threading
import time
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, Response, jsonify, render_template_string


INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Air Drawing</title>
  <style>
    :root {
      --bg-0: #0f1c24;
      --bg-1: #162d3a;
      --card: rgba(8, 16, 21, 0.72);
      --line: rgba(255, 255, 255, 0.18);
      --text: #f3f5f7;
      --muted: #b9c3cb;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      font-family: "Segoe UI", Tahoma, Geneva, Verdana, sans-serif;
      color: var(--text);
      background: radial-gradient(circle at 10% 10%, #26465a 0%, var(--bg-1) 35%, var(--bg-0) 100%);
    }
    .app-shell {
      width: min(1280px, 96vw);
      margin: 20px auto;
      padding: 14px;
      border: 1px solid var(--line);
      border-radius: 16px;
      background: var(--card);
      backdrop-filter: blur(6px);
    }
    h1 { margin: 6px 0; font-size: clamp(1.4rem, 2vw, 1.8rem); }
    .subtext { margin: 0 0 12px; color: var(--muted); }
    .stage-wrap {
      position: relative;
      width: 100%;
      aspect-ratio: 16 / 9;
      border: 1px solid var(--line);
      border-radius: 12px;
      overflow: hidden;
      background: #000;
    }
    #stream {
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: block;
      background: #000;
    }
    .status {
      position: absolute;
      right: 10px;
      bottom: 10px;
      padding: 6px 10px;
      border-radius: 999px;
      font-size: 0.85rem;
      border: 1px solid var(--line);
      background: rgba(0, 0, 0, 0.55);
    }
    .legend {
      margin-top: 12px;
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      color: var(--muted);
      font-size: 0.9rem;
    }
    .legend span {
      border: 1px solid var(--line);
      border-radius: 999px;
      padding: 4px 10px;
      background: rgba(255, 255, 255, 0.05);
    }
    .quick-actions {
      margin-top: 10px;
      display: flex;
      gap: 10px;
      align-items: center;
      flex-wrap: wrap;
    }
    .quick-actions button {
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.06);
      color: var(--text);
      padding: 8px 12px;
      border-radius: 8px;
      cursor: pointer;
    }
    .quick-actions button:hover {
      background: rgba(255, 255, 255, 0.12);
    }
    #save-msg {
      color: var(--muted);
      font-size: 0.9rem;
    }
  </style>
</head>
<body>
  <main class="app-shell">
    <h1>Air Drawing</h1>
    <p class="subtext">Main ML logic runs in Python and streams to this web app.</p>
    <section class="stage-wrap">
      <img id="stream" src="/video_feed" alt="Air drawing stream">
      <div class="status">Python logic active</div>
    </section>
    <div class="legend">
      <span>Index finger: draw</span>
      <span>Index + middle: erase</span>
      <span>All 4 fingers: clear</span>
      <span>Top bar: color/brush/save/clear</span>
    </div>
    <div class="quick-actions">
      <button id="save-btn" type="button">Save Snapshot</button>
      <button id="clear-btn" type="button">Clear Canvas</button>
      <span id="save-msg">Ready</span>
    </div>
  </main>
  <script>
    const saveBtn = document.getElementById('save-btn');
    const clearBtn = document.getElementById('clear-btn');
    const saveMsg = document.getElementById('save-msg');

    saveBtn.addEventListener('click', async () => {
      saveMsg.textContent = 'Preparing download...';
      try {
        const stream = document.getElementById('stream');
        const w = stream.naturalWidth || stream.clientWidth;
        const h = stream.naturalHeight || stream.clientHeight;
        if (!w || !h) {
          saveMsg.textContent = 'No frame available yet';
          return;
        }

        const canvas = document.createElement('canvas');
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext('2d');
        ctx.drawImage(stream, 0, 0, w, h);
        const filename = 'drawing.png';
        canvas.toBlob((blob) => {
          if (!blob) {
            saveMsg.textContent = 'Download failed';
            return;
          }
          const url = URL.createObjectURL(blob);
          const link = document.createElement('a');
          link.href = url;
          link.download = filename;
          document.body.appendChild(link);
          link.click();
          link.remove();
          URL.revokeObjectURL(url);
          saveMsg.textContent = `Downloaded: ${filename}`;
        }, 'image/png');
      } catch (e) {
        saveMsg.textContent = 'Download failed';
      }
    });

    clearBtn.addEventListener('click', async () => {
      try {
        await fetch('/api/clear', { method: 'POST' });
        saveMsg.textContent = 'Canvas cleared';
      } catch (e) {
        saveMsg.textContent = 'Clear failed';
      }
    });
  </script>
</body>
</html>
"""


class AirDrawingEngine:
    def __init__(self) -> None:
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.output_dir = os.path.join(self.base_dir, "outputs")
        os.makedirs(self.output_dir, exist_ok=True)
        self.colors: List[Tuple[str, Tuple[int, int, int]]] = [
            ("Black", (0, 0, 0)),
            ("Red", (0, 0, 255)),
            ("Green", (0, 180, 0)),
            ("Blue", (255, 70, 0)),
            ("Yellow", (0, 220, 220)),
            ("Magenta", (220, 0, 220)),
        ]
        self.brush_sizes = [4, 8, 16]
        self.brush_labels = ["S", "M", "L"]
        self.actions = ["Save", "Clear"]
        self.selected_color_idx = 0
        self.selected_brush_idx = 1
        self.prev_point: Optional[Tuple[int, int]] = None
        self.canvas: Optional[np.ndarray] = None
        self.last_error: Optional[str] = None
        self.action_status = "Ready"
        self._last_action_time = 0.0
        self.last_frame: Optional[np.ndarray] = None

        self._lock = threading.Lock()
        self._cap: Optional[cv2.VideoCapture] = None
        self._hands = mp.solutions.hands.Hands(
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6,
        )
        self._draw = mp.solutions.drawing_utils
        self._connections = mp.solutions.hands.HAND_CONNECTIONS

    def _finger_up(self, lm, tip: int, pip: int) -> bool:
        return lm[tip].y < lm[pip].y

    def _ensure_camera(self) -> bool:
        if self._cap is not None and self._cap.isOpened():
            return True

        backend = cv2.CAP_DSHOW if os.name == "nt" else 0
        self._cap = cv2.VideoCapture(0, backend)
        if not self._cap.isOpened():
            self.last_error = "Webcam not available. Close other camera apps and restart."
            return False

        self.last_error = None
        return True

    def _toolbar(self, frame: np.ndarray) -> Tuple[int, int]:
        h, w = frame.shape[:2]
        toolbar_h = int(h * 0.15)
        total_buttons = len(self.colors) + len(self.brush_sizes) + len(self.actions)
        btn_w = max(1, w // total_buttons)
        cv2.rectangle(frame, (0, 0), (w, toolbar_h), (20, 20, 20), -1)

        for i, (name, color) in enumerate(self.colors):
            x1 = i * btn_w
            x2 = x1 + btn_w
            cv2.rectangle(frame, (x1, 0), (x2, toolbar_h), color, -1)
            cv2.rectangle(frame, (x1, 0), (x2, toolbar_h), (255, 255, 255), 1)
            if i == self.selected_color_idx:
                cv2.rectangle(frame, (x1 + 3, 3), (x2 - 3, toolbar_h - 3), (255, 255, 255), 3)
            text_x = x1 + 7
            text_y = toolbar_h - 14
            cv2.putText(
                frame,
                name,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                name,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        for j, label in enumerate(self.brush_labels):
            idx = len(self.colors) + j
            x1 = idx * btn_w
            x2 = x1 + btn_w
            cv2.rectangle(frame, (x1, 0), (x2, toolbar_h), (70, 70, 70), -1)
            cv2.rectangle(frame, (x1, 0), (x2, toolbar_h), (255, 255, 255), 1)
            if j == self.selected_brush_idx:
                cv2.rectangle(frame, (x1 + 3, 3), (x2 - 3, toolbar_h - 3), (255, 255, 255), 3)
            cv2.putText(
                frame,
                label,
                (x1 + btn_w // 2 - 11, toolbar_h - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 0),
                4,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                label,
                (x1 + btn_w // 2 - 11, toolbar_h - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        for k, action in enumerate(self.actions):
            idx = len(self.colors) + len(self.brush_sizes) + k
            x1 = idx * btn_w
            x2 = x1 + btn_w
            cv2.rectangle(frame, (x1, 0), (x2, toolbar_h), (45, 45, 45), -1)
            cv2.rectangle(frame, (x1, 0), (x2, toolbar_h), (255, 255, 255), 1)
            cv2.putText(
                frame,
                action,
                (x1 + 9, toolbar_h - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 0),
                4,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                action,
                (x1 + 9, toolbar_h - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return toolbar_h, btn_w

    def _reset_canvas(self) -> None:
        if self.canvas is not None:
            self.canvas[:] = 255
        self.prev_point = None

    def _handle_toolbar_selection(self, idx: int) -> None:
        if idx < len(self.colors):
            self.selected_color_idx = idx
            self.action_status = f"Color: {self.colors[idx][0]}"
            return

        if idx < len(self.colors) + len(self.brush_sizes):
            brush_idx = idx - len(self.colors)
            self.selected_brush_idx = brush_idx
            self.action_status = f"Brush: {self.brush_labels[brush_idx]}"
            return

        if idx == len(self.colors) + len(self.brush_sizes):
            filename = self.save_snapshot()
            self.action_status = f"Saved {filename}" if filename else "Save failed"
            return

        if idx == len(self.colors) + len(self.brush_sizes) + 1:
            self._reset_canvas()
            self.action_status = "Canvas cleared"
            return

    def save_snapshot(self) -> Optional[str]:
        image = self.canvas if self.canvas is not None else self.last_frame
        if image is None:
            return None
        ts = time.strftime("%Y%m%d_%H%M%S")
        filename = f"drawing_{ts}.png"
        full_path = os.path.join(self.output_dir, filename)
        ok = cv2.imwrite(full_path, image)
        return full_path if ok else None

    def clear_canvas(self) -> None:
        self._reset_canvas()
        self.action_status = "Canvas cleared"

    def _process(self, frame: np.ndarray) -> np.ndarray:
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        if self.canvas is None or self.canvas.shape[:2] != (h, w):
            self.canvas = np.full((h, w, 3), 255, dtype=np.uint8)
            self.prev_point = None

        toolbar_h = int(h * 0.15)
        total_buttons = len(self.colors) + len(self.brush_sizes) + len(self.actions)
        btn_w = max(1, w // total_buttons)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb)

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]
            lm = hand.landmark

            x = int(lm[8].x * w)
            y = int(lm[8].y * h)

            index_up = self._finger_up(lm, 8, 6)
            middle_up = self._finger_up(lm, 12, 10)
            ring_up = self._finger_up(lm, 16, 14)
            pinky_up = self._finger_up(lm, 20, 18)
            up_count = [index_up, middle_up, ring_up, pinky_up].count(True)

            if up_count == 4:
                self._reset_canvas()
            elif y < toolbar_h:
                # Trigger toolbar actions only with index finger up to reduce accidental hits.
                if index_up and not middle_up:
                    now = time.monotonic()
                    if now - self._last_action_time > 0.35:
                        idx = x // btn_w
                        self._handle_toolbar_selection(idx)
                        self._last_action_time = now
                self.prev_point = None
            elif index_up and not middle_up:
                if self.prev_point is None:
                    self.prev_point = (x, y)
                cv2.line(
                    self.canvas,
                    self.prev_point,
                    (x, y),
                    self.colors[self.selected_color_idx][1],
                    self.brush_sizes[self.selected_brush_idx],
                    cv2.LINE_AA,
                )
                self.prev_point = (x, y)
            elif index_up and middle_up:
                cv2.circle(self.canvas, (x, y), 24, (255, 255, 255), -1)
                self.prev_point = None
            else:
                self.prev_point = None

            self._draw.draw_landmarks(
                frame,
                hand,
                self._connections,
                self._draw.DrawingSpec(color=(80, 255, 100), thickness=2, circle_radius=2),
                self._draw.DrawingSpec(color=(40, 40, 255), thickness=1, circle_radius=2),
            )
        else:
            self.prev_point = None

        blended = cv2.addWeighted(frame, 0.7, self.canvas, 0.55, 0.0)
        # Draw toolbar after compositing so controls stay clearly visible.
        self._toolbar(blended)
        cv2.putText(
            blended,
            self.action_status,
            (14, h - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (230, 230, 230),
            2,
            cv2.LINE_AA,
        )
        self.last_frame = blended.copy()
        return blended

    def next_jpeg(self) -> bytes:
        with self._lock:
            if not self._ensure_camera():
                fallback = np.zeros((720, 1280, 3), dtype=np.uint8)
                msg = self.last_error or "Camera not available"
                cv2.putText(
                    fallback,
                    msg,
                    (40, 360),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
                ok, buf = cv2.imencode(".jpg", fallback)
                return buf.tobytes() if ok else b""

            ok, frame = self._cap.read()
            if not ok:
                self.last_error = "Failed to read webcam frame."
                fallback = np.zeros((720, 1280, 3), dtype=np.uint8)
                cv2.putText(
                    fallback,
                    self.last_error,
                    (40, 360),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
                ok, buf = cv2.imencode(".jpg", fallback)
                return buf.tobytes() if ok else b""

            out = self._process(frame)
            ok, buf = cv2.imencode(".jpg", out)
            return buf.tobytes() if ok else b""

    def stop(self) -> None:
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            self._hands.close()


engine = AirDrawingEngine()
app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0


@app.route("/")
def index():
    return render_template_string(INDEX_HTML)


@app.route("/video_feed")
def video_feed():
    def generate():
        while True:
            frame = engine.next_jpeg()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            )

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/config")
def api_config():
    return jsonify(
        {
            "mode": "python-ml-backend",
            "pipeline": "opencv+mediapipe",
            "controls": {
                "index_finger": "draw",
                "index_middle": "erase",
                "all_four_fingers": "clear",
                "toolbar": "color/brush/save/clear",
            },
        }
    )


@app.route("/api/save", methods=["POST"])
def api_save():
    with engine._lock:
        filename = engine.save_snapshot()
        if not filename:
            return jsonify({"ok": False, "filename": None}), 500
        engine.action_status = f"Saved {filename}"
        return jsonify({"ok": True, "filename": filename})


@app.route("/api/clear", methods=["POST"])
def api_clear():
    with engine._lock:
        engine.clear_canvas()
    return jsonify({"ok": True})


@app.route("/healthz")
def healthz():
    return jsonify({"status": "ok"}), 200


@app.after_request
def add_runtime_headers(response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


@atexit.register
def _cleanup():
    engine.stop()



if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug, threaded=True)
