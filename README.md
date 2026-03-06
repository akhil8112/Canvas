# Air Drawing (Pure Python)

This project now runs as a desktop Python app (OpenCV + MediaPipe).

## Run

```bash
pip install -r requirements.txt
python app.py
```

## Controls

- Raise only index finger: draw
- Raise index + middle: erase area
- Raise all 4 fingers (index/middle/ring/pinky): clear canvas
- Use top toolbar with finger to select color, brush, save, clear
- Press `Q` to quit

Saved image file: `drawing.png`