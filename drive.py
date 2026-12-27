"""Improved telemetry bridge for the Udacity Self-Driving Simulator.

Fixes from the original origin/main:drive.py:
- Sends numeric values (not strings) in `telemetry_data` so the dashboard's
  `.toFixed()` calls no longer throw a JS TypeError.
- Guards `telemetry_data` emit inside the `if data:` branch to avoid
  UnboundLocalError when `data` is empty.
- Adds configurable speed limit via CLI (`--speed-limit`) and model path
  (`--model`), plus basic latency measurement for comparing CNN vs VLM/VLA.
"""

import argparse
import base64
import time
from io import BytesIO

import cv2
import eventlet
import numpy as np
import socketio
import tensorflow as tf
from flask import Flask, render_template
from PIL import Image

sio = socketio.Server(cors_allowed_origins="*")
app = Flask(__name__)

model = None
speed_limit = 15.0


def preprocess(image: np.ndarray) -> np.ndarray:
    """Match PilotNet training preprocessing: crop -> YUV -> blur -> resize -> scale."""
    image = image[60:135, :, :]
    image = cv2.cvtColor(image, cv2.COLOR_RGB2YUV)
    image = cv2.GaussianBlur(image, (3, 3), 0)
    image = cv2.resize(image, (200, 66))
    return image.astype(np.float32) / 255.0


def send_control(steering_angle: float, throttle: float) -> None:
    sio.emit(
        "steer",
        data={
            "steering_angle": f"{steering_angle:.6f}",
            "throttle": f"{throttle:.6f}",
        },
    )


@sio.on("connect")
def connect(sid, environ):
    print("Simulator connected.")
    send_control(0.0, 0.0)


@sio.on("telemetry")
def telemetry(sid, data):
    if not data:
        send_control(0.0, 0.0)
        return

    t0 = time.perf_counter()
    img_bytes = base64.b64decode(data["image"])
    image = Image.open(BytesIO(img_bytes)).convert("RGB")
    image_processed = preprocess(np.asarray(image))
    image_input = np.expand_dims(image_processed, axis=0)

    steering_angle = float(model.predict(image_input, verbose=0)[0][0])
    inference_ms = (time.perf_counter() - t0) * 1000.0

    speed = float(data["speed"])
    throttle = float(np.clip(1.0 - speed / speed_limit, -0.2, 1.0))

    print(
        f"Steering: {steering_angle:+.4f} | Throttle: {throttle:+.4f} | "
        f"Speed: {speed:5.2f} | Latency: {inference_ms:5.1f} ms"
    )

    send_control(steering_angle, throttle)
    sio.emit(
        "telemetry_data",
        {
            "steering_angle": steering_angle,
            "throttle": throttle,
            "speed": speed,
            "inference_ms": inference_ms,
        },
    )


@app.route("/")
def index():
    return render_template("index.html")


def main():
    global model, speed_limit
    parser = argparse.ArgumentParser(description="Run BC model with Udacity simulator.")
    parser.add_argument("--model", default="model.h5", help="Path to Keras .h5 model.")
    parser.add_argument("--speed-limit", type=float, default=15.0, help="Target speed limit.")
    parser.add_argument("--port", type=int, default=4567, help="Port to listen on.")
    args = parser.parse_args()

    speed_limit = args.speed_limit
    model = tf.keras.models.load_model(args.model)

    wrapped_app = socketio.Middleware(sio, app)
    print(f"Serving model '{args.model}' on http://localhost:{args.port}")
    eventlet.wsgi.server(eventlet.listen(("", args.port)), wrapped_app)


if __name__ == "__main__":
    main()
