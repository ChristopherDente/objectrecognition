import cv2
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO
import base64
import os

app = FastAPI()

# Load YOLOv8 model - it will automatically download if not present
model = YOLO("yolov8n.pt")

# Create static directory if it doesn't exist
os.makedirs("static", exist_ok=True)

@app.get("/", response_class=HTMLResponse)
async def get_index():
    with open("static/index.html", "r") as f:
        return f.read()

@app.post("/detect")
async def detect_objects(request: Request):
    try:
        data = await request.json()
        image_data = data.get("image")
        if not image_data or ',' not in image_data:
            print(f"Invalid image data received: {image_data[:50] if image_data else 'None'}")
            return JSONResponse(content={"detections": [], "error": "Invalid image data"}, status_code=400)

        # Decode base64 image
        encoded_data = image_data.split(',')[1]
        decoded_bytes = base64.b64decode(encoded_data)
        if not decoded_bytes:
            return JSONResponse(content={"detections": [], "error": "Empty decoded data"}, status_code=400)

        nparr = np.frombuffer(decoded_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return JSONResponse(content={"detections": [], "error": "OpenCV could not decode image"}, status_code=400)

        # Run YOLOv8 detection
        results = model(img)
        
        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                name = model.names[cls]
                
                detections.append({
                    "bbox": [x1, y1, x2, y2],
                    "confidence": conf,
                    "label": name
                })

        return JSONResponse(content={"detections": detections})
    except Exception as e:
        print(f"Detection error: {e}")
        return JSONResponse(content={"detections": [], "error": str(e)}, status_code=500)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
