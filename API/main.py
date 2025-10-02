from fastapi import FastAPI, UploadFile, File, Depends
from fastapi.middleware.cors import CORSMiddleware
import onnxruntime as ort
import numpy as np
import base64
import cv2



app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = ort.InferenceSession("model/unet_lane.onnx")
input_name = model.get_inputs()[0].name


def sigmoid(x):
    # fully stable sigmoid
    out = np.empty_like(x, dtype=np.float32)
    
    pos_mask = x >= 0
    neg_mask = ~pos_mask

    # for positive values: exp(-x) won't overflow
    out[pos_mask] = 1 / (1 + np.exp(-x[pos_mask]))

    # for negative values: exp(x) is safe
    exp_x = np.exp(x[neg_mask])
    out[neg_mask] = exp_x / (1 + exp_x)
    
    return out

def preprocessing(file: UploadFile = File(...)):
    mean=np.array([0.485, 0.456, 0.406]).astype(np.float32)
    std=np.array([0.229, 0.224, 0.225]).astype(np.float32)

    file =  file.file.read()
    image = cv2.imdecode(np.frombuffer(file, np.uint8), cv2.IMREAD_COLOR).astype(np.float32)
    image = cv2.resize(image, (1280, 720))
    raw_image = image.copy()
    image = image / 255
    image = (image - mean) / std
    image =  np.transpose(image, (2, 0, 1))
    image = np.expand_dims(image, axis=0)
    return image, raw_image



@app.post("/predict")
async def predict(preprocess_output: tuple = Depends(preprocessing)):
    image, raw_image = preprocess_output
    result = model.run(None, {input_name: image})
    mask = result[0][0][0]
    mask = sigmoid(mask)   

    mask = (mask > 0.5).astype(np.uint8) * 255  
    mask_color = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    mask_color[mask == 255] = [0, 255, 0]   # light green
    overlay = cv2.addWeighted(raw_image.astype(np.uint8), 1.0, mask_color, 0.5, 0)
    _, img_encoded = cv2.imencode('.jpg', overlay)
    bb_image_b64 = base64.b64encode(img_encoded.tobytes()).decode("utf-8")
    return {"data": bb_image_b64}


    