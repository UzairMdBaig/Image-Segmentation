# 🛣 Lane Segmentor

Lane Segmentor is a web application for **lane detection and segmentation** using a pretrained **UNet model exported to ONNX**. It provides a **FastAPI backend** for model inference and a **React frontend** for uploading images and visualizing results. Both services are **containerized using Docker** and orchestrated with Docker Compose.

---

## Features

- Upload images via the web interface for lane segmentation.
- Uses a **UNet model** trained on preprocessed lane images.
- Returns **overlayed lane masks** as base64-encoded images.
- Fully containerized with **Docker** for easy deployment.
- CORS enabled to allow frontend-backend communication.

---

## 📂 Project Structure (Highlighting main folders/ files)
```plaintext
LaneSegmentor/
├─ API/
│ ├─ main.py # FastAPI backend
│ ├─ model/
│ │ └─ unet_lane.onnx # Pretrained ONNX model
│ └─ Dockerfile
├─ frontend/
│ ├─ App.jsx
│ ├─ Input.jsx
│ ├─ package.json
| ├─ nginx.conf
│ └─ Dockerfile
├─ docker-compose.yml
├─ README.md
```
## 📊 Model Training and Export

- Model implemented in PyTorch: UNet with DoubleConv blocks.
- Dataset split: 80% training, 20% validation.
- Loss: combined BCE + Dice loss.
- Checkpoint saved on best validation IoU.
- Exported to ONNX:
```python
torch.onnx.export(
    model,
    dummy_input,
    "unet_lane.onnx",
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    opset_version=11
)
```

---

## ▶️ Running the Project

**1. Clone the repository**
```bash
git clone https://github.com/your-username/Image-Segmentation.git
cd Image-Segmentation
```

**2. Build and run with Docker Compose**
```bash
docker-compose up --build
```

**3. Access the frontend**
```bash
👉 http://localhost:40
```

---

## 🌐 API Endpoints

**POST /predict**

- **Input**: Image file (multipart/form-data)

- **Output**: JSON object containing:
  ```json
  {
    "data": "<base64-encoded JPEG image with lane overlay>"
  }
  ```

  ---


  ## 🛠 Tech Stack

- **Backend**: FastAPI, ONNX Runtime, OpenCV, NumPy
- **Frontend**: React, Tailwind CSS, Typewriter-effect
- **Proxy / Server**: Nginx
- **Containerization & Orchestration**: Docker, Docker Compose
- **Model Training**: PyTorch, Albumentations, scikit-learn (for any preprocessing/augmentation pipelines)

