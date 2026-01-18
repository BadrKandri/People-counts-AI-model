# 📊 Crowd Analytics Dashboard

A real-time crowd monitoring and analytics application using YOLO object detection models, optimized for both aerial drone footage and ground-level surveillance.

## ✨ Features

- **Dual Scenario Support**
  - 🚁 **Drone (Air)**: Optimized for aerial footage with small object detection (VisDrone)
  - 📹 **Ground (Webcam/CCTV)**: Optimized for ground-level crowd detection (CrowdHuman)

- **Multiple Input Sources**
  - Live webcam feed
  - Video file upload
  - Image upload

- **Advanced Detection**
  - SAHI (Slicing Aided Hyper Inference) support for small objects
  - ONNX runtime optimization for CPU efficiency
  - Real-time detection and tracking

- **Analytics Dashboard**
  - Real-time crowd counting
  - Visual annotations
  - Detection confidence scores
  - Interactive Streamlit interface

## 🚀 Installation

### Prerequisites

- Python 3.8+
- pip package manager

### Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd yolo_projet
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv vn
   ```

3. **Activate the virtual environment**
   - Windows:
     ```bash
     vn\Scripts\activate
     ```
   - Linux/Mac:
     ```bash
     source vn/bin/activate
     ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Convert models to ONNX (if needed)**
   ```bash
   python optimizer.py
   ```
   This will convert the `.pt` models to `.onnx` format for optimized CPU inference.

## 📁 Project Structure

```
yolo_projet/
├── app.py                      # Main Streamlit application
├── optimizer.py                # Model conversion script (PT to ONNX)
├── requirements.txt            # Python dependencies
├── models/                     # Model directory
│   ├── visdrone_best.pt       # VisDrone YOLOv8 model (PyTorch)
│   ├── visdrone_best.onnx     # VisDrone model (ONNX)
│   ├── crowdhuman_best.pt     # CrowdHuman YOLOv8 model (PyTorch)
│   └── crowdhuman_best.onnx   # CrowdHuman model (ONNX)
└── vn/                         # Virtual environment
```

## 🎯 Usage

### Running the Application

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

### Using the Dashboard

1. **Select Scenario**
   - Choose between "Drone (Air)" or "Ground (Webcam/CCTV)"

2. **Choose Input Source**
   - For Drone: Video file or Image
   - For Ground: Webcam, Video file, or Image

3. **Configure Parameters**
   - Adjust confidence threshold
   - Enable/disable SAHI for better small object detection
   - Configure slice parameters (if using SAHI)

4. **Start Detection**
   - Upload your media or start webcam
   - View real-time detections and analytics

## 🔧 Configuration

### Model Parameters

- **VisDrone Model**: Optimized for small objects in aerial footage
  - Default confidence: 0.3
  - SAHI enabled by default
  
- **CrowdHuman Model**: Optimized for dense crowd detection
  - Default confidence: 0.45
  - SAHI optional

### SAHI Parameters

- **Slice Height**: 640px (adjustable)
- **Slice Width**: 640px (adjustable)
- **Overlap Ratio**: 0.2 (adjustable)

## 📦 Dependencies

- `streamlit` - Web interface
- `opencv-python` - Image/video processing
- `ultralytics` - YOLO implementation
- `sahi` - Slicing aided inference
- `torch` - PyTorch framework
- `numpy` - Numerical operations
- `Pillow` - Image handling
- `pandas` - Data manipulation
- `matplotlib` - Visualization

See [requirements.txt](requirements.txt) for complete list.

## 🛠️ Model Optimization

The project includes `optimizer.py` which converts PyTorch models (.pt) to ONNX format (.onnx) for:
- Faster CPU inference
- Cross-platform compatibility
- Reduced memory footprint

Run the optimizer after obtaining new models:
```bash
python optimizer.py
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) - Object detection framework
- [SAHI](https://github.com/obss/sahi) - Slicing aided hyper inference
- [Streamlit](https://streamlit.io/) - Web application framework
- VisDrone Dataset
- CrowdHuman Dataset

## 📧 Contact

For questions or support, please open an issue in the repository.

---

Made with ❤️ for crowd analytics and monitoring
