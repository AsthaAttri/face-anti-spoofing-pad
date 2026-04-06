#  Face Presentation Attack Detection (Anti-Spoofing)

A real-time face anti-spoofing system that distinguishes between real (live) faces and fake (spoofed) faces using deep learning. Built as part of preparation for research in biometric security and presentation attack detection (PAD).

## Features

- Real-time webcam face anti-spoofing
- Classifies faces as REAL  or FAKE 
- Custom dataset collection pipeline
- Fine-tuned MobileNetV2 on self-collected data
- GPU accelerated (CUDA supported)
- Detects print attacks and replay attacks

##  Tech Stack

- Python 3.13
- PyTorch
- OpenCV
- MobileNetV2 (Transfer Learning)
- CUDA (NVIDIA GeForce RTX 3050)

##  Project Structure
face-anti-spoofing-pad/
│
├── main.py                 # Real-time webcam anti-spoofing
├── train.py                # Model training script
├── collect_data.py         # Dataset collection via webcam
├── models/
│   └── antispoofing_model.pth   # Trained model weights
├── data/
│   ├── real/               # Real face images
│   └── fake/               # Spoof face images
├── demo.png                # Sample output
└── README.md

##  Installation
```bash
# Clone the repository
git clone https://github.com/asthaattri/face-anti-spoofing-pad.git
cd face-anti-spoofing-pad

# Activate virtual environment
python -m venv cvenv
.\cvenv\Scripts\activate

# Install dependencies
pip install torch torchvision opencv-python --index-url https://download.pytorch.org/whl/cu124
```

##  Usage
```bash
# Step 1 - Collect your own dataset
python collect_data.py

# Step 2 - Train the model
python train.py

# Step 3 - Run real-time detection
python main.py
```

##  Sample Output

![Demo](demo.png)

##  How It Works

1. OpenCV detects the face in each webcam frame
2. The face is cropped and resized to 224x224
3. MobileNetV2 classifies it as REAL or FAKE
4. Result is displayed with confidence score in real time

## Limitations

- Trained on a small custom dataset — performance may vary with unseen faces
- Struggles with high-resolution, glare-free screen displays
- Production deployment would require larger, more diverse datasets
- Depth-based features (LBP, rPPG) would significantly improve robustness

## Future Improvements

- Integrate Local Binary Pattern (LBP) texture analysis
- Explore rPPG (remote photoplethysmography) based liveness detection
- Train on larger datasets like LCC-FASD or CelebA-Spoof
- Deploy as a web application

##  Author

**Astha Attri**  
B.Tech Student | Computer Vision & Biometric Security Enthusiast  
[GitHub](https://github.com/asthaattri)