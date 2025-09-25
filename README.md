🖼️ Object Detection using Transfer Learning (Caltech101)

This project applies transfer learning with ResNet18 on the Caltech101 dataset for object classification. A frontend is included so users can upload an image and get real-time predictions from the trained model.

📂 Dataset

Dataset: Caltech101

Place the extracted folder in the project root as caltech-101/.

⚙️ Tech Stack

PyTorch – Model training

Torchvision – Pretrained ResNet18

Flask / Frontend – Upload & prediction interface

🚀 Training
python train.py

▶️ Run Frontend
python app.py


Upload an image → get predicted object label 🎉

📊 Results

Validation Accuracy:83.49%

Saved Model: cattech101_resnet18.pth
