# 😴 Non-Invasive Elderly Health Risk Prediction via Sleep Behaviour Analysis

A deep-learning system that **monitors elderly people while they sleep and flags health risks**. The person does not wear cuffs or sensors on the body, and no hospital stay is needed. Two models work together. One watches the **eyes** through a camera. The other reads **heart rate and blood oxygen** from a pulse oximeter. Both run on edge devices, so raw video and body signals stay on the device.

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX_Runtime-005CED?style=flat-square&logo=onnx&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?style=flat-square&logo=google&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)

## Results

| Module | Model | Data | Test accuracy |
|---|---|---|---|
| 👁️ Vision | MobileNetV2 eye-state classifier (open / closed) | MRL Eye Dataset | **98.38%** (precision and recall 0.98) |
| 💓 Sensory | LSTM over a 10-step window of 7 sensor features | MAX30105 pulse-oximeter recordings | **97.87%** |

## Pipeline

![Full pipeline](DL_Final_Project_Working_Directory/full_pipeline.svg)

<p align="center">
  <img src="DL_Final_Project_Working_Directory/Vision%20Module/Evaluation_Metrix/confusion_matrix_adaptive_fine_tune.png" width="45%" alt="Confusion matrix (adaptive fine-tune)"/>
  <img src="DL_Final_Project_Working_Directory/Vision%20Module/Evaluation_Metrix/Loss_Curves_all_models.png" width="45%" alt="Loss curves"/>
</p>

## Highlights
- **Live webcam demo** (`Test.py`): MediaPipe FaceMesh finds the eyes, then the MobileNetV2 ONNX model classifies each eye crop. The screen shows blink rate, head pose, microsleep alerts, and an **Attention Score from 0 to 100**.
- **Streaming sensor inference** (`inference.py`): reads live readings from a microcontroller over a serial port, or replays a recorded CSV. It checks the timing and quality of incoming readings, tracks how long each step takes, and can **inject synthetic faults** (HR spike, SpO2 drop, stuck signal…) to demonstrate how the model responds.
- Both models are exported to **ONNX** for deployment on edge devices (ESP32 + Jetson Nano).

## Quick start

```bash
cd DL_Final_Project_Working_Directory
pip install -r requirements.txt

python Test.py                                   # vision demo (webcam)
cd Sensory_Module && python inference.py --demo-anomaly   # sensory demo
```

📖 **Full documentation (folder guide, every CLI flag, re-training):** [`DL_Final_Project_Working_Directory/README.md`](DL_Final_Project_Working_Directory/README.md)

## Related
- [MobileNetV2](https://github.com/SairajBhise2005/MobileNetV2): early experiments for the vision module (YOLOv8n face detection + eye-state classifier)

---
Built by [Sairaj Bhise](https://github.com/SairajBhise2005) · [LinkedIn](https://www.linkedin.com/in/sairaj-bhise/)
