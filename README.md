# Handwritten Algorithm to Python Converter

Convert handwritten algorithms (from images) to executable Python code using deep learning OCR and intelligent parsing.

## 🎯 Features

- **OCR Recognition**: CNN-RNN-CTC model trained on 82K+ handwritten algorithm images
- **Smart Parsing**: French pseudocode to Python translator
- **Web Interface**: User-friendly Streamlit application
- **High Accuracy**: Optimized for algorithmic syntax and mathematical notation
- **GPU Training**: Kaggle-ready training scripts

## 📁 Project Structure

```
├── data/
│   ├── images/         # Handwritten algorithm images
│   └── labels.csv      # Image labels
├── src/
│   ├── preprocessing/  # Image preprocessing
│   ├── ocr/           # OCR model and training
│   ├── parser/        # Pseudocode to Python converter
│   └── app/           # Streamlit web app
├── models/
│   └── checkpoints/   # Trained model weights
└── requirements.txt   # Dependencies
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone repository
git clone <your-repo-url>
cd DL

# Install dependencies
pip install -r requirements.txt
```

### 2. Train Model (on Kaggle)

```bash
# Upload your dataset to Kaggle
# Run the training notebook or script
python src/ocr/train.py
```

### 3. Run Web Application

```bash
streamlit run src/app/app.py
```

Visit `http://localhost:8501` in your browser.

## 📊 Model Architecture

- **Encoder**: CNN with 7 convolutional layers
- **Decoder**: 2-layer Bidirectional LSTM (256 hidden units)
- **Loss**: CTC (Connectionist Temporal Classification)
- **Input**: Grayscale images (64 x 512)
- **Output**: Variable-length character sequences

## 🔧 Usage Examples

### OCR Prediction

```python
from src.ocr.predict import OCRPredictor

predictor = OCRPredictor(model_path="models/checkpoints/best_model.pth")
text = predictor.predict_single("path/to/image.jpg")
print(text)
```

### Code Conversion

```python
from src.parser.algo_to_python import convert_algorithm_to_python

pseudocode = """
VAR_0 ← 10
VAR_1 ← 20
si ( VAR_0 > VAR_1 ) alors
    VAR_2 ← VAR_0
fin si
"""

python_code = convert_algorithm_to_python(pseudocode)
print(python_code)
```

## 📝 Supported Syntax

| Pseudocode (French) | Python |
|---------------------|--------|
| `VAR_0 ← 10` | `var_0 = 10` |
| `LIST_0 ← [ 1, 2, 3 ]` | `list_0 = [1, 2, 3]` |
| `si ( x > 5 ) alors ... fin si` | `if x > 5: ...` |
| `pour i dans LIST_0 faire ...` | `for i in list_0: ...` |
| `tant que ( x < 10 ) faire ...` | `while x < 10: ...` |
| `taille(LIST_0)` | `len(list_0)` |

## 🎓 Training on Kaggle

1. Create a new dataset on Kaggle with your images and labels
2. Create a new notebook
3. Enable GPU accelerator (P100 or T4)
4. Upload and run `src/ocr/train.py`
5. Download `best_model.pth` after training

Expected training time: **8-12 hours** for 50 epochs.

## 📈 Performance Metrics

- **Character Error Rate (CER)**: Target < 5%
- **Word Error Rate (WER)**: Target < 10%
- **Code Syntax Accuracy**: > 95%

## 🛠️ Development

### Preprocessing

```python
from src.preprocessing.image_preprocess import ImagePreprocessor

preprocessor = ImagePreprocessor(target_height=64, target_width=512)
processed_image = preprocessor.preprocess("image.jpg")
```

### Model Training

```python
from src.ocr.train import train_model

train_model(
    train_csv="data/train.csv",
    val_csv="data/val.csv",
    img_dir="data/images",
    output_dir="models/checkpoints",
    num_epochs=50,
    batch_size=32
)
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

MIT License - feel free to use this project for your own purposes.

## 🙏 Acknowledgments

- Dataset: 82,377 handwritten algorithm images
- Framework: PyTorch
- UI: Streamlit
- Training Platform: Kaggle GPU

## 📧 Contact

For questions or suggestions, please open an issue on GitHub.

---

**Made with ❤️ using PyTorch and Streamlit**
