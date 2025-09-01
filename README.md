# 🔍 RAG-Based Fact-Checking System

**A production-ready Retrieval-Augmented Generation (RAG) system for automated fact-checking using the FEVER dataset.**

This system combines state-of-the-art retrieval and generation models to verify claims against a knowledge base, providing both a complete training pipeline and an interactive web interface.

## ✨ Features

- 🚀 **End-to-end fact-checking pipeline** with RAG architecture
- 📊 **Comprehensive evaluation metrics** (accuracy, precision, recall, F1)
- 🌐 **Interactive web demo** with Streamlit
- 🔧 **Easy setup** with automated dependency management
- 📈 **Training visualization** with Weights & Biases integration
- 🎯 **FEVER dataset integration** with preprocessing pipeline

## 🏗️ Architecture

```
Input Claim → Retriever (DPR) → Evidence → Generator (BART) → Verdict + Summary
```

### Core Components
1. **Data Preprocessing**: Converts FEVER format to RAG training format
2. **RAG Model**: Combines retrieval and generation components
3. **Training Pipeline**: Joint fine-tuning of retriever + generator
4. **Evaluation System**: Comprehensive metrics for fact-checking
5. **Demo Interface**: Interactive Streamlit application

## 📁 Project Structure

```
NLP/
├── data/                    # Dataset files
│   ├── train.jsonl         # Original FEVER training data
│   └── rag_train.jsonl     # Processed RAG format data
├── src/                     # Source code
│   ├── data_preprocessing.py # FEVER to RAG format conversion
│   ├── rag_model.py        # RAG model implementation
│   ├── training.py         # Training pipeline
│   ├── evaluation.py       # Evaluation metrics
│   └── demo.py             # Streamlit demo interface
├── models/                  # Model checkpoints
│   └── checkpoints/        # Training checkpoints
├── results/                 # Evaluation results
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## 🚀 Quick Start

### Prerequisites
- **Python 3.8+** (Python 3.9+ recommended)
- **8GB+ RAM** (16GB recommended for training)
- **CUDA-compatible GPU** (optional, CPU training supported)
- **Microsoft Visual C++ Redistributable** (Windows only)

### 📦 Installation

#### Option 1: Automated Setup (Recommended)

1. **Download/Clone the project** to your local machine

2. **Run the automated setup**:
```bash
# Navigate to project directory
cd path/to/rag-fact-checking

# Run automated setup (installs dependencies, downloads NLTK data)
python setup.py
```

#### Option 2: Manual Setup

1. **Create virtual environment** (recommended):
```bash
# Create virtual environment
python -m venv .env

# Activate virtual environment
# Windows:
.env\Scripts\activate
# Linux/Mac:
source .env/bin/activate
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Download NLTK data**:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

#### Windows-Specific Setup

If you encounter PyTorch-related errors on Windows:

1. **Install Microsoft Visual C++ Redistributable**:
   - Download: https://aka.ms/vs/16/release/vc_redist.x64.exe
   - Install and restart your system

2. **Install CPU-only PyTorch** (if no GPU):
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### 🎯 Usage

#### 1. Data Preprocessing
Convert FEVER dataset to RAG format:
```bash
python src/data_preprocessing.py
```
**Output**: `data/rag_train.jsonl` with processed training data

#### 2. Model Training
Train the RAG fact-checking model:
```bash
python src/training.py
```
**Output**: Trained model checkpoints in `models/checkpoints/`

#### 3. Model Evaluation
Evaluate model performance:
```bash
python src/evaluation.py
```
**Output**: Evaluation metrics and results in `results/`

#### 4. Interactive Demo
Launch the web interface:
```bash
streamlit run src/demo.py
```
**Access**: Open http://localhost:8501 in your browser

#### 5. Basic Demo (No PyTorch Required)
For systems without PyTorch support:
```bash
streamlit run demo_basic.py
```

## 📊 Dataset Information

### FEVER Dataset

The FEVER (Fact Extraction and VERification) dataset contains:
- **145,449 training examples**
- **Claims**: Natural language statements
- **Labels**: SUPPORTS, REFUTES, NOT ENOUGH INFO
- **Evidence**: Wikipedia sentence references

### Sample Data Format

**Original FEVER format**:
```json
{
  "id": 75397,
  "verifiable": "VERIFIABLE",
  "label": "SUPPORTS",
  "claim": "Nikolaj Coster-Waldau worked with the Fox Broadcasting Company.",
  "evidence": [[[92206, 104971, "Nikolaj_Coster-Waldau", 7]]]
}
```

**Converted RAG format**:
```json
{
  "input": "Nikolaj Coster-Waldau worked with the Fox Broadcasting Company.",
  "target": "SUPPORTED: The claim is supported by evidence. Evidence from Nikolaj Coster-Waldau",
  "label": "SUPPORTS",
  "id": "75397"
}
```

## ⚙️ Configuration

### Model Configuration
Adjust settings in `src/rag_model.py`:
```python
# Model parameters
MODEL_NAME = "facebook/rag-token-nq"  # RAG model variant
RETRIEVER_MODEL = "facebook/dpr-ctx_encoder-single-nq-base"
GENERATOR_MODEL = "facebook/bart-large"
MAX_LENGTH = 512  # Maximum sequence length
```

### Training Configuration
Modify parameters in `src/training.py`:
```python
# Training hyperparameters
LEARNING_RATE = 1e-5
BATCH_SIZE = 4  # Adjust based on GPU memory
NUM_EPOCHS = 3
WARMUP_STEPS = 500
```

### Data Processing
Configure dataset in `src/data_preprocessing.py`:
```python
# Dataset parameters
MAX_EXAMPLES = 1000  # Set to None for full dataset
MAX_CLAIM_LENGTH = 512
MAX_EVIDENCE_LENGTH = 256
```

## 📊 Expected Results

### Performance Metrics
After training, you should expect:

- **Accuracy**: 75-85% on FEVER test set
- **Precision**: 80-90% for SUPPORTS/REFUTES classes
- **Recall**: 70-85% across all classes
- **F1-Score**: 75-85% macro average

### System Performance
- **Training Time**: 2-4 hours on GPU, 8-12 hours on CPU
- **Model Size**: ~1.5GB for saved checkpoints
- **Inference Speed**: 1-2 seconds per claim (GPU), 3-5 seconds (CPU)
- **Memory Usage**: 4-8GB during training, 2-4GB during inference

## 🔬 Technical Details

### Model Architecture
- **Retriever**: DPR (Dense Passage Retrieval) for evidence retrieval
- **Generator**: BART for claim verification and explanation generation
- **Integration**: RAG framework combining retrieval and generation
- **Knowledge Base**: Wikipedia passages from FEVER dataset

### Training Strategy
- **Joint Training**: End-to-end optimization of retrieval and generation
- **Loss Function**: Cross-entropy for classification + generation loss
- **Optimization**: AdamW with cosine learning rate scheduling
- **Regularization**: Dropout, gradient clipping, early stopping

### Evaluation Framework
- **Classification Metrics**: Accuracy, Precision, Recall, F1-score
- **Generation Quality**: BLEU, ROUGE scores for explanations
- **Retrieval Performance**: Top-k accuracy for evidence retrieval
- **Error Analysis**: Confusion matrices and failure case analysis

## 🔍 Example Usage

### Python API

```python
from src.rag_model import create_model

# Load model
model = create_model()

# Fact-check a claim
claim = "The Boston Celtics play at TD Garden."
result = model.generate_verdict([claim])

print(f"Verdict: {result['predictions'][0]['verdict']}")
print(f"Summary: {result['predictions'][0]['summary']}")
```

### Command Line

```bash
# Process single claim
python -c "from src.rag_model import create_model; model = create_model(); print(model.generate_verdict(['The Earth is round']))"
```

## 🛠️ Troubleshooting

### Common Issues & Solutions

#### Installation Issues

**Problem**: `ModuleNotFoundError` or import errors
```bash
# Solution: Ensure virtual environment is activated
.env\Scripts\activate  # Windows
source .env/bin/activate  # Linux/Mac

# Reinstall dependencies
pip install -r requirements.txt
```

**Problem**: PyTorch `c10.dll` error on Windows
```bash
# Solution: Install Visual C++ Redistributable
# Download: https://aka.ms/vs/16/release/vc_redist.x64.exe

# Or use CPU-only PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

#### Training Issues

**Problem**: CUDA Out of Memory
```python
# Solution: Reduce batch size in src/training.py
BATCH_SIZE = 2  # or 1 for very limited memory

# Enable gradient accumulation
accumulation_steps = 4
```

**Problem**: Slow training on CPU
```python
# Solution: Reduce dataset size for testing
MAX_EXAMPLES = 100  # in src/data_preprocessing.py

# Use smaller model
MODEL_NAME = "facebook/rag-token-base"  # instead of large
```

#### Demo Issues

**Problem**: Streamlit won't start
```bash
# Solution: Check if port is available
netstat -an | findstr :8501

# Use different port
streamlit run src/demo.py --server.port 8502
```

**Problem**: Demo shows errors
```bash
# Solution: Use basic demo without PyTorch
streamlit run demo_basic.py
```

### Performance Optimization

1. **For Limited Resources**:
   - Use `demo_basic.py` for demonstration
   - Reduce `MAX_EXAMPLES` in preprocessing
   - Use CPU-only PyTorch installation

2. **For Better Performance**:
   - Install CUDA-enabled PyTorch
   - Increase batch size if memory allows
   - Use mixed precision training

3. **For Production**:
   - Train on full dataset (`MAX_EXAMPLES = None`)
   - Use larger model variants
   - Implement model quantization

## 🧪 Testing Your Installation

Run the basic environment test:
```bash
python test_basic.py
```

This will verify:
- ✅ All dependencies are properly installed
- ✅ Data files are accessible
- ✅ Basic functionality works
- ⚠️ PyTorch status (may require Visual C++ on Windows)

## 📈 Monitoring & Logging

The system includes comprehensive logging:

- **Training Progress**: Real-time loss and metrics
- **Weights & Biases**: Optional experiment tracking
- **Evaluation Results**: Detailed performance reports
- **Error Logging**: Comprehensive error tracking

## 🔄 Workflow Summary

1. **Setup**: Run `python setup.py` or manual installation
2. **Preprocess**: `python src/data_preprocessing.py`
3. **Train**: `python src/training.py`
4. **Evaluate**: `python src/evaluation.py`
5. **Demo**: `streamlit run src/demo.py`

## 📚 References & Citations

- **RAG**: [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
- **FEVER**: [FEVER: a Large-scale Dataset for Fact Extraction and VERification](https://arxiv.org/abs/1803.05355)
- **DPR**: [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906)
- **BART**: [BART: Denoising Sequence-to-Sequence Pre-training](https://arxiv.org/abs/1910.13461)

## 🤝 Contributing

We welcome contributions! Areas for improvement:
- Additional evaluation metrics
- Support for other fact-checking datasets
- Model optimization and quantization
- Enhanced web interface features

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📞 Support

For questions, issues, or contributions:
- 🐛 **Bug Reports**: Open an issue with detailed error logs
- 💡 **Feature Requests**: Describe your use case and requirements
- 📖 **Documentation**: Help improve setup and usage guides
- 🔧 **Technical Support**: Include system specs and error messages

---

**🎉 Ready to start fact-checking? Follow the Quick Start guide above!**