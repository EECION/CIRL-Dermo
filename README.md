# CIRL: Causality-Invariant Relation Learning Framework for Dermoscopic Vascular Pattern Classification

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: CC BY-NC-ND 4.0](https://img.shields.io/badge/License-CC%20BY--NC--ND%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-nd/4.0/)

## 🏥 Overview

**CIRL-Dermo** is a novel cross-modal retrieval framework designed for geometry-driven zero-shot classification of dermoscopic vascular patterns. This framework addresses the critical challenge of accurate vascular pattern recognition in dermoscopic images, which is essential for the diagnosis and classification of various skin diseases.

### Key Innovations

- **🔬 Cross-Modal Learning**: Bridges the gap between geometric structure representations and real dermoscopic images
- **🧠 Causality-Guided Embedding**: Suppresses non-pathological style variations through Fourier amplitude intervention
- **🎯 Zero-Shot Generalization**: Achieves superior performance on previously unseen disease categories
- **📊 8-Class Vascular Classification**: Comprehensive coverage of dermoscopic vascular morphologies

## 🩺 Clinical Applications

### Vascular Pattern Classification (8 Categories)

| Pattern | Morphology | Common Diseases |
|---------|------------|----------------|
| **Dots** | Minute pinpoint vessels | Actinic keratosis, Bowen's disease, squamous cell carcinoma |
| **Clods** | Round/oval areas with well-defined borders | Hemangioma, port-wine stain, Kaposi's sarcoma |
| **Straight** | Short linear vessels | Eczema, lichen planus, transient acantholytic dermatosis |
| **Looped** | Semicircular/hairpin-like structures | Psoriasis, squamous cell carcinoma, seborrheic keratosis |
| **Curved** | Curved short linear vessels | Epidermal nevus, dysplastic nevus syndrome, malignant melanoma |
| **Serpentine** | Slightly curved linear vessels | Keratoacanthoma, basal cell carcinoma, malignant melanoma |
| **Arborizing** | Large vessels branching into fine capillaries | Basal cell carcinoma, photoaging |
| **Coiled** | Glomerular-like tightly coiled vessels | Bowen's disease, intraepidermal carcinoma, basal cell carcinoma |

## 🏗️ Architecture

CIRL framework consists of two complementary components:

### 1. Modality-Aware Relation Learning (MARL)
- Enhances semantic consistency through intra- and inter-modality proxy interactions
- Constructs cross-modal hard relation mining for robust feature alignment
- Utilizes hybrid-modality and single-modality proxies for comprehensive relation modeling

### 2. Causality-Guided Invariant Embedding (CGIE)
- Applies causal intervention through Fourier-based perturbation strategy
- Extracts stable and interpretable causal representations
- Suppresses modality-specific confounding factors while preserving semantic information

## 📊 Performance

### Benchmark Results (Leave-One-Class-Out Protocol)

| Backbone | Dimension | mAP@all | Prec@10 | Recall@100 | Hit@10 |
|----------|-----------|---------|---------|------------|--------|
| ResNet-64 | 64 | 0.43±0.03 | 0.48±0.02 | 0.46±0.01 | 0.74±0.05 |
| ResNet-512 | 512 | 0.55±0.03 | 0.60±0.03 | 0.49±0.02 | 0.81±0.04 |
| ViT-B | 768 | 0.62±0.03 | 0.66±0.03 | 0.62±0.02 | 0.86±0.04 |
| **Swin-T** | **768** | **0.69±0.04** | **0.74±0.04** | **0.74±0.02** | **0.90±0.03** |

### Ablation Study Results

| Components | mAP@all | Prec@10 | Recall@100 | Hit@10 |
|------------|---------|---------|------------|--------|
| Baseline | 0.21±0.04 | 0.24±0.03 | 0.34±0.02 | 0.43±0.07 |
| CGIE Only | 0.46±0.05 | 0.52±0.08 | 0.57±0.02 | 0.74±0.08 |
| MARL Only | 0.48±0.07 | 0.54±0.06 | 0.58±0.01 | 0.76±0.05 |
| **CIRL (Full)** | **0.69±0.04** | **0.74±0.04** | **0.74±0.02** | **0.90±0.03** |

## 🚀 Quick Start

### Prerequisites

```bash
# Python 3.11+ required
python --version

# CUDA-capable GPU recommended (RTX 4090 or equivalent)
nvidia-smi
```

### Installation

```bash
# Clone the repository
git clone https://github.com/your-username/CIRL-Dermoscopy.git
cd CIRL-Dermoscopy

# Install dependencies
pip install -r requirements.txt

# Install core requirements for minimal setup
pip install -r requirements-core.txt
```

### Dataset Preparation

```bash
# Organize your dataset as follows:
# data/
# ├── geometric/          # Geometric structure images
# │   ├── dots/
# │   ├── clods/
# │   ├── straight/
# │   ├── looped/
# │   ├── curved/
# │   ├── serpentine/
# │   ├── arborizing/
# │   └── coiled/
# └── dermoscopic/        # Real dermoscopic images
#     ├── dots/
#     ├── clods/
#     ├── straight/
#     ├── looped/
#     ├── curved/
#     ├── serpentine/
#     ├── arborizing/
#     └── coiled/
```

### Training

#### GUI Training (Recommended)
```bash
# Launch the graphical training interface
python main.py
```

#### Command Line Training
```bash
# Quick start training
python quick_start.py

# Custom configuration training
python safe_training_launcher.py --config stable_config.json
```

### Configuration

Edit `stable_config.json` to customize training parameters:

```json
{
  "config": {
    "data_path": "path/to/your/dataset",
    "backbone": "Swin-T-768",
    "batch_size": 128,
    "lr": 0.0001,
    "epochs": 50,
    "vascular_patterns": [
      "dots", "clods", "straight", "looped",
      "curved", "serpentine", "arborizing", "coiled"
    ],
    "lambda_in": 1.0,
    "lambda_cross": 1.0,
    "lambda_hybrid": 1.0,
    "lambda_single": 1.0,
    "lambda_causal": 1.0
  }
}
```

## 📁 Project Structure

```
CIRL-Dermoscopy/
├── main.py                    # GUI training application
├── quick_start.py            # Quick start script
├── stable_config.json        # Default configuration
├── requirements.txt          # Full dependencies
├── requirements-core.txt     # Core dependencies
├── core/                     # Core training modules
│   ├── training_backend.py   # Training backend
│   └── ...
├── models/                   # Model architectures
│   ├── cirl_model.py        # Main CIRL model
│   └── ...
├── utils/                    # Utility modules
│   ├── vascular_patterns.py # Vascular pattern definitions
│   ├── config_utils.py      # Configuration management
│   ├── data_utils.py        # Data loading utilities
│   └── ...
├── ui/                       # GUI components
│   ├── main_window.py       # Main training interface
│   ├── visualization_window.py # Visualization tools
│   └── ...
└── visualizations/           # Output visualizations
```

## 🔬 Technical Details

### Loss Function Components

The CIRL framework optimizes multiple loss components:

- **In-Modal Loss** (λ_in): Enhances within-modality compactness
- **Cross-Modal Loss** (λ_cross): Aligns cross-modal representations  
- **Hybrid Proxy Loss** (λ_hybrid): Modality-agnostic proxy learning
- **Single Proxy Loss** (λ_single): Modality-specific proxy learning
- **Causal Loss** (λ_causal): Causality-guided invariant embedding

### Supported Backbones

- **ResNet-64/512**: Convolutional neural networks with different embedding dimensions
- **ViT-B-768**: Vision Transformer Base with 768-dimensional embeddings
- **Swin-T-768**: Shifted Window Transformer with hierarchical attention (Recommended)

## 📈 Evaluation Protocol

The framework uses a **Leave-One-Class-Out Zero-Shot Protocol**:

1. **Training**: 7 vascular pattern classes (900 samples each)
2. **Testing**: 1 held-out class (100 geometric queries → 800 dermoscopic gallery)
3. **Metrics**: mAP@all, Prec@10, Recall@100, Hit@10
4. **Validation**: 8-fold cross-validation across all vascular patterns

## 🎯 Clinical Impact

### Diagnostic Workflow Enhancement

1. **Rapid Retrieval**: Clinicians input geometric vascular patterns
2. **Instant Matching**: System returns similar dermoscopic cases
3. **Evidence-Based Support**: Provides visual evidence for diagnosis
4. **Consistency Improvement**: Reduces inter-observer variability

### Key Benefits

- 🎯 **Zero-Shot Capability**: Handles previously unseen disease categories
- 🔍 **Interpretable Results**: Clear mapping from geometry to real images  
- ⚡ **Efficient Retrieval**: Fast similarity search in clinical settings
- 📊 **Robust Performance**: Consistent across different imaging conditions

## 📚 Citations

If you use this work in your research, please cite:

```bibtex
@article{zhou2025cirl,
  title={A Causality-Invariant Relation Learning Framework for Geometry-Driven Zero-Shot Cross-Modal Retrieval of Dermoscopic Vascular Patterns},
  author={Zhou, Yu and Dong, Yan and Wang, Jun and Shakweer, Waleid Mohamed EL-Sayed and Shakweer, Ibrahim Mohamed EL-Sayed and Hu, Zhigang and Li, Qiang},
  journal={[Journal Name]},
  year={2025}
}
```

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guidelines](CONTRIBUTING.md) for details.

### Development Setup

```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
python -m pytest tests/

# Code formatting
black . --line-length 88
flake8 . --max-line-length 88
```

## 📄 License

This project is licensed under the [Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License](http://creativecommons.org/licenses/by-nc-nd/4.0/).

[![CC BY-NC-ND 4.0](https://licensebuttons.net/l/by-nc-nd/4.0/88x31.png)](http://creativecommons.org/licenses/by-nc-nd/4.0/)

### License Terms

- ✅ **Academic research and educational use**
- ✅ **Paper review and reproduction**  
- ✅ **Citation and reference**
- ❌ **Commercial use prohibited**
- ❌ **Derivative works prohibited**
- ❌ **Other uses require written permission**

For commercial use or other permissions, please contact: dongyan@ljjtyy.com

## 📞 Contact

- **Yan Dong** - Chief Physician, Henan Provincial Sixth Construction Group Staff Hospital
  - 📧 Email: dongyan@ljjtyy.com

<div align="center">

**🔗 Links**
[Paper](https://arxiv.org/abs/xxxx) • [Demo](https://demo-link) • [Dataset](https://dataset-link) • [Documentation](https://docs-link)

**Made with ❤️ for advancing dermoscopic diagnosis through AI**

</div>