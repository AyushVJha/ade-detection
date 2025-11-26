

```markdown
# ADE Detection from Clinical Notes

This repository contains a two-stage NLP pipeline for detecting Adverse Drug Events (ADEs) in clinical text using BioClinicalBERT. The project includes both ADE classification and a medical NER component for extracting relevant entities.

## Overview

The system processes raw clinical sentences, identifies whether an ADE is present, and extracts drug and symptom mentions. It is designed as a modular framework that can be integrated into larger pharmacovigilance or clinical analytics workflows.

## Key Results

- ADE Classification F1-Score: 92.4%
- ADE Classification AUC-ROC: 98.9%
- NER Entity F1-Score: 70.8%
- Dataset: ADE Corpus V2 (23,516 clinical sentences)

## Architecture

1. Named Entity Recognition using BioClinicalBERT  
2. Binary ADE classification using a fine-tuned BioClinicalBERT model

Both components operate independently and can be used separately or combined in a pipeline.

## Project Structure

```

ade-detection/
src/
data_loader.py
classifier_model.py
ner_model.py
inference.py
demo/
app.py
requirements.txt

```

## Usage

Install dependencies:

```

pip install -r requirements.txt

```

Train the models:

```

cd src
python train.py

```

Run inference:

```

python inference.py

```

Launch the demo interface:

```

cd ../demo
python app.py

```

## Technologies

PyTorch, HuggingFace Transformers, spaCy, scikit-learn, SHAP, Gradio

## License

MIT License
```

