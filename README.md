

```markdown
# Adverse Drug Event (ADE) Detection from Clinical Notes

A complete NLP pipeline for identifying Adverse Drug Events in clinical text using BioClinicalBERT.  
This project includes both **Named Entity Recognition (NER)** and **binary ADE classification** components, designed for pharmacovigilance and clinical research workflows.

---

## 1. Overview

This project processes raw clinical notes and automatically identifies whether a sentence contains an adverse drug event. It further detects drug and symptom entities using a medical NER model.

The system is built for research and demonstration purposes and can be extended to full-scale medical NLP pipelines.

---

## 2. Key Results

| Task                     | Metric               | Score     |
|-------------------------|----------------------|-----------|
| ADE Classification      | F1-Score             | **92.4%** |
| ADE Classification      | AUC-ROC              | **98.9%** |
| Medical NER             | Entity F1-Score      | **70.8%** |
| Dataset                 | ADE Corpus V2        | 23,516 sentences |

---

## 3. Architecture

### **Dual-Pipeline System**

#### A. Named Entity Recognition (NER)
- Model: **BioClinicalBERT**
- Identifies:  
  - Drug names  
  - Symptoms / reactions  
  - Medical events  

#### B. ADE Binary Classifier
- Model: **BioClinicalBERT (fine-tuned)**
- Output: `ADE` or `No ADE`

This setup allows entity extraction + classification for full pharmacovigilance analysis.

---

## 4. Project Structure

```

ade-detection/
│
├── src/
│   ├── data_loader.py
│   ├── classifier_model.py
│   ├── ner_model.py
│   └── inference.py
│
├── demo/
│   └── app.py  (Gradio demo)
│
├── requirements.txt
└── README.md

````

---

## 5. Quick Start

### Install dependencies
```bash
pip install -r requirements.txt
````

### Train both NER + classifier

```bash
cd src
python train.py
```

### Run inference

```bash
python inference.py
```

### Launch the web demo

```bash
cd ../demo
python app.py
```

---

## 6. Tech Stack

* BioClinicalBERT (HuggingFace)
* PyTorch
* spaCy
* scikit-learn
* SHAP (explainability)
* Gradio (demo interface)

---

## 7. Use Cases

* Pharmacovigilance
* Clinical risk assessment
* Drug safety signal detection
* Research in medical NLP

---

## 8. License

MIT License

````
 **Readme templates for the other two projects** as well.
