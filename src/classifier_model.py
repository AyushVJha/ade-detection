"""
Binary classifier for detecting adverse drug events
Uses BioClinicalBERT fine-tuned for sequence classification
"""
from datasets import Dataset
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
from datasets import load_dataset
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix
)
from sklearn.utils.class_weight import compute_class_weight
import json
import matplotlib.pyplot as plt
import seaborn as sns

class ADEClassifier:
    def __init__(self, model_name="emilyalsentzer/Bio_ClinicalBERT"):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = None
        self.class_weights = None
        
    def load_data(self):
        """Load classification dataset"""
        print("Loading ADE classification dataset...")
        dataset = load_dataset("ade_corpus_v2", "Ade_corpus_v2_classification")

        # Check available splits
        print(f"Available splits: {dataset.keys()}")

        # Split train into train/test (80/20)
        from sklearn.model_selection import train_test_split

        all_data = dataset['train']
        train_indices, test_indices = train_test_split(
            range(len(all_data)),
            test_size=0.2,
            random_state=42,
            stratify=[x['label'] for x in all_data]
        )

        # Create train/test splits
        from datasets import Dataset
        train_dataset = Dataset.from_dict({
            'text': [all_data[i]['text'] for i in train_indices],
            'label': [all_data[i]['label'] for i in train_indices]
        })

        test_dataset = Dataset.from_dict({
            'text': [all_data[i]['text'] for i in test_indices],
            'label': [all_data[i]['label'] for i in test_indices]
        })

        dataset = {'train': train_dataset, 'test': test_dataset}

        # Calculate class weights for imbalanced data
        train_labels = [example['label'] for example in train_dataset]
        unique_labels = np.unique(train_labels)
        self.class_weights = compute_class_weight(
            'balanced',
            classes=unique_labels,
            y=train_labels
        )
        self.class_weights = torch.FloatTensor(self.class_weights)

        print(f"Train samples: {len(train_dataset)}")
        print(f"Test samples: {len(test_dataset)}")
        print(f"Class weights: {self.class_weights.tolist()}")

        return dataset
    
    def tokenize_function(self, examples):
        """Tokenize text"""
        return self.tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=128
        )
    
    def compute_metrics(self, eval_pred):
        """Compute classification metrics"""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        
        # Calculate metrics
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, predictions, average='binary'
        )
        acc = accuracy_score(labels, predictions)
        
        # For AUC, we need probabilities
        probs = torch.softmax(torch.tensor(eval_pred.predictions), dim=1)[:, 1]
        auc = roc_auc_score(labels, probs)
        
        return {
            'accuracy': acc,
            'f1': f1,
            'precision': precision,
            'recall': recall,
            'auc_roc': auc
        }
    
    def train(self, output_dir="../models/classifier_model", num_epochs=3):
        """Train classifier"""
        print("\n" + "="*50)
        print("TRAINING ADE CLASSIFIER")
        print("="*50)
        
        # Load data
        dataset = self.load_data()
        
        # Tokenize
        # Tokenize
        print("\nTokenizing dataset...")
        tokenized_dataset = {}
        for split in ['train', 'test']:
            tokenized_dataset[split] = dataset[split].map(
                self.tokenize_function,
                batched=True,
                remove_columns=['text']
            )
        
        # Load model
        print(f"\nLoading {self.model_name}...")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=2
        )
        
        # Custom trainer with class weights
                # Custom trainer with class weights
        class WeightedTrainer(Trainer):
            def __init__(self, class_weights=None, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.class_weights = class_weights

            def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                labels = inputs.pop("labels")
                outputs = model(**inputs)
                logits = outputs.logits

                # Apply class weights
                loss_fct = torch.nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
                loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))

                return (loss, outputs) if return_outputs else loss

        # Training arguments
        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            eval_strategy="epoch",  # Changed from evaluation_strategy
            save_strategy="epoch",
            learning_rate=2e-5,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=16,
            num_train_epochs=num_epochs,
            weight_decay=0.01,
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            logging_steps=100,
            save_total_limit=2,
            fp16=True,  # Use mixed precision on A100
        )
        
        # Trainer
        trainer = WeightedTrainer(
            class_weights=self.class_weights,
            model=self.model,
            args=training_args,
            train_dataset=tokenized_dataset["train"],
            eval_dataset=tokenized_dataset["test"],
            tokenizer=self.tokenizer,
            compute_metrics=self.compute_metrics,
        )
        
        # Train
        print("\nStarting training...")
        trainer.train()
        
        # Evaluate
        print("\nEvaluating on test set...")
        results = trainer.evaluate()
        print(f"\nTest Results:")
        print(f"  Accuracy: {results['eval_accuracy']:.4f}")
        print(f"  Precision: {results['eval_precision']:.4f}")
        print(f"  Recall: {results['eval_recall']:.4f}")
        print(f"  F1-Score: {results['eval_f1']:.4f}")
        print(f"  AUC-ROC: {results['eval_auc_roc']:.4f}")
        
        # Get predictions for confusion matrix
        predictions = trainer.predict(tokenized_dataset["test"])
        pred_labels = np.argmax(predictions.predictions, axis=1)
        true_labels = predictions.label_ids
        
        # Plot confusion matrix
        self.plot_confusion_matrix(true_labels, pred_labels, output_dir)
        
        # Save model
        print(f"\nSaving model to {output_dir}...")
        trainer.save_model(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        
        # Save metrics
        with open(f"{output_dir}/metrics.json", "w") as f:
            json.dump(results, f, indent=2)
        
        print("\nClassifier training complete!")
        return results
    
    def plot_confusion_matrix(self, true_labels, pred_labels, output_dir):
        """Plot confusion matrix"""
        cm = confusion_matrix(true_labels, pred_labels)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['No ADE', 'ADE Present'],
            yticklabels=['No ADE', 'ADE Present']
        )
        plt.title('Confusion Matrix - ADE Classification')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/confusion_matrix.png", dpi=300)
        print(f"Confusion matrix saved to {output_dir}/confusion_matrix.png")
        plt.close()
    
    def load_trained_model(self, model_path="../models/classifier_model"):
        """Load trained model"""
        print(f"Loading classifier from {model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.eval()
        print("Classifier loaded!")
    
    def predict(self, text):
        """Predict ADE for text"""
        # Move model to CPU for inference
        device = torch.device("cpu")
        self.model = self.model.to(device)
        self.model.eval()
        
        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=128
        )
        
        # Move inputs to CPU
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Predict
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            prediction = torch.argmax(probs, dim=-1)
        
        return {
            "prediction": "ADE Detected" if prediction.item() == 1 else "No ADE",
            "confidence": probs[0][prediction].item(),
            "probabilities": {
                "no_ade": probs[0][0].item(),
                "ade_present": probs[0][1].item()
            }
        }
if __name__ == "__main__":
    # Train classifier
    classifier = ADEClassifier()
    results = classifier.train(num_epochs=3)
    
    # Test prediction
    print("\n" + "="*50)
    print("TESTING CLASSIFIER")
    print("="*50)
    
    test_texts = [
        "Patient experienced severe nausea after taking aspirin for headache.",
        "Patient was prescribed metformin for diabetes management.",
        "Developed liver damage after starting atorvastatin treatment.",
    ]
    
    for text in test_texts:
        result = classifier.predict(text)
        print(f"\nText: {text}")
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.2%}")