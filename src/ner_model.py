"""
Named Entity Recognition model for extracting drugs and adverse effects
Uses BioClinicalBERT fine-tuned for token classification
Converts ADE Corpus V2 drug-effect annotations to BIO tagging
"""
from sklearn.model_selection import train_test_split
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification
)
from datasets import load_dataset, Dataset
import numpy as np
from seqeval.metrics import f1_score, precision_score, recall_score, classification_report
import json
from tqdm import tqdm

class NERModel:
    def __init__(self, model_name="emilyalsentzer/Bio_ClinicalBERT"):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = None
        # BIO tagging: O, B-Drug, I-Drug, B-Effect, I-Effect
        self.label_list = ['O', 'B-Drug', 'I-Drug', 'B-Effect', 'I-Effect']
        self.id2label = {i: label for i, label in enumerate(self.label_list)}
        self.label2id = {label: i for i, label in enumerate(self.label_list)}
        
    def convert_to_bio_tags(self, text, drug, effect, indexes):
        """
        Convert character-level annotations to BIO token tags
        
        Args:
            text: The full text
            drug: Drug name
            effect: Effect name
            indexes: Character positions of drug and effect
            
        Returns:
            tokens: List of tokens
            tags: List of BIO tags
        """
        # Tokenize text
        tokens = text.split()
        tags = ['O'] * len(tokens)
        
        # Create character to token mapping
        char_to_token = {}
        char_idx = 0
        for token_idx, token in enumerate(tokens):
            token_start = text.find(token, char_idx)
            token_end = token_start + len(token)
            for i in range(token_start, token_end):
                char_to_token[i] = token_idx
            char_idx = token_end
        
        # Tag drug entities
        if 'drug' in indexes and indexes['drug']['start_char']:
            for start, end in zip(indexes['drug']['start_char'], indexes['drug']['end_char']):
                # Find tokens that overlap with this span
                affected_tokens = set()
                for char_idx in range(start, end):
                    if char_idx in char_to_token:
                        affected_tokens.add(char_to_token[char_idx])
                
                # Apply BIO tagging
                affected_tokens = sorted(affected_tokens)
                if affected_tokens:
                    tags[affected_tokens[0]] = 'B-Drug'
                    for token_idx in affected_tokens[1:]:
                        tags[token_idx] = 'I-Drug'
        
        # Tag effect entities
        if 'effect' in indexes and indexes['effect']['start_char']:
            for start, end in zip(indexes['effect']['start_char'], indexes['effect']['end_char']):
                # Find tokens that overlap with this span
                affected_tokens = set()
                for char_idx in range(start, end):
                    if char_idx in char_to_token:
                        affected_tokens.add(char_to_token[char_idx])
                
                # Apply BIO tagging
                affected_tokens = sorted(affected_tokens)
                if affected_tokens:
                    tags[affected_tokens[0]] = 'B-Effect'
                    for token_idx in affected_tokens[1:]:
                        tags[token_idx] = 'I-Effect'
        
        return tokens, tags

    def load_data(self):
        """Load and convert ADE NER dataset to BIO format"""
        print("Loading ADE NER dataset...")
        dataset = load_dataset("ade_corpus_v2", "Ade_corpus_v2_drug_ade_relation")

        # Check available splits
        print(f"Available splits: {dataset.keys()}")

        # Use train split and create our own test split
        all_data = dataset['train']

        print("Converting to BIO format...")

        def convert_example(example):
            tokens, tags = self.convert_to_bio_tags(
                example['text'],
                example['drug'],
                example['effect'],
                example['indexes']
            )
            return {
                'tokens': tokens,
                'ner_tags': [self.label2id[tag] for tag in tags]
            }

        # Convert all examples
        converted_data = []
        for example in tqdm(all_data, desc="Processing examples"):
            try:
                converted = convert_example(example)
                if len(converted['tokens']) > 0:  # Skip empty
                    converted_data.append(converted)
            except Exception as e:
                continue  # Skip problematic examples

        print(f"\nTotal converted examples: {len(converted_data)}")

        # Split into train/test (80/20)
        from sklearn.model_selection import train_test_split
        train_data, test_data = train_test_split(
            converted_data, 
            test_size=0.2, 
            random_state=42
        )

        # Create datasets
        train_dataset = Dataset.from_dict({
            'tokens': [x['tokens'] for x in train_data],
            'ner_tags': [x['ner_tags'] for x in train_data]
        })

        test_dataset = Dataset.from_dict({
            'tokens': [x['tokens'] for x in test_data],
            'ner_tags': [x['ner_tags'] for x in test_data]
        })

        print(f"\nDataset splits:")
        print(f"  Train samples: {len(train_dataset)}")
        print(f"  Test samples: {len(test_dataset)}")

        # Show example
        print(f"\nExample conversion:")
        example = train_dataset[0]
        print(f"  Tokens: {example['tokens']}")
        print(f"  Tags: {[self.id2label[tag] for tag in example['ner_tags']]}")

        return {'train': train_dataset, 'test': test_dataset}

    def tokenize_and_align_labels(self, examples):
        """Tokenize and align labels with BERT tokens"""
        tokenized_inputs = self.tokenizer(
            examples["tokens"],
            truncation=True,
            is_split_into_words=True,
            padding="max_length",
            max_length=128
        )
        
        labels = []
        for i, label in enumerate(examples["ner_tags"]):
            word_ids = tokenized_inputs.word_ids(batch_index=i)
            label_ids = []
            previous_word_idx = None
            
            for word_idx in word_ids:
                if word_idx is None:
                    # Special token
                    label_ids.append(-100)
                elif word_idx != previous_word_idx:
                    # First token of a word
                    label_ids.append(label[word_idx])
                else:
                    # Continuation of a word
                    label_ids.append(-100)
                previous_word_idx = word_idx
            
            labels.append(label_ids)
        
        tokenized_inputs["labels"] = labels
        return tokenized_inputs
    
    def compute_metrics(self, eval_preds):
        """Compute NER metrics"""
        predictions, labels = eval_preds
        predictions = np.argmax(predictions, axis=2)
        
        # Remove ignored index (special tokens)
        true_predictions = [
            [self.label_list[p] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]
        true_labels = [
            [self.label_list[l] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]
        
        # Calculate metrics
        precision = precision_score(true_labels, true_predictions)
        recall = recall_score(true_labels, true_predictions)
        f1 = f1_score(true_labels, true_predictions)
        
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    
    def train(self, output_dir="../models/ner_model", num_epochs=3):
        """Train NER model"""
        print("\n" + "="*50)
        print("TRAINING NER MODEL")
        print("="*50)
        
        # Load data
        dataset = self.load_data()
        
        # Tokenize
        print("\nTokenizing dataset...")
        tokenized_dataset = {}
        for split in ['train', 'test']:
            tokenized_dataset[split] = dataset[split].map(
                self.tokenize_and_align_labels,
                batched=True,
                remove_columns=dataset[split].column_names
            )
        
        # Load model
        print(f"\nLoading {self.model_name}...")
        self.model = AutoModelForTokenClassification.from_pretrained(
            self.model_name,
            num_labels=len(self.label_list),
            id2label=self.id2label,
            label2id=self.label2id
        )
        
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
        # Data collator
        data_collator = DataCollatorForTokenClassification(
            tokenizer=self.tokenizer
        )
        
        # Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=tokenized_dataset["train"],
            eval_dataset=tokenized_dataset["test"],
            data_collator=data_collator,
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
        print(f"  Precision: {results['eval_precision']:.4f}")
        print(f"  Recall: {results['eval_recall']:.4f}")
        print(f"  F1-Score: {results['eval_f1']:.4f}")
        
        # Save model
        print(f"\nSaving model to {output_dir}...")
        trainer.save_model(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        
        # Save label mappings
        with open(f"{output_dir}/label_mappings.json", "w") as f:
            json.dump({
                "label_list": self.label_list,
                "id2label": self.id2label,
                "label2id": self.label2id
            }, f, indent=2)
        
        print("\nNER model training complete!")
        return results
    
    def load_trained_model(self, model_path="../models/ner_model"):
        """Load trained model"""
        print(f"Loading NER model from {model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForTokenClassification.from_pretrained(model_path)
        
        # Load label mappings
        with open(f"{model_path}/label_mappings.json", "r") as f:
            mappings = json.load(f)
            self.label_list = mappings["label_list"]
            self.id2label = {int(k): v for k, v in mappings["id2label"].items()}
            self.label2id = mappings["label2id"]
        
        self.model.eval()
        print("NER model loaded!")
    
    def predict(self, text):
        """Predict entities in text"""
        # Move model to CPU for inference (simpler)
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
        
        # Move inputs to same device as model
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Predict
        with torch.no_grad():
            outputs = self.model(**inputs)
            predictions = torch.argmax(outputs.logits, dim=-1)
        
        # Convert to labels
        tokens = self.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        labels = [self.id2label[p.item()] for p in predictions[0]]
        
        # Extract entities
        entities = []
        current_entity = None
        current_type = None
        
        for token, label in zip(tokens, labels):
            if token in ['[CLS]', '[SEP]', '[PAD]']:
                continue
            
            if label.startswith('B-'):
                # Start of new entity
                if current_entity:
                    entities.append({
                        "text": current_entity,
                        "type": current_type
                    })
                current_entity = token.replace('##', '')
                current_type = label[2:]  # Remove 'B-'
            elif label.startswith('I-') and current_entity:
                # Continuation of entity
                current_entity += token.replace('##', '')
            else:
                # Outside entity
                if current_entity:
                    entities.append({
                        "text": current_entity,
                        "type": current_type
                    })
                current_entity = None
                current_type = None
        
        # Add last entity if exists
        if current_entity:
            entities.append({
                "text": current_entity,
                "type": current_type
            })
        
        return entities

if __name__ == "__main__":
    # Train NER model
    ner = NERModel()
    results = ner.train(num_epochs=3)
    
    # Test prediction
    print("\n" + "="*50)
    print("TESTING NER MODEL")
    print("="*50)
    
    test_texts = [
        "Patient experienced severe nausea after taking aspirin for headache.",
        "Intravenous azithromycin-induced ototoxicity.",
        "Developed liver damage after starting atorvastatin treatment.",
    ]
    
    for text in test_texts:
        entities = ner.predict(text)
        print(f"\nInput: {text}")
        print(f"Extracted Entities:")
        for entity in entities:
            print(f"  - {entity['text']} ({entity['type']})")