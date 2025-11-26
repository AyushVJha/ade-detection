"""
Data loader for ADE Corpus V2
Handles both NER and classification tasks
"""

from datasets import load_dataset
import pandas as pd
from sklearn.model_selection import train_test_split
from collections import Counter
import numpy as np

class ADEDataLoader:
    def __init__(self):
        self.dataset = None
        self.ner_dataset = None
        self.class_dataset = None
        
    def load_ade_corpus(self):
        """Load ADE Corpus V2 from HuggingFace"""
        print("Loading ADE Corpus V2...")
        
        # Load both tasks
        self.ner_dataset = load_dataset("ade_corpus_v2", "Ade_corpus_v2_drug_ade_relation")
        self.class_dataset = load_dataset("ade_corpus_v2", "Ade_corpus_v2_classification")
        
        print(f"NER dataset loaded: {len(self.ner_dataset['train'])} train samples")
        print(f"Classification dataset loaded: {len(self.class_dataset['train'])} train samples")
        
        return self.ner_dataset, self.class_dataset
    
    def analyze_data(self):
        """Analyze dataset statistics"""
        if self.class_dataset is None:
            self.load_ade_corpus()
        
        print("\n" + "="*50)
        print("DATASET ANALYSIS")
        print("="*50)
        
        # Classification data analysis
        train_data = self.class_dataset['train']
        labels = [example['label'] for example in train_data]
        label_counts = Counter(labels)
        
        print(f"\nClassification Task:")
        print(f"  Total samples: {len(labels)}")
        print(f"  ADE present (1): {label_counts[1]} ({label_counts[1]/len(labels)*100:.1f}%)")
        print(f"  No ADE (0): {label_counts[0]} ({label_counts[0]/len(labels)*100:.1f}%)")
        print(f"  Class imbalance ratio: {label_counts[0]/label_counts[1]:.2f}:1")
        
        # NER data analysis
        ner_train = self.ner_dataset['train']
        
        # Check what columns the NER dataset actually has
        print(f"\nNER Dataset columns: {ner_train.column_names}")
        
        # Count entities differently based on dataset structure
        if 'relations' in ner_train.column_names:
            # This dataset has relations, let's analyze those
            total_relations = sum(len(example['relations']) for example in ner_train)
            print(f"\nNER Task:")
            print(f"  Total samples: {len(ner_train)}")
            print(f"  Total drug-ADE relations: {total_relations}")
            
            # Sample a few examples to see structure
            print(f"\n  Sample NER structure:")
            if len(ner_train) > 0:
                example = ner_train[0]
                print(f"    Keys: {example.keys()}")
                print(f"    Sample: {example}")
        else:
            print(f"\nNER Task:")
            print(f"  Total samples: {len(ner_train)}")
            print(f"  Dataset structure different than expected")
            print(f"  Available fields: {ner_train.column_names}")
        
        return label_counts
    def get_examples(self, n=5):
        """Get sample examples"""
        if self.class_dataset is None:
            self.load_ade_corpus()
        
        print("\n" + "="*50)
        print("SAMPLE EXAMPLES")
        print("="*50)
        
        for i in range(n):
            example = self.class_dataset['train'][i]
            label = "ADE PRESENT" if example['label'] == 1 else "NO ADE"
            print(f"\nExample {i+1}: [{label}]")
            print(f"Text: {example['text']}")
            print("-" * 50)

if __name__ == "__main__":
    # Test the data loader
    loader = ADEDataLoader()
    loader.load_ade_corpus()
    loader.analyze_data()
    loader.get_examples(5)