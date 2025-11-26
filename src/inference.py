"""
Combined inference pipeline for ADE detection
Combines NER + Classification models
"""

from ner_model import NERModel
from classifier_model import ADEClassifier

class ADEDetectionSystem:
    def __init__(self, ner_model_path="../models/ner_model", 
                 classifier_path="../models/classifier_model"):
        print("Initializing ADE Detection System...")
        
        # Load models
        self.ner_model = NERModel()
        self.ner_model.load_trained_model(ner_model_path)
        
        self.classifier = ADEClassifier()
        self.classifier.load_trained_model(classifier_path)
        
        print("System ready!")
    
    def detect_ade(self, text):
        """
        Detect adverse drug events in clinical text
        
        Args:
            text (str): Clinical note text
            
        Returns:
            dict: Detection results with entities and classification
        """
        # Step 1: Extract entities
        entities = self.ner_model.predict(text)
        
        # Step 2: Classify for ADE
        classification = self.classifier.predict(text)
        
        # Step 3: Combine results
        drugs = [e for e in entities if e['type'] == 'Drug']
        effects = [e for e in entities if e['type'] == 'Effect']
        
        result = {
            "text": text,
            "ade_detected": classification['prediction'] == "ADE Detected",
            "confidence": classification['confidence'],
            "drugs": drugs,
            "adverse_effects": effects,
            "all_entities": entities,
            "classification_details": classification
        }
        
        return result
    
    def detect_batch(self, texts):
        """Detect ADEs in multiple texts"""
        return [self.detect_ade(text) for text in texts]
    
    def format_output(self, result):
        """Format detection result for display"""
        output = []
        output.append("="*60)
        output.append("ADVERSE DRUG EVENT DETECTION RESULTS")
        output.append("="*60)
        output.append(f"\nText: {result['text']}")
        output.append("\n" + "-"*60)
        
        if result['ade_detected']:
            output.append(f"\n🚨 ADE DETECTED (Confidence: {result['confidence']:.2%})")
        else:
            output.append(f"\n✅ No ADE Detected (Confidence: {result['confidence']:.2%})")
        
        if result['drugs']:
            output.append(f"\n💊 Drugs Identified:")
            for drug in result['drugs']:
                output.append(f"   - {drug['text']}")
        else:
            output.append(f"\n💊 No drugs identified")
        
        if result['adverse_effects']:
            output.append(f"\n⚠️  Adverse Effects:")
            for effect in result['adverse_effects']:
                output.append(f"   - {effect['text']}")
        else:
            output.append(f"\n⚠️  No adverse effects identified")
        
        output.append("\n" + "="*60)
        
        return "\n".join(output)

if __name__ == "__main__":
    # Initialize system
    system = ADEDetectionSystem()
    
    # Test cases
    test_cases = [
        "Patient experienced severe nausea and vomiting after taking aspirin for headache. Symptoms resolved after discontinuation.",
        "Patient was prescribed metformin 500mg twice daily for diabetes management. Blood glucose levels improved.",
        "Developed acute liver failure following initiation of isoniazid therapy for tuberculosis treatment.",
        "Started on lisinopril 10mg daily for hypertension. Blood pressure well controlled.",
        "Patient complained of muscle pain and weakness after starting atorvastatin. CK levels elevated at 2000 U/L.",
    ]
    
    print("\n" + "="*60)
    print("TESTING ADE DETECTION SYSTEM")
    print("="*60)
    
    for i, text in enumerate(test_cases, 1):
        print(f"\n\nTest Case {i}:")
        result = system.detect_ade(text)
        print(system.format_output(result))