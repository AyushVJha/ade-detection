"""
Interactive Gradio demo for ADE detection
"""

import sys
sys.path.append('../src')

import gradio as gr
from inference import ADEDetectionSystem

# Initialize system
print("Loading ADE Detection System...")
system = ADEDetectionSystem(
    ner_model_path="../models/ner_model",
    classifier_path="../models/classifier_model"
)
print("System loaded!")

def highlight_entities(text, entities):
    """Highlight entities in text"""
    highlighted = text
    
    # Sort entities by length (reverse to maintain indices)
    sorted_entities = sorted(entities, key=lambda x: len(x['text']), reverse=True)
    
    for entity in sorted_entities:
        entity_text = entity['text']
        entity_type = entity['type']
        
        if entity_type == 'Drug':
            replacement = f"**[{entity_text}]DRUG**"
        else:  # Effect
            replacement = f"**[{entity_text}]EFFECT**"
        
        # Only replace first occurrence to avoid issues
        highlighted = highlighted.replace(entity_text, replacement, 1)
    
    return highlighted

def detect_ade(text):
    """Process text and return results"""
    if not text.strip():
        return "Please enter some text", "", "", "", ""
    
    try:
        # Get prediction
        result = system.detect_ade(text)
        
        # Format prediction
        if result['ade_detected']:
            prediction = "**ADE DETECTED**"
            confidence = f"**Confidence:** {result['confidence']:.1%}"
        else:
            prediction = "**No ADE Detected**"
            confidence = f"**Confidence:** {result['confidence']:.1%}"
        
        # Format entities
        drugs_found = "\n".join([f"{d['text']}" for d in result['drugs']]) if result['drugs'] else "No drugs identified"
        effects_found = "\n".join([f"{e['text']}" for e in result['adverse_effects']]) if result['adverse_effects'] else "No adverse effects identified"
        
        # Highlight text
        highlighted_text = highlight_entities(text, result['all_entities'])
        
        return prediction, confidence, drugs_found, effects_found, highlighted_text
    
    except Exception as e:
        return f"Error: {str(e)}", "", "", "", ""

# Example inputs
examples = [
    ["Patient experienced severe nausea and vomiting after taking aspirin for headache. Symptoms resolved after discontinuation."],
    ["Patient was prescribed metformin 500mg twice daily for diabetes management. Blood glucose levels improved significantly."],
    ["Developed acute liver failure following initiation of isoniazid therapy for tuberculosis treatment. Liver enzymes elevated."],
    ["Started on lisinopril 10mg daily for hypertension. Blood pressure well controlled at 120/80 mmHg."],
    ["Patient complained of severe muscle pain and weakness after starting atorvastatin. Creatine kinase levels elevated at 2000 U/L. Medication discontinued."],
]

# Create Gradio interface
demo = gr.Blocks(title="Adverse Drug Event Detection")

with demo:
    gr.Markdown(
        """
        #  Adverse Drug Event Detection System
        
        This AI system analyzes clinical notes to detect adverse drug events (ADEs) using:
        - **BioClinicalBERT** for medical text understanding
        - **Named Entity Recognition** to extract drugs and symptoms
        - **Binary Classification** to determine if an ADE occurred
        
        ### How to use:
        1. Enter or paste a clinical note in the text box below
        2. Click "Analyze for ADEs"
        3. Review the detected drugs, adverse effects, and highlighted text
        
        ---
        """
    )
    
    with gr.Row():
        with gr.Column():
            input_text = gr.Textbox(
                label="Clinical Note",
                placeholder="Enter clinical text here...\n\nExample: Patient experienced nausea after taking aspirin.",
                lines=8
            )
            
            analyze_btn = gr.Button("🔍 Analyze for ADEs", variant="primary")
            
            gr.Markdown("### Example Cases:")
            gr.Examples(
                examples=examples,
                inputs=input_text,
            )
        
        with gr.Column():
            prediction_output = gr.Markdown(label="Prediction")
            confidence_output = gr.Markdown(label="Confidence")
            
            gr.Markdown("---")
            
            drugs_output = gr.Textbox(label=" Drugs Identified", lines=3)
            effects_output = gr.Textbox(label=" Adverse Effects Identified", lines=3)
            
            gr.Markdown("---")
            
            highlighted_output = gr.Markdown(label="Highlighted Text")
    
    gr.Markdown(
        """
        ---
        ### Results Summary
        - **NER Model F1-Score**: 70.75%
        - **Classifier F1-Score**: 92.4%
        - **AUC-ROC**: 98.87%
        
        ### Legend
        -  **DRUG** = Medication mentioned
        -  **EFFECT** = Adverse effect/symptom
        
        **Note:** This is a research prototype. Always consult healthcare professionals for medical decisions.
        """
    )
    
    # Connect button to function
    analyze_btn.click(
        fn=detect_ade,
        inputs=input_text,
        outputs=[prediction_output, confidence_output, drugs_output, effects_output, highlighted_output]
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True  # Creates public link
    )