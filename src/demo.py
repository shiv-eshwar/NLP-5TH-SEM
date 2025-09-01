import streamlit as st
import torch
import json
from pathlib import Path
import logging
from typing import Dict, List, Any
import time
from datetime import datetime

from rag_model import RAGFactChecker, create_model
from evaluation import RAGEvaluator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGFactCheckingDemo:
    """
    Interactive demo for RAG-based fact-checking system.
    """
    
    def __init__(self):
        self.model = None
        self.evaluator = None
        self.model_loaded = False
        
    @st.cache_resource
    def load_model(_self, model_path: str = None, use_pretrained: bool = True):
        """Load the RAG model (cached for performance)."""
        try:
            if use_pretrained or not model_path:
                # Use pre-trained model
                config = {
                    "model_name": "facebook/rag-sequence-nq",
                    "use_pretrained_rag": True,
                    "device": "auto"
                }
                _self.model = create_model(config)
                logger.info("Pre-trained RAG model loaded successfully")
            else:
                # Load fine-tuned model
                _self.model = create_model()
                _self.model.load_model(model_path)
                logger.info(f"Fine-tuned model loaded from {model_path}")
            
            _self.evaluator = RAGEvaluator(_self.model)
            _self.model_loaded = True
            return True
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            st.error(f"Error loading model: {e}")
            return False
    
    def predict_claim(self, claim: str, retrieve_evidence: bool = True) -> Dict[str, Any]:
        """Make prediction for a single claim."""
        if not self.model_loaded:
            return {"error": "Model not loaded"}
        
        try:
            start_time = time.time()
            
            # Get evidence if requested
            evidence = []
            if retrieve_evidence:
                evidence_list = self.model.retrieve_evidence([claim], top_k=3)
                evidence = evidence_list[0] if evidence_list else []
            
            # Generate verdict
            results = self.model.generate_verdict([claim], [evidence] if evidence else None)
            
            prediction_time = time.time() - start_time
            
            if results and "predictions" in results and results["predictions"]:
                result = results["predictions"][0]
                result["prediction_time"] = prediction_time
                result["timestamp"] = datetime.now().isoformat()
                return result
            else:
                return {"error": "No prediction generated"}
                
        except Exception as e:
            logger.error(f"Error making prediction: {e}")
            return {"error": str(e)}
    
    def batch_predict(self, claims: List[str]) -> List[Dict[str, Any]]:
        """Make predictions for multiple claims."""
        if not self.model_loaded:
            return [{"error": "Model not loaded"} for _ in claims]
        
        try:
            results = self.model.generate_verdict(claims)
            return results.get("predictions", [])
        except Exception as e:
            logger.error(f"Error in batch prediction: {e}")
            return [{"error": str(e)} for _ in claims]

def main():
    """Main Streamlit app."""
    st.set_page_config(
        page_title="RAG Fact-Checking Demo",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Initialize demo
    if 'demo' not in st.session_state:
        st.session_state.demo = RAGFactCheckingDemo()
    
    demo = st.session_state.demo
    
    # Sidebar for model configuration
    with st.sidebar:
        st.header("🔧 Model Configuration")
        
        use_pretrained = st.checkbox("Use Pre-trained Model", value=True)
        
        if not use_pretrained:
            model_path = st.text_input(
                "Model Path",
                value="models/checkpoints/final_model",
                help="Path to fine-tuned model"
            )
        else:
            model_path = None
        
        if st.button("Load Model"):
            with st.spinner("Loading model..."):
                success = demo.load_model(model_path, use_pretrained)
                if success:
                    st.success("Model loaded successfully!")
                else:
                    st.error("Failed to load model")
        
        if demo.model_loaded:
            st.success("✅ Model Ready")
        else:
            st.warning("⚠️ Model Not Loaded")
        
        st.markdown("---")
        st.header("📊 Model Info")
        if demo.model_loaded:
            st.info(f"Device: {demo.model.device}")
            st.info(f"Model Type: {'Pre-trained' if use_pretrained else 'Fine-tuned'}")
    
    # Main content
    st.title("🔍 RAG-Based Fact-Checking System")
    st.markdown("""
    This demo showcases a Retrieval-Augmented Generation (RAG) system for fact-checking news claims.
    The system retrieves relevant evidence and generates verdicts with explanations.
    """)
    
    # Tabs for different functionalities
    tab1, tab2, tab3, tab4 = st.tabs(["🔍 Single Claim", "📝 Batch Processing", "📊 Examples", "ℹ️ About"])
    
    with tab1:
        st.header("Single Claim Fact-Checking")
        
        # Input claim
        claim = st.text_area(
            "Enter a claim to fact-check:",
            value="The Boston Celtics play their home games at TD Garden.",
            height=100,
            help="Enter any factual claim you want to verify"
        )
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            retrieve_evidence = st.checkbox("Retrieve Evidence", value=True)
        
        with col2:
            if st.button("🔍 Fact-Check", type="primary", disabled=not demo.model_loaded):
                if claim.strip():
                    with st.spinner("Analyzing claim..."):
                        result = demo.predict_claim(claim, retrieve_evidence)
                    
                    if "error" in result:
                        st.error(f"Error: {result['error']}")
                    else:
                        # Display results
                        st.markdown("### 📋 Results")
                        
                        # Verdict with color coding
                        verdict = result.get("verdict", "UNKNOWN")
                        if verdict == "SUPPORTS":
                            st.success(f"**Verdict:** {verdict}")
                        elif verdict == "REFUTES":
                            st.error(f"**Verdict:** {verdict}")
                        else:
                            st.warning(f"**Verdict:** {verdict}")
                        
                        # Summary
                        st.markdown(f"**Summary:** {result.get('summary', 'No summary available')}")
                        
                        # Evidence
                        if result.get("evidence"):
                            st.markdown("**Evidence:**")
                            for i, evidence in enumerate(result["evidence"][:3], 1):
                                st.markdown(f"{i}. {evidence}")
                        
                        # Metadata
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Confidence", f"{result.get('confidence', 0):.2f}")
                        with col2:
                            st.metric("Processing Time", f"{result.get('prediction_time', 0):.2f}s")
                else:
                    st.warning("Please enter a claim to fact-check")
    
    with tab2:
        st.header("Batch Fact-Checking")
        
        # File upload
        uploaded_file = st.file_uploader(
            "Upload a file with claims (one per line)",
            type=['txt', 'csv'],
            help="Upload a text file with one claim per line"
        )
        
        # Manual input
        manual_claims = st.text_area(
            "Or enter multiple claims (one per line):",
            value="The Boston Celtics play at TD Garden.\nPython is a programming language.\nThe Earth is flat.",
            height=150
        )
        
        if st.button("🔍 Batch Fact-Check", disabled=not demo.model_loaded):
            claims = []
            
            # Process uploaded file
            if uploaded_file:
                content = uploaded_file.read().decode('utf-8')
                claims.extend([line.strip() for line in content.split('\n') if line.strip()])
            
            # Process manual input
            if manual_claims.strip():
                claims.extend([line.strip() for line in manual_claims.split('\n') if line.strip()])
            
            if claims:
                with st.spinner(f"Processing {len(claims)} claims..."):
                    results = demo.batch_predict(claims)
                
                # Display results in a table
                st.markdown("### 📊 Batch Results")
                
                data = []
                for claim, result in zip(claims, results):
                    if "error" not in result:
                        data.append({
                            "Claim": claim[:100] + "..." if len(claim) > 100 else claim,
                            "Verdict": result.get("verdict", "UNKNOWN"),
                            "Confidence": f"{result.get('confidence', 0):.2f}",
                            "Summary": result.get("summary", "No summary")[:150] + "..." if len(result.get("summary", "")) > 150 else result.get("summary", "")
                        })
                
                if data:
                    st.dataframe(data, use_container_width=True)
                    
                    # Download results
                    csv = "\n".join([f"{row['Claim']},{row['Verdict']},{row['Confidence']}" for row in data])
                    st.download_button(
                        "📥 Download Results",
                        csv,
                        "fact_check_results.csv",
                        "text/csv"
                    )
            else:
                st.warning("Please provide claims to fact-check")
    
    with tab3:
        st.header("📊 Example Claims")
        
        examples = [
            {
                "claim": "The Boston Celtics play their home games at TD Garden.",
                "expected": "SUPPORTS",
                "category": "Sports"
            },
            {
                "claim": "Nikolaj Coster-Waldau worked with the Fox Broadcasting Company.",
                "expected": "SUPPORTS",
                "category": "Entertainment"
            },
            {
                "claim": "The Earth is flat.",
                "expected": "REFUTES",
                "category": "Science"
            },
            {
                "claim": "Python was invented in 1991.",
                "expected": "SUPPORTS",
                "category": "Technology"
            },
            {
                "claim": "Shakespeare wrote 50 plays.",
                "expected": "REFUTES",
                "category": "Literature"
            }
        ]
        
        st.markdown("Try these example claims to see how the system works:")
        
        for i, example in enumerate(examples):
            with st.expander(f"Example {i+1}: {example['category']}"):
                st.markdown(f"**Claim:** {example['claim']}")
                st.markdown(f"**Expected Verdict:** {example['expected']}")
                
                if st.button(f"Test Example {i+1}", key=f"example_{i}", disabled=not demo.model_loaded):
                    with st.spinner("Processing..."):
                        result = demo.predict_claim(example['claim'])
                    
                    if "error" not in result:
                        verdict = result.get("verdict", "UNKNOWN")
                        if verdict == example['expected']:
                            st.success(f"✅ Correct! Predicted: {verdict}")
                        else:
                            st.error(f"❌ Incorrect. Expected: {example['expected']}, Got: {verdict}")
                        
                        st.markdown(f"**Summary:** {result.get('summary', 'No summary')}")
    
    with tab4:
        st.header("ℹ️ About This System")
        
        st.markdown("""
        ### 🎯 What is RAG-based Fact-Checking?
        
        This system combines **Retrieval-Augmented Generation (RAG)** with fact-checking to:
        
        1. **Retrieve** relevant evidence from a knowledge base (Wikipedia)
        2. **Generate** fact-checked summaries with verdicts
        3. **Provide** evidence citations to support decisions
        
        ### 🏗️ Architecture
        
        - **Retriever**: Dense Passage Retriever (DPR) for finding relevant evidence
        - **Generator**: BART/T5 model for generating fact-checked summaries
        - **Training**: Joint fine-tuning on FEVER dataset
        
        ### 📊 Verdicts
        
        - **SUPPORTS**: The claim is supported by evidence
        - **REFUTES**: The claim is contradicted by evidence  
        - **NOT ENOUGH INFO**: Insufficient evidence to make a determination
        
        ### 🔬 Technical Details
        
        - **Dataset**: FEVER (Fact Extraction and VERification)
        - **Model**: facebook/rag-sequence-nq (pre-trained) or fine-tuned version
        - **Evaluation**: Accuracy, Precision, Recall, F1, ROUGE scores
        
        ### 🚀 Usage Tips
        
        1. **Clear Claims**: Use specific, factual statements
        2. **Evidence Retrieval**: Enable for better context
        3. **Batch Processing**: Use for multiple claims
        4. **Confidence Scores**: Higher scores indicate more certainty
        """)
        
        st.markdown("---")
        st.markdown("**Built with:** Streamlit, Transformers, PyTorch, FAISS")

if __name__ == "__main__":
    main()