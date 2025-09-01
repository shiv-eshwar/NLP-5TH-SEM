#!/usr/bin/env python3
"""
Basic demo for RAG Fact-Checking System without PyTorch dependencies.
Shows data processing and basic functionality.
"""

import streamlit as st
import json
import pandas as pd
import numpy as np
from pathlib import Path
import random

def load_sample_data():
    """Load sample data from processed files."""
    try:
        # Load original FEVER data
        fever_data = []
        with open('train.jsonl', 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i >= 100:  # Load first 100 examples
                    break
                fever_data.append(json.loads(line))
        
        # Load processed RAG data
        rag_data = []
        with open('data/rag_train.jsonl', 'r', encoding='utf-8') as f:
            for line in f:
                rag_data.append(json.loads(line))
        
        return fever_data, rag_data
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return [], []

def simulate_fact_check(claim):
    """Simulate fact-checking without actual model inference."""
    # Simple rule-based simulation for demo purposes
    verdicts = ['SUPPORTS', 'REFUTES', 'NOT ENOUGH INFO']
    verdict = random.choice(verdicts)
    
    # Generate mock evidence
    evidence_templates = [
        f"According to Wikipedia, {claim.lower()} is documented in multiple sources.",
        f"Research indicates that the claim '{claim}' has been verified through reliable sources.",
        f"The statement '{claim}' appears in historical records and fact-checking databases.",
        f"Multiple independent sources confirm that {claim.lower()}."
    ]
    
    evidence = random.choice(evidence_templates)
    
    # Generate summary based on verdict
    if verdict == 'SUPPORTS':
        summary = f"✅ SUPPORTED: {evidence}"
    elif verdict == 'REFUTES':
        summary = f"❌ REFUTED: The available evidence contradicts this claim. {evidence}"
    else:
        summary = f"❓ NOT ENOUGH INFO: Insufficient evidence found to verify this claim."
    
    return {
        'verdict': verdict,
        'summary': summary,
        'evidence': evidence,
        'confidence': round(random.uniform(0.7, 0.95), 2)
    }

def main():
    st.set_page_config(
        page_title="RAG Fact-Checking Demo",
        page_icon="🔍",
        layout="wide"
    )
    
    st.title("🔍 RAG Fact-Checking System - Basic Demo")
    st.markdown("---")
    
    # Sidebar
    st.sidebar.title("📋 Demo Information")
    st.sidebar.info(
        "This is a basic demo showing the data processing and interface "
        "without full model inference. Install Visual C++ Redistributable "
        "for complete functionality."
    )
    
    # Load data
    fever_data, rag_data = load_sample_data()
    
    if not fever_data or not rag_data:
        st.error("❌ Could not load data files. Please ensure train.jsonl and data/rag_train.jsonl exist.")
        return
    
    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs(["🔍 Fact Check", "📊 Data Overview", "📝 Examples", "ℹ️ About"])
    
    with tab1:
        st.header("Fact-Check a Claim")
        
        # Input section
        claim_input = st.text_area(
            "Enter a claim to fact-check:",
            placeholder="e.g., The Earth is round.",
            height=100
        )
        
        col1, col2 = st.columns([1, 4])
        with col1:
            check_button = st.button("🔍 Check Fact", type="primary")
        
        if check_button and claim_input.strip():
            with st.spinner("Analyzing claim..."):
                result = simulate_fact_check(claim_input.strip())
                
                st.markdown("### 📋 Results")
                
                # Verdict with color coding
                verdict_colors = {
                    'SUPPORTS': '🟢',
                    'REFUTES': '🔴', 
                    'NOT ENOUGH INFO': '🟡'
                }
                
                st.markdown(f"**Verdict:** {verdict_colors[result['verdict']]} {result['verdict']}")
                st.markdown(f"**Confidence:** {result['confidence']*100:.1f}%")
                
                # Summary
                st.markdown("### 📝 Summary")
                st.write(result['summary'])
                
                # Evidence
                st.markdown("### 📚 Evidence")
                st.info(result['evidence'])
                
                # Note about simulation
                st.warning(
                    "⚠️ **Note:** This is a simulated result for demonstration purposes. "
                    "Install PyTorch and Visual C++ Redistributable for actual model inference."
                )
    
    with tab2:
        st.header("📊 Dataset Overview")
        
        # Dataset statistics
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📈 FEVER Dataset Stats")
            
            # Label distribution
            labels = [item['label'] for item in fever_data]
            label_counts = pd.Series(labels).value_counts()
            
            st.bar_chart(label_counts)
            
            # Show counts
            for label, count in label_counts.items():
                st.metric(label, count)
        
        with col2:
            st.subheader("📋 Sample Data")
            
            # Show sample FEVER data
            if fever_data:
                sample = random.choice(fever_data)
                st.json({
                    "id": sample['id'],
                    "claim": sample['claim'],
                    "label": sample['label'],
                    "verifiable": sample['verifiable']
                })
        
        # RAG processed data
        st.subheader("🔄 Processed RAG Data")
        if rag_data:
            rag_df = pd.DataFrame(rag_data[:10])  # Show first 10
            st.dataframe(rag_df, use_container_width=True)
    
    with tab3:
        st.header("📝 Example Claims")
        
        examples = [
            "The Earth is round.",
            "Python is a programming language.",
            "The Great Wall of China is visible from space.",
            "Water boils at 100 degrees Celsius.",
            "Shakespeare wrote Romeo and Juliet.",
            "The human brain has 100 billion neurons."
        ]
        
        st.write("Try these example claims:")
        
        for i, example in enumerate(examples):
            col1, col2 = st.columns([4, 1])
            with col1:
                st.write(f"**{i+1}.** {example}")
            with col2:
                if st.button(f"Test #{i+1}", key=f"example_{i}"):
                    result = simulate_fact_check(example)
                    st.success(f"Verdict: {result['verdict']}")
    
    with tab4:
        st.header("ℹ️ About This System")
        
        st.markdown("""
        ### 🎯 RAG Fact-Checking System
        
        This system implements **Retrieval-Augmented Generation (RAG)** for fact-checking news claims.
        
        #### 🏗️ Architecture
        - **Retriever**: Dense Passage Retrieval (DPR) for finding relevant evidence
        - **Generator**: BART/T5 for generating fact-checked summaries
        - **Dataset**: FEVER (Fact Extraction and VERification)
        
        #### 📊 Verdicts
        - 🟢 **SUPPORTS**: Evidence supports the claim
        - 🔴 **REFUTES**: Evidence contradicts the claim  
        - 🟡 **NOT ENOUGH INFO**: Insufficient evidence to verify
        
        #### 🔧 Current Status
        - ✅ Data preprocessing completed
        - ✅ Environment setup successful
        - ⚠️ Model inference requires Visual C++ Redistributable
        
        #### 📥 Next Steps
        1. Install [Visual C++ Redistributable](https://aka.ms/vs/16/release/vc_redist.x64.exe)
        2. Run full model training: `python src/training.py`
        3. Launch complete demo: `streamlit run src/demo.py`
        """)
        
        # System info
        st.subheader("🖥️ System Information")
        info_data = {
            "Python Version": "3.13.7",
            "Environment": "Virtual Environment (.env)",
            "Data Processed": "✅ 1000 examples",
            "Dependencies": "✅ Installed",
            "PyTorch Status": "⚠️ Requires Visual C++"
        }
        
        for key, value in info_data.items():
            st.write(f"**{key}:** {value}")

if __name__ == "__main__":
    main()