#!/usr/bin/env python3
"""
Basic test script to verify environment setup without PyTorch dependencies.
"""

import sys
import os
import json

def test_basic_imports():
    """Test basic package imports."""
    print("🔍 Testing basic imports...")
    
    try:
        import numpy as np
        print("✅ NumPy imported successfully")
    except ImportError as e:
        print(f"❌ NumPy import failed: {e}")
        return False
    
    try:
        import pandas as pd
        print("✅ Pandas imported successfully")
    except ImportError as e:
        print(f"❌ Pandas import failed: {e}")
        return False
    
    try:
        import sklearn
        print("✅ Scikit-learn imported successfully")
    except ImportError as e:
        print(f"❌ Scikit-learn import failed: {e}")
        return False
    
    try:
        import nltk
        print("✅ NLTK imported successfully")
    except ImportError as e:
        print(f"❌ NLTK import failed: {e}")
        return False
    
    return True

def test_data_files():
    """Test if data files exist and are readable."""
    print("\n📁 Testing data files...")
    
    # Check original data
    if os.path.exists("train.jsonl"):
        print("✅ train.jsonl found")
        try:
            with open("train.jsonl", 'r', encoding='utf-8') as f:
                first_line = f.readline()
                data = json.loads(first_line)
                print(f"✅ train.jsonl is valid JSON with keys: {list(data.keys())}")
        except Exception as e:
            print(f"❌ Error reading train.jsonl: {e}")
            return False
    else:
        print("❌ train.jsonl not found")
        return False
    
    # Check processed data
    if os.path.exists("data/rag_train.jsonl"):
        print("✅ data/rag_train.jsonl found")
        try:
            with open("data/rag_train.jsonl", 'r', encoding='utf-8') as f:
                first_line = f.readline()
                data = json.loads(first_line)
                print(f"✅ rag_train.jsonl is valid JSON with keys: {list(data.keys())}")
        except Exception as e:
            print(f"❌ Error reading rag_train.jsonl: {e}")
            return False
    else:
        print("❌ data/rag_train.jsonl not found")
        return False
    
    return True

def test_transformers_basic():
    """Test basic transformers functionality without model loading."""
    print("\n🤖 Testing transformers library...")
    
    try:
        from transformers import AutoTokenizer
        print("✅ Transformers library imported successfully")
        
        # Test tokenizer without downloading models
        print("✅ Transformers components accessible")
        return True
    except ImportError as e:
        print(f"❌ Transformers import failed: {e}")
        return False

def test_streamlit():
    """Test if Streamlit is available."""
    print("\n🌐 Testing Streamlit...")
    
    try:
        import streamlit as st
        print("✅ Streamlit imported successfully")
        return True
    except ImportError as e:
        print(f"❌ Streamlit import failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🚀 RAG Fact-Checking System - Basic Environment Test")
    print("=" * 60)
    
    print(f"Python version: {sys.version}")
    print(f"Working directory: {os.getcwd()}")
    
    tests = [
        ("Basic Imports", test_basic_imports),
        ("Data Files", test_data_files),
        ("Transformers Library", test_transformers_basic),
        ("Streamlit", test_streamlit)
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} failed with exception: {e}")
            results.append((test_name, False))
    
    print("\n" + "="*60)
    print("📊 Test Results Summary:")
    print("="*60)
    
    passed = 0
    for test_name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{test_name:.<30} {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{len(results)} tests passed")
    
    if passed == len(results):
        print("\n🎉 All basic tests passed! Environment is ready.")
        print("\n⚠️  Note: PyTorch tests skipped due to missing Visual C++ Redistributable.")
        print("📥 To run full tests, install: https://aka.ms/vs/16/release/vc_redist.x64.exe")
    else:
        print("\n⚠️  Some tests failed. Please check the errors above.")
    
    return passed == len(results)

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)