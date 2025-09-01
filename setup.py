#!/usr/bin/env python3
"""
Setup script for RAG Fact-Checking System

This script helps set up the environment and install dependencies.
"""

import os
import sys
import subprocess
import platform

def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"❌ Python {version.major}.{version.minor} detected.")
        print("⚠️  This project requires Python 3.8 or higher.")
        print("📥 Please install Python 3.8+ from https://python.org")
        return False
    else:
        print(f"✅ Python {version.major}.{version.minor}.{version.micro} detected.")
        return True

def check_pip():
    """Check if pip is available."""
    try:
        import pip
        print("✅ pip is available.")
        return True
    except ImportError:
        print("❌ pip is not available.")
        print("📥 Please install pip: https://pip.pypa.io/en/stable/installation/")
        return False

def install_requirements():
    """Install required packages."""
    requirements_file = "requirements.txt"
    
    if not os.path.exists(requirements_file):
        print(f"❌ {requirements_file} not found.")
        return False
    
    print("📦 Installing requirements...")
    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-r", requirements_file
        ])
        print("✅ Requirements installed successfully.")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install requirements: {e}")
        return False

def download_nltk_data():
    """Download required NLTK data."""
    print("📥 Downloading NLTK data...")
    try:
        import nltk
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        print("✅ NLTK data downloaded.")
        return True
    except Exception as e:
        print(f"⚠️  Failed to download NLTK data: {e}")
        return False

def check_gpu():
    """Check GPU availability."""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            print(f"✅ GPU available: {gpu_name} ({gpu_count} device(s))")
            return True
        else:
            print("⚠️  No GPU detected. Training will use CPU (slower).")
            return False
    except ImportError:
        print("⚠️  PyTorch not installed yet. GPU check will be done after installation.")
        return False

def create_directories():
    """Create necessary directories."""
    directories = [
        "data",
        "models/checkpoints", 
        "results",
        "src"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"📁 Created directory: {directory}")
    
    return True

def verify_installation():
    """Verify that key packages can be imported."""
    packages = [
        "torch",
        "transformers", 
        "datasets",
        "sentence_transformers",
        "faiss",
        "streamlit"
    ]
    
    print("🔍 Verifying installation...")
    failed_packages = []
    
    for package in packages:
        try:
            __import__(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package}")
            failed_packages.append(package)
    
    if failed_packages:
        print(f"\n⚠️  Failed to import: {', '.join(failed_packages)}")
        return False
    else:
        print("\n✅ All packages imported successfully!")
        return True

def main():
    """Main setup function."""
    print("🚀 RAG Fact-Checking System Setup")
    print("=" * 40)
    
    # Check system requirements
    if not check_python_version():
        return False
    
    if not check_pip():
        return False
    
    # Create directories
    print("\n📁 Creating directories...")
    create_directories()
    
    # Install requirements
    print("\n📦 Installing dependencies...")
    if not install_requirements():
        return False
    
    # Download NLTK data
    print("\n📥 Setting up NLTK...")
    download_nltk_data()
    
    # Check GPU
    print("\n🖥️  Checking hardware...")
    check_gpu()
    
    # Verify installation
    print("\n🔍 Verifying installation...")
    if not verify_installation():
        print("\n❌ Setup incomplete. Please check error messages above.")
        return False
    
    print("\n" + "=" * 40)
    print("✅ Setup completed successfully!")
    print("\n🎯 Next steps:")
    print("1. Place your FEVER dataset in the 'data/' directory")
    print("2. Run: cd src && python data_preprocessing.py")
    print("3. Run: python training.py")
    print("4. Run: streamlit run demo.py")
    print("\n📚 See README.md for detailed instructions.")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)