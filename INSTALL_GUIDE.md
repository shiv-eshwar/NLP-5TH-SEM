# Installation Guide for Windows

## 🐍 Installing Python

Since Python is not currently installed on your system, follow these steps:

### Option 1: Install from Microsoft Store (Recommended)

1. **Open Microsoft Store**
2. **Search for "Python"**
3. **Install "Python 3.11"** (or latest version)
4. **Wait for installation to complete**

### Option 2: Install from Python.org

1. **Visit**: https://www.python.org/downloads/
2. **Download** the latest Python 3.x installer for Windows
3. **Run the installer**
4. **⚠️ IMPORTANT**: Check "Add Python to PATH" during installation
5. **Click "Install Now"**

### Option 3: Install Anaconda (For Data Science)

1. **Visit**: https://www.anaconda.com/products/distribution
2. **Download** Anaconda for Windows
3. **Run the installer**
4. **Follow the installation wizard**

## ✅ Verify Installation

After installing Python, open a new PowerShell window and run:

```powershell
python --version
```

You should see something like:
```
Python 3.11.x
```

## 🚀 Quick Setup

Once Python is installed:

1. **Navigate to project directory**:
   ```powershell
   cd C:\Users\shivs\Desktop\NLP
   ```

2. **Run the setup script**:
   ```powershell
   python setup.py
   ```

3. **Or install manually**:
   ```powershell
   pip install -r requirements.txt
   ```

## 🔧 Alternative: Using Conda

If you installed Anaconda:

1. **Open Anaconda Prompt**
2. **Create environment**:
   ```bash
   conda create -n rag-factcheck python=3.11
   conda activate rag-factcheck
   ```

3. **Install packages**:
   ```bash
   pip install -r requirements.txt
   ```

## 🛠️ Troubleshooting

### Python not found after installation

1. **Restart PowerShell/Command Prompt**
2. **Check if Python is in PATH**:
   ```powershell
   where python
   ```
3. **If not found, add Python to PATH manually**:
   - Search "Environment Variables" in Windows
   - Edit "Path" variable
   - Add Python installation directory

### Permission errors during pip install

```powershell
pip install --user -r requirements.txt
```

### Slow downloads

```powershell
pip install -r requirements.txt -i https://pypi.org/simple/
```

## 📋 System Requirements

- **OS**: Windows 10/11
- **Python**: 3.8 or higher
- **RAM**: 8GB+ recommended
- **Storage**: 5GB+ free space
- **GPU**: NVIDIA GPU with CUDA (optional, for faster training)

## 🎯 Next Steps

After successful installation:

1. **Read README.md** for project overview
2. **Run setup.py** to verify installation
3. **Start with data preprocessing**:
   ```powershell
   cd src
   python data_preprocessing.py
   ```

## 🆘 Need Help?

- **Python Installation**: https://docs.python.org/3/using/windows.html
- **Pip Issues**: https://pip.pypa.io/en/stable/installation/
- **Conda Guide**: https://docs.conda.io/en/latest/

---

**Note**: This project requires internet connection for downloading models and datasets.