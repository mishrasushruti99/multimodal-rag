#!/bin/bash

# Multimodal RAG System - Setup Script

set -e

echo "=================================="
echo "Multimodal RAG System Setup"
echo "=================================="
echo ""

# Check Python version
echo "Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
required_version="3.8"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then
    echo "Error: Python 3.8 or higher is required"
    exit 1
fi

echo "✓ Python $python_version detected"
echo ""

# Create virtual environment
echo "Creating virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi
echo ""

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate
echo "✓ Virtual environment activated"
echo ""

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip > /dev/null 2>&1
echo "✓ pip upgraded"
echo ""

# Install requirements
echo "Installing dependencies..."
echo "(This may take a few minutes on first run)"
pip install -r requirements.txt

if [ $? -eq 0 ]; then
    echo "✓ Dependencies installed successfully"
else
    echo "✗ Error installing dependencies"
    exit 1
fi
echo ""

# Create data directories
echo "Creating data directories..."
mkdir -p data/uploads
mkdir -p data/vector_db
echo "✓ Data directories created"
echo ""

# Download models (optional but recommended)
echo "Downloading embedding models..."
echo "(This may take a few minutes)"
python3 -c "
from sentence_transformers import SentenceTransformer
import open_clip

print('Downloading text embedding model...')
text_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
print('✓ Text model downloaded')

print('Downloading image embedding model...')
image_model, _, _ = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
print('✓ Image model downloaded')
" 2>&1

if [ $? -eq 0 ]; then
    echo "✓ Models downloaded successfully"
else
    echo "⚠ Warning: Model download had issues (they will download on first use)"
fi
echo ""

# Run tests (optional)
read -p "Run tests to verify installation? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Running tests..."
    python3 test_rag.py
    if [ $? -eq 0 ]; then
        echo "✓ All tests passed"
    else
        echo "⚠ Some tests failed (system may still work)"
    fi
    echo ""
fi

echo "=================================="
echo "Setup Complete!"
echo "=================================="
echo ""
echo "Next steps:"
echo "1. Activate the virtual environment: source venv/bin/activate"
echo "2. Try the examples: python examples.py"
echo "3. Start the API server: python api_server.py"
echo "4. Use the CLI: python cli.py --help"
echo ""
echo "For more information, see README.md"
echo ""
