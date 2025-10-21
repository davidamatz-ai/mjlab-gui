#!/bin/bash
# mjlab Quick Setup Script
# This script helps set up the mjlab environment on a new machine

set -e  # Exit on error

echo "🤖 mjlab Setup Script"
echo "===================="
echo ""

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}✓${NC} $1"
}

print_error() {
    echo -e "${RED}✗${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}⚠${NC} $1"
}

# Check if running on Linux
if [[ "$OSTYPE" != "linux-gnu"* ]]; then
    print_warning "This script is designed for Linux. macOS and Windows may have limited support."
    print_warning "See docs/installation_guide.md for platform-specific notes."
    echo ""
fi

# Check for NVIDIA GPU
echo "Checking system requirements..."
if command -v nvidia-smi &> /dev/null; then
    CUDA_VERSION=$(nvidia-smi | grep -oP "CUDA Version: \K[0-9.]+")
    print_status "NVIDIA GPU detected (CUDA $CUDA_VERSION)"
    
    if (( $(echo "$CUDA_VERSION < 12.4" | bc -l) )); then
        print_warning "CUDA version is $CUDA_VERSION. Version 12.4+ is recommended."
        print_warning "See: https://github.com/google-deepmind/mujoco_warp/issues/101"
    fi
else
    print_error "NVIDIA GPU not detected. Training requires an NVIDIA GPU with CUDA support."
    print_warning "Continuing anyway (for CPU-only evaluation)..."
fi
echo ""

# Check for Git LFS
echo "Checking for Git LFS..."
if ! command -v git-lfs &> /dev/null; then
    print_error "Git LFS is not installed."
    echo "  Please install Git LFS first:"
    echo "  Ubuntu/Debian: sudo apt-get install git-lfs"
    echo "  Fedora/RHEL:   sudo dnf install git-lfs"
    echo "  macOS:         brew install git-lfs"
    echo ""
    echo "  Then run: git lfs install"
    exit 1
else
    print_status "Git LFS found"
    
    # Initialize Git LFS in the repo
    if git lfs install &> /dev/null; then
        print_status "Git LFS initialized"
    fi
fi
echo ""

# Pull LFS files
echo "Pulling large files (this may take a while for first-time setup)..."
if git lfs pull; then
    print_status "LFS files downloaded (81 files, ~70MB)"
else
    print_error "Failed to pull LFS files"
    exit 1
fi
echo ""

# Check for uv
echo "Checking for uv package manager..."
if ! command -v uv &> /dev/null; then
    print_error "uv is not installed."
    echo "  Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.cargo/bin:$PATH"
    print_status "uv installed"
else
    print_status "uv found"
fi
echo ""

# Install Python dependencies
echo "Installing Python dependencies (this may take several minutes)..."
if uv sync; then
    print_status "Dependencies installed"
else
    print_error "Failed to install dependencies"
    exit 1
fi
echo ""

# Verify installation
echo "Verifying installation..."
if uv run python -c "import mjlab; import mujoco; import torch; print('✓ Core imports successful')"; then
    print_status "Installation verified"
else
    print_error "Import verification failed"
    exit 1
fi
echo ""

# Check CUDA availability in PyTorch
echo "Checking CUDA availability in PyTorch..."
CUDA_AVAILABLE=$(uv run python -c "import torch; print(torch.cuda.is_available())" 2>/dev/null || echo "false")
if [ "$CUDA_AVAILABLE" = "True" ]; then
    GPU_COUNT=$(uv run python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null)
    print_status "PyTorch CUDA is available ($GPU_COUNT GPU(s))"
else
    print_warning "PyTorch CUDA is not available (CPU-only mode)"
fi
echo ""

# Print next steps
echo "========================================="
echo "🎉 Setup complete!"
echo "========================================="
echo ""
echo "Next steps:"
echo "  1. Launch the Training Studio:"
echo "     uv run --with gradio python app/gui/mjlab_gui.py"
echo "     Access at: http://localhost:7860"
echo ""
echo "  2. Or run the demo:"
echo "     uv run demo"
echo ""
echo "  3. For training from command line:"
echo "     uv run train --help"
echo ""
echo "See README.md for detailed usage instructions."
echo ""

