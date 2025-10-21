# Distribution Checklist

Use this checklist before sharing the repository with others or deploying to new machines.

## 📋 Pre-Distribution Checklist

### Repository Health
- [x] `.gitattributes` file exists with LFS patterns
- [x] `.gitignore` properly excludes generated files
- [x] All LFS files are tracked and pushed
- [x] No sensitive data in commit history (API keys, passwords, etc.)
- [x] Large binary files use LFS (not directly in Git)
- [ ] Git history is clean (no huge commits)

### Documentation
- [x] `README.md` is comprehensive and up-to-date
- [x] `INSTALL.md` with step-by-step installation
- [x] `QUICKSTART.md` for new users
- [x] `SYSTEM_REQUIREMENTS.md` with hardware specs
- [x] `setup.sh` script for automated installation
- [x] License file is present and correct
- [ ] CHANGELOG.md if versioned
- [ ] CONTRIBUTING.md if accepting contributions

### Code Quality
- [ ] No debug print statements or commented code blocks
- [ ] No hardcoded file paths (e.g., `/home/mitch/...`)
- [ ] Configuration uses environment variables or config files
- [ ] No API keys or credentials in code
- [ ] Type hints are present
- [ ] Code follows project style guide

### Dependencies
- [x] `pyproject.toml` lists all dependencies with versions
- [x] `uv.lock` is committed and up-to-date
- [ ] No unused dependencies in requirements
- [ ] All dependencies are from public repositories
- [ ] License compatibility checked for all dependencies

### Testing
- [ ] Smoke tests pass: `uv run pytest tests/smoke_test.py`
- [ ] All unit tests pass: `uv run pytest tests/`
- [ ] Installation tested on clean machine
- [ ] GUI launches without errors
- [ ] Demo script works: `uv run demo`
- [ ] Training completes successfully (at least Quick preset)
- [ ] Visualization works

### Data & Assets
- [x] LAFAN1 dataset is complete (496 motions)
- [x] Robot meshes (STL files) are present
- [x] All LFS files are pulled: `git lfs ls-files | wc -l` (should be 81)
- [ ] Sample outputs/demos are included
- [ ] No unnecessary large files in repo

### Performance & Compatibility
- [ ] Tested on Ubuntu 20.04/22.04
- [ ] Tested with CUDA 12.0+
- [ ] Works with different GPU memory sizes (8GB, 16GB, 24GB)
- [ ] Graceful degradation on lower-end hardware
- [ ] Error messages are helpful

### Security
- [ ] No hardcoded credentials
- [ ] No exposed API keys or tokens
- [ ] Git history doesn't contain sensitive data
- [ ] Dependencies don't have known vulnerabilities
- [ ] Setup script doesn't require root unless necessary

### User Experience
- [x] Clear installation instructions
- [x] Automated setup script available
- [x] Helpful error messages
- [ ] Example workflows documented
- [ ] Troubleshooting section in docs
- [ ] FAQ for common issues

### Repository Settings (if on GitHub)
- [x] Repository is public (or shared with collaborators)
- [ ] Topics/tags added for discoverability
- [ ] Description is clear and concise
- [ ] README preview looks good on GitHub
- [ ] Issues are enabled
- [ ] Discussions enabled (optional)
- [ ] Wiki enabled (optional)
- [x] Git LFS bandwidth limits understood

### Optional But Recommended
- [ ] Docker/Podman configuration
- [ ] CI/CD pipeline for automated testing
- [ ] Version tags for releases
- [ ] Automated dependency updates (Dependabot)
- [ ] Code coverage reporting
- [ ] Performance benchmarks documented

---

## 🔍 Verification Steps

Run these commands before distributing:

### 1. Clean Clone Test
```bash
# In a temporary directory
cd /tmp
rm -rf mjlab-test
git clone https://github.com/experientialtech/mjlab-gui.git mjlab-test
cd mjlab-test
```

### 2. LFS Verification
```bash
# Should show 81 files
git lfs ls-files | wc -l

# Should show actual file sizes, not pointers
ls -lh app/datasets/LAFAN1_Retargeting_Dataset/robot_description/g1/meshes/*.STL | head
```

### 3. Setup Script Test
```bash
./setup.sh
# Should complete without errors
```

### 4. Import Test
```bash
uv run python -c "import mjlab; import mujoco; import torch; print('✓ OK')"
```

### 5. GUI Launch Test
```bash
timeout 30 uv run --with gradio python app/gui/mjlab_gui.py &
sleep 20
curl http://localhost:7860 > /dev/null && echo "✓ GUI OK" || echo "✗ GUI Failed"
pkill -f mjlab_gui.py
```

### 6. Demo Test
```bash
# Should open 3D viewer
timeout 10 uv run demo
```

### 7. Quick Training Test (Optional, takes 30 min)
```bash
uv run train velocity --task g1 --num-envs 512 --max-iterations 1000
# Should complete without errors
```

---

## 📦 Distribution Methods

### Method 1: GitHub Release
1. Create a new release tag: `git tag -a v1.0.0 -m "Release v1.0.0"`
2. Push tag: `git push origin v1.0.0`
3. Create release on GitHub with release notes
4. Attach any pre-built artifacts (optional)

### Method 2: Git Bundle (Offline Distribution)
```bash
# Create bundle with LFS files
git bundle create mjlab.bundle --all
git lfs fetch --all

# Recipient extracts:
git clone mjlab.bundle mjlab-gui
cd mjlab-gui
git lfs fetch --all
git lfs checkout
```

### Method 3: Tarball (Not Recommended - LFS Issues)
```bash
# This will NOT include LFS files properly
tar -czf mjlab-gui.tar.gz mjlab-gui/
```

### Method 4: Docker Image (Advanced)
```bash
# Build Docker image with all dependencies
docker build -t mjlab-gui:latest .
docker save mjlab-gui:latest | gzip > mjlab-gui-docker.tar.gz
```

---

## 🚨 Common Issues to Check

### Issue 1: LFS Files as Pointers
**Check**: File size should be >1KB for STL files
```bash
ls -lh app/datasets/LAFAN1_Retargeting_Dataset/robot_description/g1/meshes/head_link.STL
# Should be ~300KB, not 130 bytes (pointer)
```

**Fix**:
```bash
git lfs pull
```

### Issue 2: Hardcoded Paths
**Check**: No `/home/mitch/` or user-specific paths in code
```bash
grep -r "/home/mitch" --exclude-dir=.git --exclude-dir=logs
```

**Fix**: Use relative paths or environment variables

### Issue 3: Missing Dependencies
**Check**: All imports work
```bash
uv run python -c "from mjlab.envs import *; print('OK')"
```

**Fix**: Update `pyproject.toml`

### Issue 4: GPU-Specific Code
**Check**: Code doesn't assume GPU is always available
```bash
grep -r "cuda:0" --exclude-dir=.git
# Should use device="cuda" if torch.cuda.is_available() else "cpu"
```

---

## 📊 Size Estimates

| Component | Size | Notes |
|-----------|------|-------|
| Git repo (code only) | ~100 MB | Without LFS files |
| LFS files | ~70 MB | STL meshes |
| LAFAN1 dataset | ~85 GB | Motion CSV files |
| **Total clone** | **~86 GB** | First-time clone |
| Python packages | ~5-10 GB | After `uv sync` |
| **Total disk** | **~95 GB** | After setup |

---

## ✅ Final Checklist

Before pushing to main/production:

- [ ] All tests pass
- [ ] Documentation updated
- [ ] No TODOs or FIXMEs in code
- [ ] Clean git status
- [ ] LFS files pushed
- [ ] Version tagged (if applicable)
- [ ] Changelog updated (if versioned)
- [ ] Tested on clean machine
- [ ] Installation script works
- [ ] GUI launches without errors

---

**Last Updated**: October 21, 2025  
**Maintainer**: Mitch (experientialtech)

