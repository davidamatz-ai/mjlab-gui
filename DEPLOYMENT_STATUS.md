# Deployment Status

**Date**: October 21, 2025  
**Status**: ✅ Ready for deployment to another computer  
**Last Updated**: After RoboJuDo submodule cleanup

---

## Repository State

### ✅ Clean and Ready
- All changes committed and pushed
- No uncommitted files
- Git working tree is clean
- Installation documentation complete

### 📦 Current Commit
- **Hash**: `150e974`
- **Message**: Remove RoboJuDo submodule reference (will be re-added from other computer)

---

## What's Included

### ✅ Core Framework
- mjlab source code (`src/mjlab/`)
- Training scripts and wrappers (`app/`)
- Configuration files (`pyproject.toml`, `uv.lock`)

### ✅ Installation Support
- `setup.sh` - Automated installation script
- `QUICKSTART.md` - 5-minute quick start
- `INSTALL.md` - Complete installation guide
- `SYSTEM_REQUIREMENTS.md` - Hardware specs
- `.gitattributes` - Git LFS configuration

### ✅ Data & Assets
- LAFAN1 dataset (496 motions)
- Robot meshes (STL files via Git LFS)
- Processed motion files

### ✅ Submodules
- `motion_tracking_controller` - Included and configured

### ⚠️ Not Included (Need to add from other computer)
- `external/RoboJuDo` - Custom RoboJuDo with spinkick configs
  - Contains deployment configurations
  - Custom policies
  - ONNX models
  - Needs to be copied from the other computer

---

## Deployment Instructions

### On New Computer

1. **Clone the repository**:
   ```bash
   git clone https://github.com/experientialtech/mjlab-gui.git
   cd mjlab-gui
   ```

2. **Run automated setup**:
   ```bash
   ./setup.sh
   ```

3. **Add RoboJuDo** (from your other computer):
   ```bash
   # On the other computer, create an archive:
   cd /path/to/mjlab/external
   tar -czf RoboJuDo.tar.gz RoboJuDo/
   
   # Transfer to new computer, then:
   cd /path/to/mjlab-gui/external
   tar -xzf RoboJuDo.tar.gz
   
   # Add to repo:
   cd /path/to/mjlab-gui
   git add external/RoboJuDo
   git commit -m "Add customized RoboJuDo with deployment configs"
   ```

4. **Verify installation**:
   ```bash
   uv run demo
   uv run --with gradio python app/gui/mjlab_gui.py
   ```

---

## Files Modified Since Last Stable Version

### Recent Commits:
1. `150e974` - Removed empty RoboJuDo submodule
2. `d82657c` - Added installation documentation
3. `bbbb257` - Added LAFAN1 dataset and deployment docs

### Files Changed:
- `.gitmodules` - Removed RoboJuDo reference
- `README.md` - Added installation links
- `app/gui/mjlab_gui.py` - Removed hardcoded paths
- `play_spinkick_mujoco.py` - Removed hardcoded paths

---

## Known Issues

### ⚠️ RoboJuDo Missing
The `external/RoboJuDo` directory was removed because:
- It contained unpushed custom commits
- The upstream repository (GDDG08/RoboJuDo) doesn't have push access
- It needs to be copied from the original computer

**Solution**: Copy from the other computer (see instructions above)

---

## Verification Checklist

Before deploying to another computer, verify:

- [x] Git working tree is clean
- [x] All commits are pushed
- [x] Installation documentation exists
- [x] `setup.sh` is executable
- [x] `.gitattributes` configured for LFS
- [x] No hardcoded paths in code
- [ ] RoboJuDo added from other computer (pending)

---

## Next Steps

1. **On this computer** (source):
   - Archive the `external/RoboJuDo` directory
   - Transfer to new computer

2. **On new computer** (destination):
   - Clone repository
   - Run `./setup.sh`
   - Add RoboJuDo from archive
   - Test GUI and training

3. **Optional**:
   - Fork RoboJuDo to your own GitHub account
   - Push custom changes there
   - Update submodule URL to point to your fork

---

## Repository URLs

- **Main repo**: https://github.com/experientialtech/mjlab-gui.git
- **Upstream mjlab**: https://github.com/mujocolab/mjlab
- **RoboJuDo (original)**: https://github.com/GDDG08/RoboJuDo.git

---

**Status**: Ready for transfer ✅  
**Action Required**: Copy RoboJuDo from other computer

