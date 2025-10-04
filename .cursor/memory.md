# mjlab Memory & Key Facts

## Project Identity
- **Name**: mjlab (all lowercase)
- **Version**: 0.1.0 (Beta)
- **License**: Apache-2.0 (with third-party BSD-3-Clause code)
- **Python Support**: 3.10 - 3.13
- **Primary Author**: The MjLab Developers
- **Repository**: https://github.com/mujocolab/mjlab

## Core Technologies
- **Physics Engine**: MuJoCo Warp (GPU-accelerated)
- **RL Library**: rsl-rl-lib
- **Deep Learning**: PyTorch (with CUDA 12.8 support)
- **GPU Acceleration**: Warp (NVIDIA)
- **Experiment Tracking**: Weights & Biases (WandB)
- **Package Manager**: uv (modern Python package manager)

## Architecture Philosophy

### Design Goals
1. **Bare Metal Performance**: Direct MuJoCo Warp integration, no translation layers
2. **Developer Experience First**: Fast startup, easy debugging, simple installation
3. **Focused Scope**: Rigid-body robotics and RL only, not trying to do everything

### Why mjlab Exists
mjlab combines Isaac Lab's proven manager-based API with MuJoCo's simplicity and GPU acceleration. It's a love letter to Isaac Lab's API design, built specifically for MuJoCo Warp without the Omniverse overhead.

### When to Use mjlab vs Alternatives
- **Use mjlab for**: Fast iteration, direct MuJoCo control, GPU-accelerated RL, simple deployment
- **Use Isaac Lab for**: Photorealistic rendering, USD pipelines, Omniverse features
- **Use Newton for**: Multi-physics solvers, differentiable simulation

## Key Technical Decisions

### Manager-Based Architecture
- Borrowed from Isaac Lab's proven design
- Managers: Action, Observation, Reward, Termination, Event, Command, Curriculum
- Each manager contains terms that are configured declaratively
- Terms are defined using `@dataclass` and the `term()` helper

### Spec Configuration System
- Declarative, pattern-based interface for MuJoCo model configuration
- Uses regex patterns for joint/geom selection (e.g., `[".*_hip_.*"]`)
- Configuration classes inherit from `SpecCfg` and implement `edit_spec()`
- Applied during Entity initialization

### Actuator Modeling
- Per-actuator-type configuration (not per-joint)
- Physically grounded: parameters derived from actual motor specs
- Example: Unitree 7520 motors with 22:1 gearbox → one `ActuatorCfg`
- Handles parallel linkages (dual actuators) with additive properties

### Noise Models
- Two types: `NoiseCfg` (simple) and `NoiseModelCfg` (stateful)
- Applied to observations for sim-to-real transfer
- Supports uniform and Gaussian noise
- Additive bias model for sensor bias simulation

### Scene Management
- Parallel environments in GPU memory
- Terrain generation and curriculum learning
- Entity-based composition (robots, objects, sensors)
- Spatial extent calculation for environment layout

## Important Paths and Locations

### Source Code Structure
```
src/mjlab/
├── __init__.py              # Warp configuration
├── asset_zoo/               # Pre-configured robots (G1, Go1)
├── entity/                  # Entity and data management
├── envs/                    # Base environment classes
│   └── mdp/                 # MDP components (actions, observations, rewards)
├── managers/                # Manager implementations
├── scene/                   # Scene composition and management
├── sim/                     # Simulation wrapper for MuJoCo Warp
├── tasks/                   # Task definitions
│   ├── velocity/            # Velocity tracking tasks
│   └── tracking/            # Motion imitation tasks
├── terrains/                # Terrain generation
├── utils/                   # Utilities (spec_config, noise, etc.)
└── viewer/                  # Visualization (native and Viser)
```

### Robot Assets
- **Unitree G1**: Humanoid robot in `asset_zoo/robots/unitree_g1/`
  - 51 STL files for visualization
  - Constants in `g1_constants.py`
  - Multiple collision configurations (full, feet-only, no-self)
- **Unitree Go1**: Quadruped robot in `asset_zoo/robots/unitree_go1/`
  - 5 STL meshes
  - Constants in `go1_constants.py`

### Configuration Files
- `pyproject.toml`: Project metadata, dependencies, tool configurations
- `Makefile`: Common development commands
- `uv.lock`: Locked dependency versions

## Critical Constants and Defaults

### Simulation Defaults
- **Physics timestep**: 0.005s (200 Hz)
- **Control decimation**: 4 (50 Hz control frequency)
- **Episode length**: 20 seconds
- **MuJoCo iterations**: 10
- **Line search iterations**: 20

### Scene Defaults
- **Number of environments**: 1 (configurable, typically 4096 for training)
- **Extent**: 2.0 meters per environment
- **Terrain levels**: 0-9 (curriculum learning)

### Viewer Defaults
- **Distance**: 3.0 meters
- **Elevation**: -5 degrees
- **Azimuth**: 90 degrees
- **Origin type**: Asset body following

## Environment Variables

### Required for Training
- `MUJOCO_GL=egl`: Headless rendering on GPU
- `WANDB_ENTITY`: Organization name for WandB (for motion tracking)

### Optional Configuration
- `MJLAB_WARP_QUIET=1`: Suppress Warp kernel compilation messages

## Command-Line Tools

### Main Scripts (defined in pyproject.toml)
1. **train**: RL training script
   ```bash
   uv run train Mjlab-Velocity-Flat-Unitree-G1 --env.scene.num-envs 4096
   ```

2. **play**: Policy evaluation script
   ```bash
   uv run play --task Mjlab-Velocity-Flat-Unitree-G1-Play --wandb-run-path org/project/run-id
   ```

3. **demo**: Quick demo with pre-trained agent
   ```bash
   uv run demo
   ```

### Helper Scripts (in scripts/)
- `csv_to_npz.py`: Motion preprocessing for tracking tasks
- `list_envs.py`: List available environments
- `gcs.py`: Google Cloud Storage utilities

## Known Limitations and Quirks

### Platform Support
- **Linux**: Full support (training + evaluation)
- **macOS**: Evaluation only (no GPU training), significantly slower
- **Windows**: Not officially supported

### Dependencies
- **MuJoCo Warp**: Must be installed from Git (not PyPI)
  ```bash
  mujoco-warp @ git+https://github.com/google-deepmind/mujoco_warp@486642c3...
  ```
- **GPU Required**: NVIDIA GPU needed for training
- **CUDA Version**: Optimized for CUDA 12.8

### Beta Status
- Expect breaking changes during beta
- No stable release yet
- PyPI package is only a snapshot
- Install from source or Git for latest features

## Common Patterns

### Task Configuration Hierarchy
```
ManagerBasedRlEnvCfg (base)
  └── LocomotionVelocityEnvCfg (task base)
      └── UnitreeG1FlatEnvCfg (robot-specific)
```

### Term Configuration Pattern
All manager terms use the same pattern:
```python
term_name: TermType = term(
  TermType,
  func=actual_function,
  weight=1.0,  # For rewards
  params={"key": "value"},
)
```

### Observation Groups
- **policy**: Actor network observations (with noise)
- **critic**: Critic network observations (privileged, no noise)

### Event Modes
- **startup**: Run once at initialization
- **reset**: Run when environments reset
- **interval**: Run periodically during rollout

## Collision Configuration Patterns

### Dict-Based Field Resolution
For `CollisionCfg` with dict parameters, first matching pattern wins:
```python
condim={
  r"^(left|right)_foot[1-7]_collision$": 3,  # Specific pattern first
  ".*_collision": 1,                          # Catch-all pattern last
}
```

### Common Configurations
1. **Feet-only collision**: Only foot geoms collide with ground
2. **Full collision**: All collision geoms enabled, including self-collision
3. **No self-collision**: Collision with environment only

## WandB Integration

### Motion Tracking Workflow
1. Create a "Motions" registry collection in WandB
2. Process motion files with `csv_to_npz.py`
3. Upload to WandB registry
4. Reference in training: `--registry-name org/motions/motion-name`

### Training Runs
- Automatic logging to WandB
- Checkpoint management via WandB
- Policy evaluation fetches latest checkpoint from WandB run

## Testing Strategy

### Test Categories
1. **Smoke tests**: Basic import and instantiation
2. **Unit tests**: Individual component testing
3. **Asset tests**: Robot loading and configuration
4. **Integration tests**: Full environment creation

### Type Checking
- **pyright**: Primary type checker
- **ty**: Additional type validation
- Both must pass for CI

## Third-Party Code

### Vendored from Isaac Lab (BSD-3-Clause)
- `third_party/isaaclab/isaaclab/utils/math.py`: Math utilities
- `third_party/isaaclab/isaaclab/utils/string.py`: String utilities
- `third_party/isaaclab/isaaclab_rl/rsl_rl/exporter.py`: Model export
- `third_party/isaaclab/isaaclab_tasks/utils/`: Task utilities

### License Compliance
- Preserve LICENSE files in third_party/
- Maintain attribution in distribution
- Comply with both Apache-2.0 (mjlab) and BSD-3-Clause (Isaac Lab code)

## Performance Tips

### Training Optimization
- Use 4096 environments or more for good GPU utilization
- Set `MUJOCO_GL=egl` for headless rendering
- Increase terrain variety gradually via curriculum
- Monitor WandB for training metrics

### Common Issues
1. **Slow startup**: Normal - Warp compiles kernels on first run
2. **CUDA out of memory**: Reduce `num_envs` or decrease terrain resolution
3. **Contact overflow**: Increase `nconmax` in `SimulationCfg`

## Code Review Checklist

When reviewing or creating code:
- [ ] 2-space indentation used
- [ ] Type hints on public APIs
- [ ] Docstrings on classes and public methods
- [ ] `validate()` method for configuration classes
- [ ] Tests for new functionality
- [ ] Ruff formatting applied (`make format`)
- [ ] Type checking passes (`make test`)
- [ ] No breaking changes to public API (or documented)
- [ ] Third-party code properly attributed

## Acknowledgments

mjlab wouldn't exist without:
- **Isaac Lab team**: API design and abstractions
- **MuJoCo Warp team**: Erik Frey and Taylor Howell for support and feature implementations
- **NVIDIA**: For Isaac Lab's open-source release
- **Google DeepMind**: For MuJoCo and MuJoCo Warp

## Motion Data Resources

### LAFAN1 Retargeting Dataset
- **Location**: `.cursor/datasets/LAFAN1_Retargeting_Dataset/`
- **Content**: Professional motion capture data retargeted for Unitree robots
- **Robots**: G1, H1, H1_2 (40+ motions each)
- **Motions**: Walking, running, dancing, jumping, fighting, falling/recovery
- **Format**: CSV files with 36 columns (root + 29 joints)
- **Quality**: High-quality, robot-optimized motions
- **Usage**: Direct upload to mjlab GUI (needs minor format conversion)

### Sample Motion Files
- **Location**: `.cursor/datasets/`
- **Files**: `sample_motion_data.csv`, `walking_motion.csv`
- **Purpose**: Quick testing of motion imitation workflow
- **Format**: Ready-to-use CSV files

### Motion Data Tools
- **Copy Script**: `.cursor/datasets/copy_lafan1_motion.py`
- **Usage**: `python copy_lafan1_motion.py walk1_subject1 g1`
- **Purpose**: Easy access to LAFAN1 motions for GUI

## Custom Tools and Scripts

### GUI Application
- **Location**: `.cursor/gui/mjlab_gui.py`
- **Purpose**: World-class UX for training and visualization
- **Features**: Progressive disclosure, guided workflows, TensorBoard integration
- **Workflows**: Velocity tracking, motion imitation, policy visualization

### Visualization Script
- **Location**: `.cursor/scripts/visualize_checkpoint.py`
- **Purpose**: Visualize trained checkpoints without WandB dependencies
- **Usage**: `uv run python visualize_checkpoint.py model_499.pt`
- **Features**: Auto-registration, device flexibility, viewer options

### Training Logs
- **Location**: `.cursor/logs/`
- **Content**: Previous training runs, checkpoints, WandB logs
- **Usage**: Reference for training results and model evaluation

## Future Directions

Based on project status (beta):
- Stabilizing API before 1.0 release
- Expanding robot asset zoo
- Adding more task types
- Improving documentation
- Building community resources
- **NEW**: Professional motion dataset integration (LAFAN1)
- **NEW**: World-class training GUI with guided workflows
- **NEW**: Local training without cloud dependencies





