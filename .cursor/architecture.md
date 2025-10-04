# mjlab Architecture Overview

## System Architecture

mjlab follows a layered architecture with clear separation of concerns:

```
┌─────────────────────────────────────────────────────────┐
│                     User Tasks Layer                    │
│  (tasks/velocity/, tasks/tracking/)                     │
│  - Task-specific configurations                         │
│  - Robot-specific environment configs                   │
│  - MDP components (rewards, observations, etc.)         │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────┴────────────────────────────────────┐
│                Manager-Based Environment                │
│  (envs/manager_based_env.py, envs/manager_based_rl_env.py) │
│  - Environment lifecycle (reset, step, close)           │
│  - Manager coordination                                 │
│  - MDP loop orchestration                               │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────┴────────────────────────────────────┐
│                   Managers Layer                        │
│  (managers/)                                            │
│  ┌──────────────┬──────────────┬──────────────┐        │
│  │ Action Mgr   │ Observation  │ Reward Mgr   │        │
│  │              │ Mgr          │              │        │
│  ├──────────────┼──────────────┼──────────────┤        │
│  │ Termination  │ Event Mgr    │ Command Mgr  │        │
│  │ Mgr          │              │              │        │
│  ├──────────────┴──────────────┴──────────────┤        │
│  │         Curriculum Manager                 │        │
│  └────────────────────────────────────────────┘        │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────┴────────────────────────────────────┐
│                  Scene Management                       │
│  (scene/scene.py, entity/)                              │
│  - Multi-environment spatial layout                     │
│  - Entity composition (robots, terrain, objects)        │
│  - Data synchronization (GPU ↔ Simulation)              │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────┴────────────────────────────────────┐
│                Simulation & Physics                     │
│  (sim/sim.py)                                           │
│  - MuJoCo Warp wrapper                                  │
│  - GPU-accelerated physics                              │
│  - Batched parallel environments                        │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────┴────────────────────────────────────┐
│                    MuJoCo Warp                          │
│  - Native mjModel/mjData structures                     │
│  - GPU kernels for physics computation                  │
│  - Contact dynamics and collision detection             │
└─────────────────────────────────────────────────────────┘
```

## Core Components

### 1. ManagerBasedEnv (Base Environment)

**File**: `src/mjlab/envs/manager_based_env.py`

**Responsibilities**:
- Environment lifecycle management (initialization, reset, step, close)
- Manager instantiation and coordination
- Physics stepping with decimation
- Device management (CPU/GPU)

**Key Methods**:
- `__init__(cfg, device)`: Initialize scene, simulation, and managers
- `reset(env_ids)`: Reset specified environments
- `step(action)`: Execute one environment step (multiple physics steps)
- `close()`: Clean up resources

**Flow**:
```
reset() → _reset_idx() → event_manager.apply("reset")
                       → observation_manager.compute()
                       
step()  → action_manager.process_action()
       → [decimation x] action_manager.apply_action()
                      → sim.step()
                      → scene.update()
       → event_manager.apply("interval")
       → observation_manager.compute()
```

### 2. ManagerBasedRlEnv (RL Environment)

**File**: `src/mjlab/envs/manager_based_rl_env.py`

**Extends**: `ManagerBasedEnv` with RL-specific functionality

**Additional Responsibilities**:
- Reward computation
- Termination handling
- Command management
- Curriculum updates
- Gymnasium interface compatibility

**Key Methods**:
- `step(action)`: Returns `(obs, reward, terminated, truncated, info)`
- `reset()`: Returns `(obs, info)` compatible with Gymnasium API

### 3. Managers

All managers inherit from `ManagerBase` and follow the same pattern:

#### ActionManager
**File**: `src/mjlab/managers/action_manager.py`

**Purpose**: Process and apply actions to the simulation

**Methods**:
- `process_action(action)`: Store and transform raw actions
- `apply_action()`: Apply processed actions to simulation
- `reset(env_ids)`: Reset action buffers

**Common Action Types**:
- `JointPositionAction`: Target joint positions
- `JointVelocityAction`: Target joint velocities
- `JointEffortAction`: Direct torque control

#### ObservationManager
**File**: `src/mjlab/managers/observation_manager.py`

**Purpose**: Compute observations for policy and critic

**Methods**:
- `compute()`: Compute all observation groups
- `compute_group(group_name)`: Compute specific observation group
- `reset(env_ids)`: Reset observation-related state (e.g., noise models)

**Observation Features**:
- Multiple groups (policy, critic) with different corruption settings
- Noise application (uniform, Gaussian)
- Stateful noise models (e.g., additive bias)
- Concatenation or dictionary output

#### RewardManager
**File**: `src/mjlab/managers/reward_manager.py`

**Purpose**: Compute weighted reward terms

**Methods**:
- `compute(dt)`: Compute total reward across all terms
- `reset(env_ids)`: Reset reward-related buffers
- `get_active_iterable_terms(env_idx)`: Get terms and weights for logging

**Pattern**:
```python
total_reward = sum(weight * reward_func(env, **params) 
                   for weight, reward_func, params in active_terms)
```

#### TerminationManager
**File**: `src/mjlab/managers/termination_manager.py`

**Purpose**: Determine episode terminations

**Methods**:
- `compute()`: Compute termination conditions
- Returns: `(terminated, truncated)` following Gymnasium convention

**Termination Types**:
- Time-based (episode timeout)
- Condition-based (fell over, out of bounds)

#### EventManager
**File**: `src/mjlab/managers/event_manager.py`

**Purpose**: Apply events at specific times (startup, reset, interval)

**Modes**:
- `startup`: Once during initialization
- `reset`: When environments reset
- `interval`: Periodically during rollout

**Common Events**:
- Domain randomization (friction, mass, etc.)
- Pushing robots
- Resetting joint positions/velocities

#### CommandManager
**File**: `src/mjlab/managers/command_manager.py`

**Purpose**: Generate and manage reference commands for tasks

**Methods**:
- `compute(dt)`: Update commands (resample if needed)
- `reset(env_ids)`: Reset commands for environments

**Command Types**:
- `UniformVelocityCommand`: Target linear/angular velocities
- `TrackingCommand`: Reference motions for imitation

#### CurriculumManager
**File**: `src/mjlab/managers/curriculum_manager.py`

**Purpose**: Adapt task difficulty during training

**Methods**:
- `compute(dt)`: Update curriculum (terrain levels, command ranges)

**Curriculum Types**:
- Terrain difficulty progression
- Command range expansion
- Domain randomization strength

### 4. Scene

**File**: `src/mjlab/scene/scene.py`

**Purpose**: Compose and manage multi-environment scene

**Responsibilities**:
- Entity management (robots, terrain, objects)
- Spatial layout (grid arrangement of environments)
- Data synchronization between Entity data and Simulation data
- Cloning entities across environments

**Key Concepts**:
- **Extent**: Physical size of each environment (meters)
- **Offset**: Spatial offset for each environment in the grid
- **Cloning**: Replicating entities across multiple environments

**Methods**:
- `compile()`: Build MuJoCo model from all entities
- `initialize(mj_model, model, data)`: Initialize after simulation creation
- `reset(env_ids)`: Reset entity states
- `update(dt)`: Update entity states from simulation
- `write_data_to_sim()`: Write entity data to simulation

### 5. Entity

**File**: `src/mjlab/entity/entity.py`

**Purpose**: Represent physical objects in the scene (robots, objects)

**Configuration**: `EntityCfg`
- `spec_fn`: Function returning MuJoCo spec
- `articulation`: Actuator configuration
- `collisions`: Collision configuration
- `sensors`: Sensor configuration

**Entity Types**:
- **Articulated**: Robots with actuators and joints
- **Rigid**: Static or free-floating objects

**Key Features**:
- Lazy compilation (spec → model only when needed)
- Configurator system (apply `SpecCfg` classes to modify spec)
- Joint/actuator indexing and naming
- Body pose management

### 6. Simulation

**File**: `src/mjlab/sim/sim.py`

**Purpose**: Wrapper around MuJoCo Warp for GPU-accelerated simulation

**Responsibilities**:
- Create and manage batched parallel environments
- Execute physics steps
- Manage mjModel and mjData structures
- Domain randomization support

**Key Methods**:
- `step()`: Advance simulation by one physics timestep
- `forward()`: Update kinematics without advancing time
- `reset(env_ids)`: Reset specific environments
- `close()`: Clean up resources

**Data Structures**:
- `self.model`: Warp-wrapped MuJoCo model
- `self.data`: Warp-wrapped MuJoCo data (batched)
- `self.mj_model`: Native MuJoCo model
- `self.mj_data`: Native MuJoCo data (for reference/initialization)

### 7. Terrain

**Files**: `src/mjlab/terrains/`

**Purpose**: Generate and import terrain for environments

**Terrain Types**:
- **Plane**: Flat ground
- **Generator**: Procedurally generated heightfields
- **Mesh**: Custom mesh import

**Generator Features**:
- Multiple terrain sub-types (stairs, slopes, rough, flat)
- Curriculum support (difficulty levels)
- GPU-friendly heightfield representation

**Key Classes**:
- `TerrainImporterCfg`: Configuration for terrain import
- `TerrainGeneratorCfg`: Configuration for procedural generation
- `HeightFieldTerrainCfg`: Specific terrain type configurations

## Data Flow

### Environment Step

```
User calls env.step(action)
    │
    ├─> ActionManager.process_action(action)
    │   └─> Transform raw action to target values
    │
    └─> For each decimation step:
        ├─> ActionManager.apply_action()
        │   └─> Write control targets to simulation
        │
        ├─> Scene.write_data_to_sim()
        │   └─> Write entity data to mjData
        │
        ├─> Simulation.step()
        │   └─> MuJoCo Warp physics step
        │
        └─> Scene.update(dt)
            └─> Read updated states from mjData
    
    ├─> EventManager.apply("interval")
    │   └─> Apply periodic events (e.g., pushing)
    │
    ├─> ObservationManager.compute()
    │   └─> Compute observations with noise
    │
    ├─> RewardManager.compute(dt)
    │   └─> Compute weighted reward sum
    │
    ├─> TerminationManager.compute()
    │   └─> Check termination conditions
    │
    ├─> CommandManager.compute(dt)
    │   └─> Update/resample commands
    │
    └─> CurriculumManager.compute(dt)
        └─> Update curriculum difficulty

Returns (obs, reward, terminated, truncated, info)
```

### Environment Reset

```
User calls env.reset(env_ids)
    │
    ├─> Scene.reset(env_ids)
    │   └─> Reset entity states to defaults
    │
    ├─> EventManager.apply("reset", env_ids)
    │   └─> Domain randomization, position randomization
    │
    ├─> Scene.write_data_to_sim()
    │   └─> Write reset states to simulation
    │
    ├─> Simulation.forward()
    │   └─> Update kinematics
    │
    ├─> ObservationManager.reset(env_ids)
    │   └─> Reset noise model state
    │
    ├─> ActionManager.reset(env_ids)
    │   └─> Reset action buffers
    │
    ├─> RewardManager.reset(env_ids)
    │   └─> Reset reward buffers
    │
    ├─> TerminationManager.reset(env_ids)
    │   └─> Reset termination state
    │
    ├─> CommandManager.reset(env_ids)
    │   └─> Resample commands
    │
    └─> ObservationManager.compute()
        └─> Compute initial observations

Returns (obs, info)
```

## Configuration System

### Hierarchical Configuration

Configurations use dataclass composition:

```
ManagerBasedRlEnvCfg                    (Base RL environment config)
  ├─ scene: SceneCfg                    (Scene composition)
  │   ├─ terrain: TerrainImporterCfg
  │   ├─ num_envs: int
  │   └─ extent: float
  │
  ├─ actions: ActionCfg                 (Action space definition)
  │   └─ joint_pos: JointPositionActionCfg
  │
  ├─ observations: ObservationCfg       (Observation space)
  │   ├─ policy: PolicyCfg
  │   │   ├─ base_lin_vel: ObsTerm
  │   │   ├─ joint_pos: ObsTerm
  │   │   └─ ...
  │   └─ critic: CriticCfg
  │
  ├─ rewards: RewardCfg                 (Reward function)
  │   ├─ track_lin_vel: RewardTerm
  │   ├─ action_rate: RewardTerm
  │   └─ ...
  │
  ├─ terminations: TerminationCfg       (Episode termination)
  │   ├─ time_out: DoneTerm
  │   └─ fell_over: DoneTerm
  │
  ├─ events: EventCfg                   (Events/randomization)
  │   ├─ reset_base: EventTerm
  │   └─ push_robot: EventTerm
  │
  ├─ commands: CommandCfg               (Reference commands)
  │   └─ twist: VelocityCommandCfg
  │
  ├─ curriculum: CurriculumCfg          (Task curriculum)
  │   └─ terrain_levels: CurrTerm
  │
  ├─ sim: SimulationCfg                 (Simulation settings)
  │   └─ mujoco: MujocoCfg
  │
  └─ viewer: ViewerConfig               (Visualization settings)
```

### Term Configuration Pattern

All manager terms follow the same configuration pattern:

```python
@dataclass
class TermConfig:
  func: Callable                    # Function to compute term
  params: dict[str, Any]            # Parameters passed to function
  weight: float                     # Weight (for rewards)
  mode: str                         # Mode (for events)
  noise: NoiseCfg | None            # Noise (for observations)
```

Helper function `term()` simplifies creation:

```python
my_term: TermType = term(
  TermType,
  func=my_function,
  params={"key": "value"},
  weight=1.0,
)
```

## Spec Configuration System

### Purpose
Declarative API for modifying MuJoCo specs without writing imperative loops.

### Architecture

```
User Configuration (EntityCfg)
  │
  ├─> spec_fn: Callable → MjSpec      (Custom spec creation)
  │
  ├─> actuators: ActuatorSetCfg       (Actuator configuration)
  │   └─> tuple[ActuatorCfg, ...]
  │       ├─ joint_names_expr: regex patterns
  │       ├─ effort_limit: float
  │       ├─ stiffness: float
  │       └─ damping: float
  │
  ├─> collisions: tuple[CollisionCfg, ...]
  │   └─> CollisionCfg
  │       ├─ geom_names_expr: regex patterns
  │       ├─ contype: int | dict
  │       ├─ friction: tuple | dict
  │       └─ ...
  │
  └─> sensors: tuple[SensorCfg, ...]
      └─> SensorCfg | ContactSensorCfg
          ├─ name: str
          ├─ sensor_type: str
          └─ ...

Entity.__init__()
  │
  ├─> spec = spec_fn()               (Get base spec)
  │
  └─> For each SpecCfg:
      └─> cfg.edit_spec(spec)        (Apply configuration)
  
  └─> model = spec.compile()         (Compile to mjModel)
```

### Regex Pattern Matching

Many configurations use regex patterns for selection:

```python
# Match all hip joints
joint_names_expr=[".*_hip_.*"]

# Match specific patterns
geom_names_expr=[
  r"^(left|right)_foot[1-7]_collision$",  # Foot collision geoms
  ".*_collision",                          # All other collision geoms
]
```

**Resolution**: Uses `filter_exp()` from `utils/string.py` to match patterns against available names.

## Parallel Environment Execution

### GPU Parallelization

mjlab uses MuJoCo Warp to simulate thousands of environments in parallel on the GPU:

```
Environment 0:  [mjData_0] ──┐
Environment 1:  [mjData_1] ──┤
Environment 2:  [mjData_2] ──┼──> GPU Kernel ──> [Updated mjData]
     ...             ...     ──┤
Environment N:  [mjData_N] ──┘
```

**Key Points**:
- All environments share the same mjModel
- Each environment has its own mjData
- Physics stepping is fully parallel on GPU
- No CPU-GPU synchronization during stepping

### Spatial Layout

Environments are arranged in a grid:

```
[Env 0] [Env 1] [Env 2]
[Env 3] [Env 4] [Env 5]
[Env 6] [Env 7] [Env 8]
```

Each environment has:
- **Extent**: Physical size (e.g., 2.0 meters)
- **Offset**: Grid position (calculated from env_id)
- **Terrain**: Own terrain heightfield/mesh

## Integration Points

### RL Training (RSL-RL)

**File**: `src/mjlab/rl/vecenv_wrapper.py`

**Purpose**: Wrap mjlab environment for RSL-RL compatibility

**Wrapper Features**:
- Gymnasium → RSL-RL interface adaptation
- Observation/action space specification
- Episode statistics tracking

### Export and Deployment

**File**: `src/mjlab/tasks/*/rl/exporter.py`

**Purpose**: Export trained policies for deployment

**Export Formats**:
- TorchScript (JIT compilation)
- ONNX (for non-Python runtimes)

### Visualization

**Viewers**:
1. **Native MuJoCo Viewer**: Fast, simple, keyboard controls
2. **Viser Viewer**: Web-based, rich UI, reward plotting

**Integration**: Via `mjlab.viewer.viewer_config.ViewerConfig`

### Logging and Monitoring

**WandB Integration**:
- Automatic run logging
- Checkpoint management
- Hyperparameter tracking
- Video recording
- Motion dataset registry

## Performance Considerations

### GPU Memory Layout

Efficient memory access patterns:
- Batched data structures (SoA - Structure of Arrays)
- Coalesced memory access
- Minimal CPU-GPU transfers

### Computation Distribution

- **GPU**: Physics simulation, observation computation, reward computation
- **CPU**: Policy inference (typically), logging, visualization

### Optimization Strategies

1. **Large Batch Sizes**: Use 4096+ environments for good GPU utilization
2. **Decimation**: Run multiple physics steps per control step (e.g., 4x)
3. **Efficient Rewards**: Vectorized operations, avoid loops
4. **Lazy Compilation**: Only compile specs when needed

## Extending mjlab

### Adding a New Task

1. Create task directory: `tasks/my_task/`
2. Define base config: `my_task_env_cfg.py`
3. Add robot-specific configs: `config/robot_name/`
4. Implement MDP components: `mdp/rewards.py`, `mdp/observations.py`, etc.
5. Register in `__init__.py`

### Adding a New Robot

1. Create directory: `asset_zoo/robots/my_robot/`
2. Add MJCF file: `xmls/my_robot.xml`
3. Add meshes: `xmls/assets/*.stl`
4. Define constants: `my_robot_constants.py` (actuators, collision configs)
5. Export in `__init__.py`

### Adding a New Manager

1. Inherit from `ManagerBase`
2. Implement `_prepare_terms()`
3. Implement `compute()` or equivalent
4. Define term configuration dataclass
5. Add to `ManagerBasedEnv.load_managers()`

### Adding a New Spec Configuration

1. Inherit from `SpecCfg`
2. Define configuration parameters as dataclass fields
3. Implement `validate()` for parameter validation
4. Implement `edit_spec(spec)` to modify the spec
5. Use in `EntityCfg.collisions`, `.sensors`, or `.actuators`

## Error Handling and Debugging

### Common Errors

1. **"No joints matched actuator patterns"**
   - Regex patterns don't match any joint names
   - Check available joint names with error message

2. **"CUDA out of memory"**
   - Reduce `num_envs` or terrain resolution
   - Check GPU memory usage

3. **"Contact overflow"**
   - Increase `nconmax` in `SimulationCfg`
   - Reduce collision complexity

### Debugging Tools

- **Native Viewer**: Interactive visualization with `viewer="native"`
- **Print Debugging**: All data on CPU/GPU accessible
- **WandB Logging**: Track metrics, videos, histograms
- **Assertion Checks**: Validate shapes, ranges during development

### Type Checking

- Run `pyright` for static type analysis
- Run `ty check` for additional validation
- Both must pass for CI

## Summary

mjlab's architecture prioritizes:
1. **Modularity**: Clean separation between managers, scene, and simulation
2. **Declarative Configuration**: Dataclass-based configuration system
3. **GPU Performance**: Direct MuJoCo Warp integration with minimal overhead
4. **Developer Experience**: Clear patterns, helpful errors, fast iteration
5. **Extensibility**: Easy to add tasks, robots, and manager terms

The manager-based design from Isaac Lab provides excellent structure for RL research, while the MuJoCo Warp backend delivers performance and simplicity.





