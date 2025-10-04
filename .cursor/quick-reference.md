# mjlab Quick Reference

## Common Commands

### Development
```bash
# Sync dependencies
make sync

# Format code
make format

# Run tests
make test

# Type check only
uv run pyright
uv run ty check

# Run specific test
uv run pytest tests/test_entity.py

# Build package
make build
```

### Training & Evaluation
```bash
# Train velocity tracking (G1, flat terrain)
MUJOCO_GL=egl uv run train Mjlab-Velocity-Flat-Unitree-G1 --env.scene.num-envs 4096

# Train on rough terrain
MUJOCO_GL=egl uv run train Mjlab-Velocity-Rough-Unitree-G1 --env.scene.num-envs 4096

# Evaluate policy (fetches checkpoint from WandB)
uv run play --task Mjlab-Velocity-Flat-Unitree-G1-Play --wandb-run-path org/project/run-id

# Run demo with pre-trained agent
uv run demo

# List available environments
uv run python -m mjlab.scripts.list_envs
```

### Motion Tracking
```bash
# Set WandB entity
export WANDB_ENTITY=your-organization-name

# Process motion file
MUJOCO_GL=egl uv run scripts/tracking/csv_to_npz.py \
  --input-file /path/to/motion.csv \
  --output-name motion_name \
  --input-fps 30 \
  --output-fps 50 \
  --render

# Train motion tracking
MUJOCO_GL=egl uv run train Mjlab-Tracking-Flat-Unitree-G1 \
  --registry-name your-org/motions/motion-name \
  --env.scene.num-envs 4096
```

## Code Patterns

### Creating a Custom Environment

```python
from dataclasses import dataclass, field
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.manager_term_config import RewardTermCfg as RewardTerm
from mjlab.managers.manager_term_config import term
from mjlab.scene import SceneCfg

@dataclass
class MyRewardCfg:
  my_reward: RewardTerm = term(
    RewardTerm,
    func=my_reward_function,
    weight=1.0,
    params={"param1": value1},
  )

@dataclass
class MyEnvCfg(ManagerBasedRlEnvCfg):
  scene: SceneCfg = field(default_factory=lambda: SceneCfg(num_envs=1))
  rewards: MyRewardCfg = field(default_factory=MyRewardCfg)
  # ... other managers
  decimation: int = 4
  episode_length_s: float = 20.0
```

### Defining a Reward Function

```python
import torch
from mjlab.envs.manager_based_env import ManagerBasedEnv

def my_reward_function(
  env: ManagerBasedEnv,
  param1: float,
) -> torch.Tensor:
  """Compute reward for each environment.
  
  Args:
    env: The environment instance.
    param1: A parameter passed from config.
  
  Returns:
    Tensor of shape (num_envs,) with rewards.
  """
  # Access simulation data
  qpos = env.scene.entities["robot"].data.qpos
  
  # Compute reward
  reward = -torch.sum(qpos**2, dim=-1) * param1
  
  return reward
```

### Defining an Observation

```python
def joint_positions(env: ManagerBasedEnv) -> torch.Tensor:
  """Return normalized joint positions.
  
  Returns:
    Tensor of shape (num_envs, num_joints).
  """
  robot = env.scene.entities["robot"]
  qpos = robot.data.qpos
  
  # Normalize to [-1, 1] using joint limits
  qpos_normalized = (qpos - robot.joint_pos_lower) / (
    robot.joint_pos_upper - robot.joint_pos_lower
  ) * 2 - 1
  
  return qpos_normalized
```

### Configuring Observations with Noise

```python
from mjlab.managers.manager_term_config import ObservationGroupCfg as ObsGroup
from mjlab.managers.manager_term_config import ObservationTermCfg as ObsTerm
from mjlab.utils.noise import UniformNoiseCfg as Unoise

@dataclass
class ObservationCfg:
  @dataclass
  class PolicyCfg(ObsGroup):
    joint_pos: ObsTerm = term(
      ObsTerm,
      func=joint_positions,
      noise=Unoise(n_min=-0.01, n_max=0.01),  # Add uniform noise
    )
    
    joint_vel: ObsTerm = term(
      ObsTerm,
      func=joint_velocities,
      noise=Unoise(n_min=-1.5, n_max=1.5),
    )
    
    def __post_init__(self):
      self.enable_corruption = True  # Enable noise
  
  policy: PolicyCfg = field(default_factory=PolicyCfg)
```

### Creating a Custom Robot Entity

```python
from mjlab.entity import EntityCfg, EntityArticulationInfoCfg
from mjlab.utils.spec_config import ActuatorCfg, CollisionCfg
import mujoco

def get_my_robot_spec() -> mujoco.MjSpec:
  """Load robot model from MJCF file."""
  return mujoco.MjSpec.from_file("path/to/robot.xml")

# Define actuator configurations
ACTUATOR_HIP = ActuatorCfg(
  joint_names_expr=[".*_hip_.*"],
  effort_limit=100.0,
  stiffness=150.0,
  damping=15.0,
  armature=0.1,
)

ACTUATOR_KNEE = ActuatorCfg(
  joint_names_expr=[".*_knee_.*"],
  effort_limit=80.0,
  stiffness=120.0,
  damping=12.0,
  armature=0.08,
)

# Define collision configuration
FEET_ONLY = CollisionCfg(
  geom_names_expr=[r"^(left|right)_foot_collision$"],
  contype=0,
  conaffinity=1,
  condim=3,
  friction=(0.8,),
  disable_other_geoms=True,
)

# Create entity configuration
MY_ROBOT_CFG = EntityCfg(
  spec_fn=get_my_robot_spec,
  articulation=EntityArticulationInfoCfg(
    actuators=(ACTUATOR_HIP, ACTUATOR_KNEE)
  ),
  collisions=(FEET_ONLY,),
)
```

### Adding an Entity to a Scene

```python
from mjlab.scene import SceneCfg

scene_cfg = SceneCfg(
  num_envs=4096,
  extent=2.0,
)

# Add robot to scene
scene_cfg.add_robot(
  name="robot",
  cfg=MY_ROBOT_CFG,
  init_state=EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 1.0),
    rot=(1.0, 0.0, 0.0, 0.0),  # quaternion (w, x, y, z)
  ),
)
```

### Implementing a Domain Randomization Event

```python
import torch
from mjlab.envs.manager_based_env import ManagerBasedEnv

def randomize_mass(
  env: ManagerBasedEnv,
  env_ids: torch.Tensor,
  asset_name: str,
  mass_range: tuple[float, float],
):
  """Randomize body masses for specified environments.
  
  Args:
    env: Environment instance.
    env_ids: Environments to randomize.
    asset_name: Name of asset (e.g., "robot").
    mass_range: (min, max) mass multiplier.
  """
  robot = env.scene.entities[asset_name]
  
  # Sample random mass multipliers
  mass_scale = torch.rand(
    (len(env_ids), robot.num_bodies),
    device=env.device
  ) * (mass_range[1] - mass_range[0]) + mass_range[0]
  
  # Apply to simulation
  default_mass = robot.default_mass  # Shape: (num_bodies,)
  env.sim.data.body_mass[env_ids] = default_mass * mass_scale
```

### Using the Event in Configuration

```python
from mjlab.managers.manager_term_config import EventTermCfg as EventTerm

@dataclass
class EventCfg:
  randomize_mass: EventTerm = term(
    EventTerm,
    func=randomize_mass,
    mode="reset",  # Apply on environment reset
    params={
      "asset_name": "robot",
      "mass_range": (0.8, 1.2),
    },
  )
```

### Creating a Spec Configuration

```python
from dataclasses import dataclass
from mjlab.utils.spec_config import SpecCfg
import mujoco

@dataclass
class MySpecCfg(SpecCfg):
  """Custom spec configuration example."""
  
  my_parameter: float
  """Description of parameter."""
  
  def validate(self) -> None:
    """Validate configuration parameters."""
    if self.my_parameter <= 0:
      raise ValueError("my_parameter must be positive")
  
  def edit_spec(self, spec: mujoco.MjSpec) -> None:
    """Modify the MuJoCo spec.
    
    Args:
      spec: MuJoCo specification to modify.
    """
    self.validate()
    
    # Example: modify solver parameters
    spec.option.timestep = 0.005
    spec.option.iterations = 10
    
    # Example: add a custom geom
    floor = spec.worldbody.add_geom(
      type=mujoco.mjtGeom.mjGEOM_PLANE,
      size=[0, 0, 0.05],
      rgba=[0.8, 0.8, 0.8, 1.0],
    )
```

## Common Patterns

### Accessing Simulation Data

```python
# In a reward/observation/event function:

def my_function(env: ManagerBasedEnv) -> torch.Tensor:
  # Get robot entity
  robot = env.scene.entities["robot"]
  
  # Joint data
  qpos = robot.data.qpos  # Joint positions (num_envs, num_joints)
  qvel = robot.data.qvel  # Joint velocities (num_envs, num_joints)
  
  # Body data (world frame)
  body_pos = robot.data.body_pos  # (num_envs, num_bodies, 3)
  body_quat = robot.data.body_quat  # (num_envs, num_bodies, 4)
  body_linvel = robot.data.body_linvel  # (num_envs, num_bodies, 3)
  body_angvel = robot.data.body_angvel  # (num_envs, num_bodies, 3)
  
  # Root (base) data
  root_pos = robot.data.root_pos_w  # (num_envs, 3)
  root_quat = robot.data.root_quat_w  # (num_envs, 4)
  root_linvel = robot.data.root_lin_vel_w  # (num_envs, 3)
  root_angvel = robot.data.root_ang_vel_w  # (num_envs, 3)
  
  # Sensor data
  sensor_data = env.sim.data.sensordata  # (num_envs, num_sensor_outputs)
  
  # Contact data
  ncon = env.sim.data.ncon  # (num_envs,) - number of contacts
  contact = env.sim.data.contact  # Contact structure
  
  # Actuator data
  ctrl = env.sim.data.ctrl  # (num_envs, num_actuators) - control inputs
  act = env.sim.data.act  # (num_envs, num_actuators) - actuator states
```

### Working with Body Indices

```python
# Get body index by name
base_body_idx = robot.body_names.index("base_link")

# Access specific body data
base_pos = robot.data.body_pos[:, base_body_idx, :]  # (num_envs, 3)
base_quat = robot.data.body_quat[:, base_body_idx, :]  # (num_envs, 4)
```

### Coordinate Transformations

```python
from mjlab.third_party.isaaclab.isaaclab.utils import math as math_utils

# Quaternion to rotation matrix
rot_mat = math_utils.quat_to_rot(quat)  # (num_envs, 3, 3)

# Rotate vector by quaternion
vec_rotated = math_utils.quat_rotate(quat, vec)

# Transform vector from world to base frame
vec_base = math_utils.quat_rotate_inverse(base_quat, vec_world)

# Projected gravity (gravity vector in base frame)
gravity_world = torch.tensor([0, 0, -1], device=env.device)
gravity_base = math_utils.quat_rotate_inverse(base_quat, gravity_world)
```

### Handling env_ids

```python
# Reset all environments
env_ids = torch.arange(env.num_envs, device=env.device)
env.reset(env_ids=env_ids)

# Reset specific environments
env_ids = torch.tensor([0, 5, 10], device=env.device)
env.reset(env_ids=env_ids)

# Use env_ids to index data
qpos_subset = robot.data.qpos[env_ids]  # Only selected environments
```

### Computing Rewards with Exponential Decay

```python
def tracking_reward(
  env: ManagerBasedEnv,
  command_name: str,
  std: float,
) -> torch.Tensor:
  """Exponential reward for tracking commands.
  
  Returns reward close to 1.0 for perfect tracking,
  decaying exponentially with error.
  """
  # Get commanded and actual values
  cmd = env.command_manager.get_command(command_name)
  actual = get_actual_value(env)
  
  # Compute error
  error = torch.norm(actual - cmd, dim=-1)
  
  # Exponential reward
  reward = torch.exp(-error**2 / (2 * std**2))
  
  return reward
```

### Detecting Contacts

```python
def foot_contact_forces(
  env: ManagerBasedEnv,
  asset_name: str,
  sensor_names: list[str],
) -> torch.Tensor:
  """Get contact forces for foot sensors.
  
  Args:
    asset_name: Name of robot.
    sensor_names: List of contact sensor names.
  
  Returns:
    Tensor of shape (num_envs, num_sensors) with contact forces.
  """
  robot = env.scene.entities[asset_name]
  forces = []
  
  for sensor_name in sensor_names:
    sensor_idx = robot.sensor_names.index(sensor_name)
    # Contact sensors typically output: [found, force, ...]
    # Index 1 is the force magnitude
    force = env.sim.data.sensordata[:, sensor_idx * 2 + 1]
    forces.append(force)
  
  return torch.stack(forces, dim=-1)
```

## Useful Snippets

### Clamping Joint Positions

```python
# Clamp joint positions to limits
qpos_clamped = torch.clamp(
  qpos,
  robot.joint_pos_lower,
  robot.joint_pos_upper,
)
```

### Normalizing Joint Positions

```python
# Normalize to [-1, 1]
qpos_norm = (qpos - robot.joint_pos_lower) / (
  robot.joint_pos_upper - robot.joint_pos_lower
) * 2 - 1

# Normalize to [0, 1]
qpos_norm = (qpos - robot.joint_pos_lower) / (
  robot.joint_pos_upper - robot.joint_pos_lower
)
```

### Computing Joint Angles from Default

```python
# Get deviation from default position
qpos_error = qpos - robot.default_joint_pos
```

### Applying Action Offsets

```python
# In action processing
action_with_offset = action * scale + offset
```

### Checking Termination

```python
# Check if robot fell over (z-axis not pointing up)
base_up_axis = math_utils.quat_rotate(base_quat, torch.tensor([0, 0, 1]))
fell_over = base_up_axis[:, 2] < 0.5  # cos(60°)
```

### Filtering by Command Threshold

```python
# Only apply reward when robot is moving
cmd_norm = torch.norm(cmd[:, :2], dim=-1)  # Linear velocity command
moving = cmd_norm > 0.05
reward = torch.where(moving, computed_reward, torch.zeros_like(computed_reward))
```

## Debugging Tips

### Print Tensor Shapes

```python
print(f"qpos shape: {robot.data.qpos.shape}")
print(f"body_pos shape: {robot.data.body_pos.shape}")
```

### Check for NaNs

```python
if torch.isnan(reward).any():
  print("Warning: NaN detected in rewards!")
  print(f"NaN count: {torch.isnan(reward).sum()}")
```

### Visualize Values

```python
# Add to extras for logging
env.extras["debug/my_value"] = my_value.mean()
```

### Interactive Debugging

```python
# Add breakpoint in code
import pdb; pdb.set_trace()

# Or use ipdb for better experience
import ipdb; ipdb.set_trace()
```

### Inspect Available Entities

```python
print(f"Available entities: {list(env.scene.entities.keys())}")
```

### Check Observation Dimensions

```python
obs_manager = env.observation_manager
print(f"Policy observation shape: {obs_manager._group_obs_dim['policy']}")
print(f"Terms: {obs_manager._group_obs_term_names['policy']}")
```

## Performance Tips

### Vectorize Operations

```python
# ❌ Bad: Loop over environments
rewards = []
for i in range(env.num_envs):
  r = compute_reward_single(env, i)
  rewards.append(r)
reward = torch.stack(rewards)

# ✅ Good: Vectorized computation
reward = compute_reward_vectorized(env)  # (num_envs,)
```

### Use In-Place Operations

```python
# ✅ In-place operations (when safe)
tensor.clamp_(min_val, max_val)
tensor.mul_(scale)
tensor.add_(offset)
```

### Minimize CPU-GPU Transfers

```python
# ❌ Bad: Creating tensors on CPU then moving
tensor = torch.tensor([1, 2, 3]).to(device)

# ✅ Good: Create directly on GPU
tensor = torch.tensor([1, 2, 3], device=device)
```

### Reuse Buffers

```python
# In __init__ of a manager term
self._buffer = torch.zeros((env.num_envs, 3), device=env.device)

# In __call__
self._buffer[:] = computed_values  # Reuse buffer
return self._buffer
```

## Common Gotchas

1. **Device Mismatch**: Ensure all tensors are on the same device
   ```python
   # Always use: device=env.device
   ```

2. **Shape Mismatches**: Check tensor shapes match expected dimensions
   ```python
   assert reward.shape == (env.num_envs,), f"Expected (num_envs,), got {reward.shape}"
   ```

3. **Mutating Shared State**: Be careful when modifying env state in functions
   ```python
   # Clone if you need to modify
   qpos_modified = robot.data.qpos.clone()
   ```

4. **Forgetting to Call write_data_to_sim**: After modifying entity data
   ```python
   robot.data.qpos[:] = new_values
   env.scene.write_data_to_sim()  # Must call this!
   ```

5. **Incorrect env_ids Handling**: Always check if env_ids is None
   ```python
   if env_ids is None:
     env_ids = torch.arange(env.num_envs, device=env.device)
   ```

6. **Quaternion Convention**: MuJoCo uses (w, x, y, z) format
   ```python
   quat = torch.tensor([1, 0, 0, 0], device=device)  # Identity: w=1
   ```





