# mjlab Glossary

## Core Concepts

### Environment & Simulation

**Environment**
A complete RL environment including scene, physics simulation, reward functions, and observations. In mjlab, this is `ManagerBasedEnv` or `ManagerBasedRlEnv`.

**Parallel Environments**
Multiple independent environment instances running simultaneously on the GPU. Typical training uses 4096+ parallel environments for efficient GPU utilization.

**Decimation**
The ratio of physics steps to control steps. If decimation=4 and physics timestep=0.005s, then control frequency is 50 Hz (0.02s per control step).

**Episode**
A single rollout from initial state to termination. Typical length is 20 seconds (1000 control steps at 50 Hz).

**Step**
One control cycle: apply action, run physics for `decimation` steps, compute observations/rewards.

**Reset**
Return environments to initial conditions. Can reset all environments or a subset specified by `env_ids`.

**env_ids**
Tensor of environment indices to reset or modify. Shape: `(num_envs_to_reset,)`.

**Extent**
Physical size (in meters) of each parallel environment. Used to calculate spatial offsets in the grid layout.

**Offset**
Spatial displacement for each parallel environment in the grid. Calculated from `env_id` and `extent`.

### MuJoCo-Specific

**MuJoCo**
Multi-Joint dynamics with Contact. A physics engine developed at UW and later acquired by Google DeepMind.

**MuJoCo Warp**
GPU-accelerated version of MuJoCo using NVIDIA Warp for parallel computation. Enables simulating thousands of environments simultaneously.

**mjModel**
MuJoCo's model structure containing static information (masses, geometry, actuators, etc.). Shared across all parallel environments.

**mjData**
MuJoCo's data structure containing state information (positions, velocities, forces, etc.). Each parallel environment has its own mjData.

**MjSpec**
MuJoCo's specification API for programmatically building models. Alternative to XML parsing.

**MJCF**
MuJoCo Modeling Format. XML-based format for defining robot models, scenes, and simulation parameters.

**Timestep**
Physics simulation timestep. Default: 0.005s (200 Hz). Smaller values are more accurate but slower.

**Iterations**
Number of constraint solver iterations per physics step. More iterations = more accurate contacts but slower.

**Line Search Iterations**
Number of line search steps in the constraint solver. Helps with convergence in difficult contact scenarios.

### Managers

**Manager**
A modular component responsible for a specific aspect of the RL environment (actions, observations, rewards, etc.). All inherit from `ManagerBase`.

**Manager Term**
A single configurable element within a manager (e.g., one reward function, one observation, one event).

**ActionManager**
Processes and applies actions from the policy to the simulation. Handles action scaling, clamping, and transformation.

**ObservationManager**
Computes observations from simulation state. Supports multiple observation groups (policy, critic), noise models, and concatenation.

**RewardManager**
Computes weighted sum of reward terms. Each term has a weight and a function that returns per-environment rewards.

**TerminationManager**
Determines when episodes should end. Returns both `terminated` (task failure) and `truncated` (time limit).

**EventManager**
Applies events at specific times: startup (once), reset (per episode), or interval (periodic during episode).

**CommandManager**
Generates and updates reference commands for tracking tasks (velocity targets, motion references, etc.).

**CurriculumManager**
Adapts task difficulty during training (terrain levels, command ranges, disturbance strength, etc.).

### Scene & Entities

**Scene**
Composition of all entities in the environment. Manages spatial layout, entity cloning, and data synchronization.

**Entity**
A physical object in the scene (robot, obstacle, terrain). Can be articulated (with joints) or rigid.

**Asset**
A pre-configured entity (typically a robot) with associated configuration. Examples: Unitree G1, Unitree Go1.

**Articulation**
An entity with joints and actuators. Typically a robot.

**Spec Function (spec_fn)**
A function that returns a MuJoCo MjSpec for an entity. Used to programmatically create or modify models.

**Body**
A rigid body in MuJoCo. Has mass, inertia, and can have attached geoms, sites, and joints.

**Geom**
Geometric primitive for collision and visualization (box, sphere, cylinder, mesh, etc.).

**Site**
A frame attached to a body. Used for sensors, end-effectors, or visual markers. No mass or collision.

**Joint**
Kinematic connection between bodies. Types: hinge (1 DoF rotation), slide (1 DoF translation), free (6 DoF).

**Actuator**
Produces forces/torques on joints or bodies. mjlab uses position-controlled actuators with PD control.

### Configuration System

**SpecCfg**
Base class for declarative MuJoCo spec configurations. Implements `edit_spec(spec)` to modify a spec.

**ActuatorCfg**
Configuration for position-controlled actuators on joints. Includes effort limits, stiffness, damping, armature.

**ActuatorSetCfg**
Collection of `ActuatorCfg` instances. Applies multiple actuator configurations to different joint groups.

**CollisionCfg**
Configuration for collision properties. Uses regex patterns to select geoms and set contact parameters.

**SensorCfg**
Configuration for adding sensors (IMU, gyro, force, etc.) to the model.

**ContactSensorCfg**
Specialized sensor configuration for detecting and measuring contacts between bodies/geoms.

**term()**
Helper function to create manager term configurations. Simplifies the dataclass instantiation syntax.

### Observations & Actions

**Observation Group**
Named collection of observation terms. Common groups: `policy` (for actor) and `critic` (for value function).

**Observation Term**
Single component of an observation (e.g., joint positions, base velocity). Can have noise applied.

**Privileged Information**
Observations available only during training (e.g., perfect state estimates, terrain parameters). Used by critics.

**Corruption / Noise**
Random perturbations added to observations to improve sim-to-real transfer. Can be stateless or stateful.

**Action**
Control input from policy. Typically scaled and offset joint position targets.

**Action Scale**
Multiplier applied to raw policy outputs. Allows policy to output in normalized range (e.g., [-1, 1]).

**Action Offset**
Bias added to actions. Often set to default joint positions so policy outputs deltas.

**Last Action**
Previous action applied. Often included in observations for temporal consistency.

### Rewards & Terminations

**Reward Term**
Individual reward function with an associated weight. Total reward is weighted sum of all terms.

**Reward Weight**
Scalar multiplier for a reward term. Positive weights encourage behaviors, negative weights discourage.

**Reward Shaping**
Designing reward functions to guide learning. Balance task objectives with regularization.

**Exponential Reward**
Reward that decreases exponentially with error: `exp(-error² / (2*std²))`. Common for tracking objectives.

**Termination**
Episode ended due to failure condition (e.g., robot fell over, violated constraints).

**Truncation**
Episode ended due to time limit, not failure. Important for value function estimation.

**time_out**
Boolean flag indicating if termination was due to time limit (truncation) rather than failure.

### Physics & Contacts

**Contact**
Physical interaction between two geoms. MuJoCo detects and resolves contacts with constraints.

**Contact Dimension (condim)**
Number of friction directions: 1 (frictionless), 3 (pyramidal), 4 (elliptic), 6 (frictional+torsional).

**Collision Type (contype)**
Bitmask defining which collision groups this geom belongs to. Geom collides if `(contype1 & conaffinity2) || (contype2 & conaffinity1)`.

**Collision Affinity (conaffinity)**
Bitmask defining which collision groups this geom can collide with.

**Friction**
Resistance to sliding between surfaces. Specified as (sliding, torsional, rolling) coefficients.

**Solref**
Solver reference parameters controlling contact stiffness and damping. Format: `(timeconst, dampratio)`.

**Solimp**
Solver impedance parameters controlling contact compliance. Format: `(dmin, dmax, width, midpoint, power)`.

**Armature**
Rotor inertia reflected to the joint. Increases effective joint inertia, stabilizes simulation.

**Frictionloss**
Friction force that opposes joint motion. Models bearing friction, motor inefficiency.

### Training & RL

**Policy**
Neural network mapping observations to actions. The "actor" in actor-critic RL.

**Critic**
Neural network estimating value function. Used for advantage estimation in policy gradient methods.

**RSL-RL**
Robotics Systems Lab Reinforcement Learning library. Used for PPO training in mjlab.

**PPO**
Proximal Policy Optimization. Popular on-policy RL algorithm. Default in mjlab.

**Rollout**
Collection of experience (states, actions, rewards) from environment interaction.

**Buffer**
Storage for rollout data before training updates.

**Checkpoint**
Saved policy/critic weights and optimizer state. Used for resuming training or evaluation.

**WandB (Weights & Biases)**
Experiment tracking platform. Used for logging metrics, videos, and managing motion datasets.

**Registry**
WandB collection for organizing datasets. mjlab uses a "Motions" registry for motion tracking tasks.

### Commands & Curriculum

**Command**
Reference signal for tracking tasks. Examples: target velocity, reference motion trajectory.

**Resampling**
Generating new random commands. Happens at episode start or after resampling period.

**Standing Envs**
Fraction of environments with zero velocity command. Tests standing stability.

**Heading Command**
Target orientation direction. Often randomized for diverse training data.

**Heading Control**
Automatic yaw control to face target direction. Stiffness parameter controls strength.

**Curriculum**
Gradual increase in task difficulty during training. Improves learning efficiency.

**Terrain Level**
Difficulty index for terrain (0-9). Higher levels have more challenging features (slopes, stairs, gaps).

**Command Range**
Min/max values for sampled commands. Often expanded during curriculum.

### Domain Randomization

**Domain Randomization**
Randomizing simulation parameters to improve robustness and sim-to-real transfer.

**Startup Randomization**
One-time randomization at environment initialization (e.g., geom friction).

**Reset Randomization**
Per-episode randomization (e.g., initial pose, joint positions).

**Interval Randomization**
Periodic randomization during episode (e.g., pushing robot, external forces).

**Randomization Field**
mjData field to randomize (e.g., `geom_friction`, `body_mass`, `actuator_gainprm`).

**Randomization Operation**
How to apply random values: `abs` (replace), `add` (add to default), `scale` (multiply default).

### Noise Models

**NoiseCfg**
Simple stateless noise configuration. Applied independently to each observation.

**NoiseModelCfg**
Stateful noise model configuration. Maintains state across timesteps (e.g., additive bias).

**Uniform Noise**
Random values uniformly distributed in `[n_min, n_max]`.

**Gaussian Noise**
Random values normally distributed with specified mean and standard deviation.

**Additive Bias**
Constant offset added to observations. Sampled per episode to simulate sensor bias.

**Noise Operation**
How noise is applied: `add` (additive), `scale` (multiplicative), `abs` (replace).

### Terrains

**Terrain Generator**
Procedural generation of heightfield terrains with various features.

**Heightfield**
2D grid of elevation values. Efficient representation for uneven ground.

**Terrain Type**
Specific terrain configuration: flat, slopes, stairs, rough, obstacles, etc.

**Terrain Curriculum**
Progression from flat terrain (level 0) to increasingly difficult terrain (level 9).

**Sub-terrain**
Individual terrain patch within a larger terrain grid. Each parallel environment gets one sub-terrain.

**Difficulty**
Parameter controlling terrain feature intensity. Increases with curriculum level.

**Slope Range**
Min/max slope angles for randomly generated slopes.

**Stair Parameters**
Step height and width for generated stairs.

### Viewing & Visualization

**Viewer**
Interactive visualization of the simulation. Two types: native (MuJoCo) and viser (web-based).

**Native Viewer**
Built-in MuJoCo OpenGL viewer. Fast, simple, keyboard controls.

**Viser Viewer**
Web-based viewer built on Viser. Richer UI, reward plotting, remote access.

**Camera Mode**
How camera follows the robot: fixed, track (follow position), trackcom (follow center of mass).

**Origin Type**
What the camera centers on: world origin, asset origin, specific body.

**Render Mode**
Visualization quality/style: rgb_array (offscreen), human (on-screen), depth, segmentation.

### Assets & Robots

**Asset Zoo**
Collection of pre-configured robots and objects. Currently includes Unitree G1 and Go1.

**Unitree G1**
Humanoid robot by Unitree Robotics. 23 actuated joints, approx. 1.3m tall.

**Unitree Go1**
Quadruped robot by Unitree Robotics. 12 actuated joints, mid-size dog-like robot.

**Robot Constants**
Pre-defined actuator and collision configurations for specific robots. Example: `g1_constants.py`.

**Foot Collision**
Collision geoms on robot feet. Often have special friction/contact parameters.

**Full Collision**
All robot geoms enabled for collision, including self-collision.

**Feet-Only Collision**
Only foot geoms collide with environment. Prevents body-ground collisions.

### Tasks

**Velocity Tracking**
Task where robot follows velocity commands (linear and angular).

**Motion Tracking / Imitation**
Task where robot mimics reference motions from motion capture data.

**Flat Task**
Task on flat terrain. Easier, for initial training or evaluation.

**Rough Task**
Task on varied terrain with slopes, stairs, obstacles. More challenging.

### File Formats

**CSV**
Comma-separated values. Input format for motion data before preprocessing.

**NPZ**
Compressed NumPy archive. Format for processed motion data.

**MJCF / XML**
MuJoCo's XML-based model format.

**STL**
Standard Tessellation Language. Mesh format for 3D geometry.

**USD**
Universal Scene Description. Format used by Omniverse (not directly used in mjlab).

## Abbreviations

**MDP**: Markov Decision Process
**RL**: Reinforcement Learning
**DoF**: Degrees of Freedom
**IMU**: Inertial Measurement Unit
**PD**: Proportional-Derivative (control)
**API**: Application Programming Interface
**GPU**: Graphics Processing Unit
**CPU**: Central Processing Unit
**RAM**: Random Access Memory
**VRAM**: Video RAM (GPU memory)
**FPS**: Frames Per Second
**Hz**: Hertz (cycles per second)
**Cfg**: Configuration
**Obs**: Observation
**CoM**: Center of Mass
**SE(3)**: Special Euclidean Group (3D poses)
**SO(3)**: Special Orthogonal Group (3D rotations)

## Technical Terms

**Regex (Regular Expression)**
Pattern matching syntax. Used in mjlab for selecting joints/geoms by name.

**Pattern Matching**
Selecting elements based on name patterns. Example: `".*_hip_.*"` matches all hip joints.

**Dataclass**
Python class with automatic `__init__`, `__repr__`, etc. Heavily used for configurations in mjlab.

**Type Hint**
Python annotation specifying expected types. Example: `def foo(x: int) -> str:`.

**Forward Pass**
Computing outputs from inputs (observations → actions, state → observations, etc.).

**Gradient**
Derivative of loss with respect to parameters. Used for optimization.

**Vectorization**
Applying operations to entire arrays/tensors at once instead of loops. Essential for performance.

**Device**
Computation location: `"cpu"` or `"cuda"` (GPU). All tensors must be on the same device for operations.

**Tensor**
Multi-dimensional array (PyTorch). Primary data structure for numerical computation.

**Clone**
Creating multiple copies of an entity across parallel environments.

**Compilation**
Converting MjSpec to mjModel. One-time cost when model structure is finalized.

**Kernel**
GPU function executed in parallel across many threads. MuJoCo Warp uses kernels for physics.

**Batch**
Collection of data samples processed together. mjlab batches environments for parallel processing.

## Common Variable Names

**env**: Environment instance
**cfg**: Configuration object
**obs**: Observations
**env_ids**: Tensor of environment indices
**dt**: Time step (delta time)
**qpos**: Joint positions
**qvel**: Joint velocities
**xpos**: Cartesian body positions
**xquat**: Body orientation quaternions
**ctrl**: Control inputs (actuator targets)
**mjModel** / **m**: MuJoCo model
**mjData** / **d**: MuJoCo data
**spec**: MuJoCo specification
**geom**: Geometry (collision/visual)
**body**: Rigid body
**joint**: Joint (kinematic connection)
**act**: Actuator
**site**: Site (attachment point)
**sensordata**: Sensor measurements

## Related Projects & Tools

**Isaac Lab**
NVIDIA's RL framework built on Isaac Sim. mjlab is inspired by its API design.

**Isaac Sim**
NVIDIA's robotics simulation platform built on Omniverse.

**Newton**
New GPU-accelerated simulator supporting multiple physics backends including MuJoCo.

**MJX**
JAX-based MuJoCo implementation. Alternative to MuJoCo Warp.

**Omniverse**
NVIDIA's platform for 3D collaboration and simulation.

**Gymnasium (formerly OpenAI Gym)**
Standard API for RL environments. mjlab provides Gymnasium-compatible interface.

**RSL-RL**
ETH Zurich's RL library. Used for PPO training in mjlab.

**PyTorch**
Deep learning framework. Used for policy/critic networks and tensor operations.

**Warp**
NVIDIA's Python framework for GPU-accelerated computing. Powers MuJoCo Warp.

**ruff**
Fast Python linter and formatter. Used in mjlab for code quality.

**pyright / ty**
Python type checkers. Used in mjlab for static type analysis.

**uv**
Fast Python package manager. Used instead of pip/conda in mjlab.

## Conventions

**snake_case**
Lowercase with underscores. Used for functions, variables, file names.

**PascalCase**
Capitalized words without separators. Used for classes.

**UPPER_SNAKE_CASE**
Uppercase with underscores. Used for constants.

**Leading underscore (_name)**
Indicates private/internal methods or variables.

**Trailing underscore (name_)**
Avoids conflicts with Python keywords (e.g., `class_`).

**Double leading underscore (__name)**
Name mangling for class-private attributes (rarely used in mjlab).

## Physics Concepts

**Constraint**
Restriction on motion (e.g., joint limits, contacts). Enforced by solver.

**Solver**
Algorithm for computing forces that satisfy constraints.

**Forward Dynamics**
Computing acceleration from forces: `force → acceleration → velocity → position`.

**Inverse Dynamics**
Computing forces from desired motion: `motion → forces`.

**Kinematics**
Geometry of motion (positions, velocities) without considering forces.

**Dynamics**
Physics of motion including forces, masses, and inertias.

**Integration**
Numerical method for advancing simulation state over time.

**Euler Integration**
Simple but potentially unstable integration method.

**Semi-Implicit Euler**
More stable integration used by MuJoCo.

**Mass Matrix**
Inertia properties of the articulated system.

**Jacobian**
Matrix mapping joint velocities to Cartesian velocities.

**Coriolis Force**
Apparent force due to rotating reference frames.

**Centrifugal Force**
Apparent outward force in rotating systems.

## Debugging Terms

**Assertion**
Runtime check that raises error if condition is false.

**Breakpoint**
Pause execution for interactive debugging (e.g., with pdb).

**Stack Trace**
List of function calls leading to an error.

**Sanity Check**
Simple test to verify basic correctness.

**Edge Case**
Rare or extreme input that might cause issues.

**Regression**
Previously working code that breaks due to changes.

**Smoke Test**
Basic test to verify system starts without crashing.

## Performance Terms

**Bottleneck**
Component limiting overall performance.

**Profiling**
Measuring execution time to identify bottlenecks.

**Latency**
Time delay (e.g., from action to observation).

**Throughput**
Amount of work per unit time (e.g., environment steps per second).

**Memory Bandwidth**
Rate of data transfer between CPU and GPU.

**Utilization**
Fraction of available resources being used.

**Occupancy**
Fraction of GPU compute units actively working.

**Memory Footprint**
Amount of RAM/VRAM used.





