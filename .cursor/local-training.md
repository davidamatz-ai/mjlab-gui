# Local Training Guide (TensorBoard)

## Training Without WandB

mjlab can train entirely locally using TensorBoard instead of WandB.

### Why Use Local Training?

✅ No account setup required  
✅ No permission issues  
✅ All data stays on your machine  
✅ Works offline  
✅ Faster iteration (no cloud uploads)  

### How to Train Locally

**Add this flag**: `--agent.logger tensorboard`

```bash
MUJOCO_GL=egl uv run train Mjlab-Velocity-Flat-Unitree-G1 \
  --env.scene.num-envs 2048 \
  --agent.logger tensorboard
```

### Where Data is Saved

**Location**: `logs/rsl_rl/[experiment]/[timestamp]/`

**Files**:
- `model_*.pt` - Checkpoints
- `events.out.tfevents.*` - Metrics (TensorBoard format)
- `params/*.yaml` - Configuration

### View Metrics

```bash
uv run tensorboard --logdir logs/rsl_rl/
```

Opens at http://localhost:6006

### Visualize Checkpoints

```bash
uv run python visualize_checkpoint.py logs/rsl_rl/[path]/model_499.pt
```

Opens Viser at http://localhost:8080

## GUI Support

The `mjlab_gui.py` is now **fully local**:
- No WandB dependencies
- TensorBoard integration
- Checkpoint browser
- One-click visualization

```bash
uv run --with gradio python mjlab_gui.py
```

## WandB Comparison

| Feature | TensorBoard (Local) | WandB (Cloud) |
|---------|---------------------|---------------|
| Setup | None | Account + login |
| Metrics | localhost:6006 | wandb.ai dashboard |
| Checkpoints | Local files | Cloud storage |
| Collaboration | Manual file sharing | Built-in |
| Offline | ✅ Yes | ❌ No |
| Privacy | ✅ Complete | Depends on settings |

**For solo work**: TensorBoard is simpler  
**For teams**: WandB is better (if permissions allow)

