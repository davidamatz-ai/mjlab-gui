# mjlab Training GUI Documentation

## Overview

The mjlab Training GUI is a world-class user interface designed for training robotics policies with guided workflows from beginner to expert level.

## File Location
**Path**: `app/gui/mjlab_gui.py`

## Features

### 🚀 Getting Started Tab
- **Purpose**: Clear entry point for new users
- **Options**: 
  - Quick Start: Velocity Tracking (30 min)
  - Advanced: Motion Imitation (1-2 hours)
- **UX Design**: Progressive disclosure, clear choices

### 🎯 Velocity Tracking Tab
- **Purpose**: Train robots to follow velocity commands
- **Features**:
  - Preset configurations (Quick/Standard/Full)
  - Real-time training logs
  - TensorBoard integration
  - Local checkpoint management

### 🎭 Motion Imitation Tab
- **Purpose**: Train robots to imitate specific motions
- **Workflow**:
  - **Step 1**: Process Motion Data (CSV upload)
  - **Step 2**: Train Imitation Policy
- **Features**:
  - CSV file upload and processing
  - Motion data validation
  - Imitation training with live logs

### 🎮 Test & Visualize Tab
- **Purpose**: Load and visualize trained policies
- **Features**:
  - Checkpoint browser with rich metadata
  - Auto-detection of task types
  - Viser 3D viewer integration
  - Native MuJoCo viewer option

### 📖 Help & Examples Tab
- **Purpose**: Comprehensive documentation
- **Content**:
  - Complete workflow guides
  - Troubleshooting tips
  - Next steps recommendations

## Technical Architecture

### Process Management
- **ProcessManager class**: Handles subprocess execution
- **Live output streaming**: Real-time log display
- **Background execution**: Non-blocking operations

### Data Flow
1. **Training**: `train.py` → TensorBoard logs → Local checkpoints
2. **Motion Processing**: CSV → NPZ → Local registry
3. **Visualization**: Checkpoint → Policy → 3D viewer

### Integration Points
- **mjlab scripts**: Direct subprocess calls
- **TensorBoard**: Local metrics visualization
- **Viser**: Web-based 3D viewer
- **File system**: Local checkpoint management

## UX Design Principles

### 1. Progressive Disclosure
- **Beginner**: Simple choices, guided workflows
- **Intermediate**: Configuration options, presets
- **Advanced**: Full control, custom parameters

### 2. Clear Information Hierarchy
- **Primary**: What the user wants to accomplish
- **Secondary**: How to configure it
- **Tertiary**: Technical details and troubleshooting

### 3. Contextual Guidance
- **Tooltips**: Helpful information on hover
- **Presets**: Common configurations
- **Auto-detection**: Smart defaults and matching

### 4. Real-time Feedback
- **Live logs**: Training progress updates
- **Status indicators**: Process state visualization
- **Error handling**: Clear error messages

## Configuration Options

### Global Settings
- **Device selection**: cuda:0, cuda:1, cpu
- **TensorBoard launcher**: One-click metrics viewing

### Training Parameters
- **Parallel environments**: 512-16384
- **Max iterations**: 5k-50k (30 min - 8 hours)
- **Save interval**: Checkpoint frequency
- **Learning rate**: PPO algorithm tuning

### Motion Processing
- **Input FPS**: Source motion frame rate
- **Output FPS**: Target frame rate (typically 50)
- **Motion name**: Identifier for training

## File Organization

### Checkpoint Management
- **Location**: `logs/rsl_rl/[experiment]/[timestamp]/`
- **Metadata**: Task type, size, timestamp
- **Format**: Rich dropdown with task information

### Motion Data
- **Upload**: CSV files via file picker
- **Processing**: Convert to NPZ format
- **Storage**: Local motion registry

## Error Handling

### Common Issues
- **GPU memory**: Automatic fallback suggestions
- **File format**: Validation and error messages
- **Process failures**: Clear error reporting
- **Missing dependencies**: Installation guidance

### Recovery Options
- **Process restart**: Stop/start functionality
- **Configuration reset**: Preset buttons
- **Log refresh**: Real-time status updates

## Performance Considerations

### GPU Utilization
- **Parallel environments**: Configurable for memory
- **Device selection**: Multi-GPU support
- **Memory management**: Automatic fallbacks

### Process Management
- **Background execution**: Non-blocking UI
- **Resource cleanup**: Proper process termination
- **Output buffering**: Efficient log streaming

## Integration with mjlab

### Script Integration
- **train.py**: Direct subprocess calls
- **csv_to_npz.py**: Motion processing
- **visualize_checkpoint.py**: Policy visualization

### Data Formats
- **Checkpoints**: .pt files with metadata
- **Motions**: CSV → NPZ conversion
- **Logs**: TensorBoard format

### Workflow Support
- **Velocity tracking**: Complete pipeline
- **Motion imitation**: Full workflow
- **Policy testing**: Visualization tools

## Future Enhancements

### Planned Features
- **Batch processing**: Multiple motion training
- **Model comparison**: Side-by-side evaluation
- **Export tools**: Policy deployment
- **Cloud integration**: Optional WandB support

### UX Improvements
- **Drag-and-drop**: File upload enhancement
- **Progress bars**: Visual training progress
- **Keyboard shortcuts**: Power user features
- **Theme options**: Customizable interface

## Troubleshooting

### Common Solutions
- **GUI won't start**: Check Gradio installation
- **Training fails**: Verify GPU memory
- **Visualization issues**: Check checkpoint format
- **Motion processing**: Validate CSV format

### Debug Information
- **Process logs**: Real-time output
- **Error messages**: Detailed failure info
- **System status**: Device and memory info
- **File paths**: Absolute path display

## Development Notes

### Code Structure
- **Modular design**: Separate process managers
- **Error handling**: Comprehensive try-catch blocks
- **Type hints**: Full type annotation
- **Documentation**: Inline comments and docstrings

### Testing
- **Unit tests**: Process manager functionality
- **Integration tests**: End-to-end workflows
- **UI tests**: Gradio component testing
- **Performance tests**: Resource utilization

This GUI represents a professional-grade interface for robotics training, combining ease of use with powerful functionality.
