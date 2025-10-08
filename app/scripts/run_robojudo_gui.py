#!/usr/bin/env python3
"""
RoboJuDo GUI Integration Wrapper
Runs RoboJuDo with VirtualCtrl for web-based control.
"""
import sys
import multiprocessing as mp
import time
from pathlib import Path

# Use fork method for better compatibility with existing file descriptors
# We'll handle stdout/stderr redirection inside the subprocess
try:
    mp.set_start_method('fork', force=True)
except RuntimeError:
    pass  # Already set

# Add RoboJuDo to path
robojudo_path = Path(__file__).parent.parent.parent / "external" / "RoboJuDo"
sys.path.insert(0, str(robojudo_path))


def run_robojudo_process(config_name, policy_path, command_queue, status_queue):
    """Run RoboJuDo in a separate process (needed for OpenGL context)."""
    import os
    import signal

    # CRITICAL: Ignore SIGPIPE to prevent BrokenPipeError
    signal.signal(signal.SIGPIPE, signal.SIG_IGN)

    # CRITICAL: Redirect stdout/stderr to devnull BEFORE any imports
    # This prevents BrokenPipeError when RoboJuDo libraries try to print
    try:
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull_fd, sys.stdout.fileno())
        os.dup2(devnull_fd, sys.stderr.fileno())
        os.close(devnull_fd)
    except (OSError, AttributeError):
        # If redirection fails, continue anyway
        pass

    # Safe print wrapper - only use status_queue in subprocess
    def safe_print(*args, **kwargs):
        # Don't print to stdout in subprocess - use status_queue instead
        pass

    try:
        import robojudo.pipeline
        import robojudo.controller
        from robojudo.config.config_manager import ConfigManager
        from robojudo.controller.virtual_ctrl import VirtualCtrl, VirtualCtrlCfg, set_virtual_controller
    except ImportError as e:
        status_queue.put(f"❌ Import error: {e}")
        status_queue.put(f"Python: {sys.executable}")
        status_queue.put(f"Path: {sys.path[:3]}")
        return

    try:
        # Use multi-policy switching config (BeyondMimic version)
        config_manager = ConfigManager(config_name="g1_switch_beyondmimic")
        cfg = config_manager.get_cfg()

        # Replace controller with VirtualCtrl for GUI control
        # Set base triggers for motion control, plus extras for policy switching
        cfg.ctrl = [VirtualCtrlCfg(
            triggers={
                "A": "[MOTION_FADE_IN]",      # Start/play the BeyondMimic motion
                "B": "[MOTION_FADE_OUT]",     # Stop/pause the BeyondMimic motion
            },
            triggers_extra={
                "X": "[POLICY_SWITCH],1",     # Switch to custom policy (policy_extra[0])
                "Y": "[POLICY_SWITCH],0",     # Switch back to Unitree locomotion (policy[0])
            }
        )]

        # Add custom ONNX policy to policy_extra if provided
        if policy_path:
            import shutil
            from robojudo.config.g1.policy.g1_custom_onnx_policy_cfg import G1CustomOnnxPolicyCfg

            checkpoint_path = Path(policy_path)
            onnx_dir = checkpoint_path.parent / "onnx_export"
            onnx_file = onnx_dir / "policy.onnx"

            if onnx_file.exists():
                policy_name = checkpoint_path.stem
                target_dir = robojudo_path / "assets" / "models" / "g1" / "custom"
                target_dir.mkdir(parents=True, exist_ok=True)
                target_path = target_dir / f"{policy_name}.onnx"
                shutil.copy2(onnx_file, target_path)

                # Create custom policy config and add to policy_extra
                onnx_cfg = G1CustomOnnxPolicyCfg()
                onnx_cfg.policy_name = policy_name
                cfg.policy_extra = [onnx_cfg]
                status_queue.put(f"✅ Custom policy loaded: {policy_name}")
                status_queue.put("💡 Press X to switch to custom, Y to return to locomotion")
            else:
                status_queue.put("⚠️ ONNX not found, only locomotion available")
        else:
            status_queue.put("✅ Starting with default Unitree locomotion")

        # Get pipeline
        pipeline_class = getattr(robojudo.pipeline, cfg.pipeline_type)
        pipeline = pipeline_class(cfg=cfg)

        # Get virtual controller from ctrl_manager
        virtual_ctrl = None

        # Debug: Check controller manager
        safe_print(f"[DEBUG] pipeline.ctrl_manager type: {type(pipeline.ctrl_manager)}")
        safe_print(f"[DEBUG] Available controllers: {list(pipeline.ctrl_manager.controllers.keys())}")

        # Access VirtualCtrl from the controller manager
        if hasattr(pipeline.ctrl_manager, 'controllers') and 'VirtualCtrl' in pipeline.ctrl_manager.controllers:
            virtual_ctrl = pipeline.ctrl_manager.controllers['VirtualCtrl']['inst']
            safe_print(f"[DEBUG] Found VirtualCtrl: {type(virtual_ctrl)}")
            status_queue.put(f"✅ VirtualCtrl initialized: {type(virtual_ctrl).__name__}")
        else:
            status_queue.put("⚠️ Warning: VirtualCtrl not found in pipeline!")
            safe_print("[DEBUG] ERROR: VirtualCtrl not found in ctrl_manager.controllers")

        status_queue.put("✅ RoboJuDo started")

        # Main loop
        running = True
        cmd_count = 0
        while running:
            # Check for commands
            if not command_queue.empty():
                cmd = command_queue.get()
                cmd_count += 1
                safe_print(f"[DEBUG] Received command #{cmd_count}: {cmd['type']}")

                if cmd['type'] == 'stop':
                    safe_print("[DEBUG] Stopping pipeline")
                    running = False
                elif cmd['type'] == 'velocity':
                    safe_print(f"[DEBUG] Velocity command: forward={cmd['forward']}, strafe={cmd['strafe']}, yaw={cmd['yaw']}")
                    if virtual_ctrl:
                        virtual_ctrl.set_axes(
                            left_x=cmd['strafe'],
                            left_y=cmd['forward'],
                            right_x=cmd['yaw']
                        )
                        safe_print(f"[DEBUG] VirtualCtrl axes updated: {virtual_ctrl.axes}")
                    else:
                        safe_print("[DEBUG] ERROR: virtual_ctrl is None, cannot set velocity!")
                elif cmd['type'] == 'button':
                    safe_print(f"[DEBUG] Button command: {cmd['button']}")
                    if virtual_ctrl:
                        virtual_ctrl.press_button(cmd['button'])
                        safe_print(f"[DEBUG] Button pressed: {cmd['button']}")
                    else:
                        safe_print("[DEBUG] ERROR: virtual_ctrl is None, cannot press button!")
                elif cmd['type'] == 'reset':
                    safe_print("[DEBUG] Resetting pipeline")
                    pipeline.reset()

            pipeline.step()

    except Exception as e:
        import traceback
        # Send full traceback via queue instead of printing
        tb_str = ''.join(traceback.format_exception(type(e), e, e.__traceback__))
        status_queue.put(f"❌ Error: {e}")
        status_queue.put(f"Traceback:\n{tb_str}")


class RoboJuDoGUIRunner:
    """Manages RoboJuDo pipeline with virtual controller for GUI."""

    def __init__(self, config_name="g1_switch_beyondmimic", policy_path=None):
        self.config_name = config_name
        self.current_policy = policy_path
        self.process = None
        self.command_queue = None
        self.status_queue = None
        self._running = False

    def start(self):
        """Start the RoboJuDo pipeline in a separate process."""
        import sys
        import io

        # Completely suppress stdout in this method when running in Gradio
        # to avoid any BrokenPipeError
        try:
            # Check if stdout is usable
            sys.stdout.write('')
            sys.stdout.flush()
            stdout_works = True
        except (BrokenPipeError, OSError, ValueError):
            stdout_works = False

        # Helper to safely print - only if stdout works
        def _safe_print(msg):
            if stdout_works:
                try:
                    print(msg, flush=True)
                except:
                    pass

        if self._running:
            _safe_print("Pipeline already running")
            return

        # Create communication queues
        self.command_queue = mp.Queue()
        self.status_queue = mp.Queue()

        # Start process
        self.process = mp.Process(
            target=run_robojudo_process,
            args=(self.config_name, self.current_policy, self.command_queue, self.status_queue)
        )
        self.process.start()
        self._running = True

        # Wait for startup messages
        time.sleep(2.0)
        errors = []
        while not self.status_queue.empty():
            msg = self.status_queue.get()
            if "❌" in msg or "error" in msg.lower():
                errors.append(msg)
            _safe_print(msg)

        # If there were errors, raise them
        if errors:
            self._running = False
            if self.process:
                self.process.terminate()
            raise RuntimeError("\n".join(errors))

    def stop(self):
        """Stop the pipeline."""
        if self._running and self.command_queue:
            self.command_queue.put({'type': 'stop'})
            if self.process:
                self.process.join(timeout=3.0)
                if self.process.is_alive():
                    self.process.terminate()
        self._running = False

    def set_velocity(self, forward=0.0, strafe=0.0, yaw=0.0):
        """Set velocity commands via virtual controller."""
        if self._running and self.command_queue:
            self.command_queue.put({
                'type': 'velocity',
                'forward': forward,
                'strafe': strafe,
                'yaw': yaw
            })

    def press_button(self, button_name: str):
        """Press a virtual button."""
        if self._running and self.command_queue:
            self.command_queue.put({
                'type': 'button',
                'button': button_name
            })

    def reset(self):
        """Reset the simulation."""
        if self._running and self.command_queue:
            self.command_queue.put({'type': 'reset'})


# Global runner instance
_runner = None


def get_runner() -> RoboJuDoGUIRunner:
    """Get or create the global runner instance."""
    global _runner
    if _runner is None:
        _runner = RoboJuDoGUIRunner()
    return _runner


def start_robojudo(policy_path=None):
    """Start RoboJuDo for GUI control with optional custom policy."""
    global _runner

    # If we already have a runner with a different policy, stop it
    if _runner and _runner.current_policy != policy_path:
        _runner.stop()
        _runner = None

    # Create new runner if needed
    if _runner is None:
        _runner = RoboJuDoGUIRunner(policy_path=policy_path)

    _runner.start()
    return _runner


def stop_robojudo():
    """Stop RoboJuDo."""
    global _runner
    if _runner:
        _runner.stop()
        _runner = None

def switch_policy(policy_path):
    """Switch to a different policy."""
    stop_robojudo()
    return start_robojudo(policy_path=policy_path)


if __name__ == "__main__":
    # Test standalone
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("policy_path", nargs="?", default=None, help="Path to .pt checkpoint file")
    args = parser.parse_args()

    print("Starting RoboJuDo with virtual controller...")
    if args.policy_path:
        print(f"Loading custom policy: {args.policy_path}")
    runner = start_robojudo(policy_path=args.policy_path)

    import time

    try:
        print("Running for 10 seconds with various commands...")

        # Walk forward
        print("Walking forward...")
        runner.set_velocity(forward=0.5)
        time.sleep(3)

        # Strafe right
        print("Strafing right...")
        runner.set_velocity(forward=0.0, strafe=0.5)
        time.sleep(3)

        # Turn left
        print("Turning left...")
        runner.set_velocity(yaw=-0.5)
        time.sleep(3)

        # Stop
        print("Stopping...")
        runner.set_velocity()
        time.sleep(1)

    finally:
        print("Stopping runner...")
        stop_robojudo()
