#!/usr/bin/env python3
"""
Test script for SemanticCube orientation and readability.

Tests the is_face_readable() and get_orientation_for_face_and_glyph() APIs
with different viewing angles.

NOTE: glyph_dir is AUTO-COMPUTED from face_dir - you only need to specify face_dir!

Usage:
    python -m examples.test_cube_orientation --render --view right
    python -m examples.test_cube_orientation --render --view front
    python -m examples.test_cube_orientation --render --view top
    python -m examples.test_cube_orientation --render --view back
    python -m examples.test_cube_orientation --all-views
"""

import argparse
import numpy as np
import time
from typing import Tuple, List, Dict

# RoboEval imports
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.envs.props.semantic_cube import SemanticCube
from roboeval.envs.props.tables import Table
from roboeval.utils.cube_factory import ensure_cubes
from pyquaternion import Quaternion


# View configurations: (face_dir, auto_glyph_dir, description)
# NOTE: glyph_dir is automatically computed from face_dir - these are for reference only
VIEW_CONFIGS = {
    "top": {
        "face_dir": [0, 0, 1],     # Label faces up
        "auto_glyph_dir": [1, 0, 0],    # Auto-computed: Glyph points forward (+X)
        "description": "Top view - labels face up, readable from above",
        "camera": "rgb_head"       # Best viewed from head camera
    },
    "front": {
        "face_dir": [1, 0, 0],     # Label faces forward (+X)
        "auto_glyph_dir": [0, 0, 1],    # Auto-computed: Glyph points up (+Z)
        "description": "Front view - labels face forward, readable from front",
        "camera": "rgb_external"
    },
    "back": {
        "face_dir": [-1, 0, 0],    # Label faces back (-X)
        "auto_glyph_dir": [0, 0, 1],    # Auto-computed: Glyph points up (+Z)
        "description": "Back view - labels face back, readable from behind robot",
        "camera": "rgb_external"
    },
    "right": {
        "face_dir": [0, -1, 0],    # Label faces right (-Y)
        "auto_glyph_dir": [0, 0, 1],    # Auto-computed: Glyph points up (+Z)
        "description": "Right view - labels face right side",
        "camera": "rgb_external"
    },
    "left": {
        "face_dir": [0, 1, 0],     # Label faces left (+Y)
        "auto_glyph_dir": [0, 0, 1],    # Auto-computed: Glyph points up (+Z)
        "description": "Left view - labels face left side",
        "camera": "rgb_external"
    }
}


class CubeOrientationTestEnv(RoboEvalEnv):
    """Test environment for cube orientation testing."""
    
    def __init__(self, letters: str = "ABC", view: str = "top", **kwargs):
        self.letters = letters
        self.view = view
        self.cubes: List[SemanticCube] = []
        super().__init__(**kwargs)
    
    def _setup_scene(self):
        """Set up the scene with table and cubes."""
        # Add table
        self.table = Table(self._mojo)
        
        # Create semantic cubes with the specified letters
        self.cubes = ensure_cubes(self._mojo, self.letters, SemanticCube)
        
    def _on_reset(self):
        """Position cubes in a line with the specified orientation."""
        view_config = VIEW_CONFIGS.get(self.view, VIEW_CONFIGS["top"])
        face_dir = np.array(view_config["face_dir"])
        
        print(f"\n{'='*60}")
        print(f"View: {self.view.upper()}")
        print(f"Description: {view_config['description']}")
        print(f"face_dir: {face_dir.tolist()}")
        print(f"glyph_dir: {view_config['auto_glyph_dir']} (auto-computed)")
        print(f"{'='*60}\n")
        
        # Position cubes in a horizontal line
        base_x = 0.55  # Center of workspace
        base_y = -0.15  # Start from right side
        base_z = 0.97   # Table surface + half cube height
        spacing = 0.08  # 8cm spacing between cube centers
        
        for i, cube in enumerate(self.cubes):
            # Calculate position
            x = base_x
            y = base_y + i * spacing
            z = base_z
            
            # Get the orientation quaternion for this cube's label
            # NOTE: glyph_dir is auto-computed from face_dir
            label = cube.get_label()
            quat = cube.get_orientation_for_face_and_glyph(
                face_dir=face_dir
            )
            
            # Set position and orientation
            cube.body.set_position([x, y, z])
            cube.body.set_quaternion(quat)
            
            # Verify readability - only face_dir needed, glyph_dir is auto-computed
            is_readable = cube.is_face_readable(
                face_dir=face_dir
            )
            
            print(f"Cube '{label}': pos=({x:.2f}, {y:.2f}, {z:.2f}), "
                  f"readable={is_readable}")
        
        # Let physics settle
        for _ in range(50):
            self._mojo.physics.step()
    
    def _success(self) -> bool:
        """Check if all cubes are readable from the specified view."""
        view_config = VIEW_CONFIGS.get(self.view, VIEW_CONFIGS["top"])
        face_dir = view_config["face_dir"]
        # NOTE: glyph_dir is auto-computed from face_dir
        
        all_readable = True
        for cube in self.cubes:
            if not cube.is_face_readable(face_dir=face_dir):
                all_readable = False
                break
        
        return all_readable


def test_single_view(view: str, letters: str = "DOG", render: bool = True, 
                     steps: int = 200, verbose: bool = True):
    """Test a single view configuration."""
    
    if view not in VIEW_CONFIGS:
        print(f"Unknown view: {view}. Available: {list(VIEW_CONFIGS.keys())}")
        return False
    
    print(f"\n{'#'*60}")
    print(f"# Testing View: {view.upper()}")
    print(f"{'#'*60}")
    
    # Create environment
    env = CubeOrientationTestEnv(
        letters=letters,
        view=view,
        render_mode="human" if render else None
    )
    
    try:
        obs = env.reset()
        
        # Run for specified steps
        success = False
        for step in range(steps):
            # Zero action - just maintain state
            action = np.zeros(env.action_space.shape)
            obs, reward, terminated, truncated, info = env.step(action)
            
            if render:
                env.render()
                time.sleep(0.02)
            
            if info.get('task_success', False):
                success = True
                if verbose:
                    print(f"\n✅ Success at step {step}!")
                break
        
        # Final readability check
        if verbose:
            print(f"\n{'='*40}")
            print("Final Readability Check:")
            print(f"{'='*40}")
            
            view_config = VIEW_CONFIGS[view]
            face_dir = view_config["face_dir"]
            # glyph_dir is auto-computed from face_dir
            
            for cube in env.cubes:
                label = cube.get_label()
                is_readable = cube.is_face_readable(
                    face_dir=face_dir
                )
                status = "✅" if is_readable else "❌"
                print(f"  {status} Cube '{label}': readable={is_readable}")
        
        return success
        
    finally:
        env.close()


def test_all_views(letters: str = "ABC", render: bool = False, verbose: bool = True):
    """Test all view configurations."""
    results = {}
    
    print(f"\n{'='*60}")
    print("Testing All View Configurations")
    print(f"Letters: {letters}")
    print(f"{'='*60}")
    
    for view_name in VIEW_CONFIGS:
        print(f"\n--- Testing {view_name} view ---")
        success = test_single_view(
            view=view_name,
            letters=letters,
            render=render,
            steps=100,
            verbose=verbose
        )
        results[view_name] = success
    
    # Print summary
    print(f"\n{'='*60}")
    print("Summary:")
    print(f"{'='*60}")
    for view_name, success in results.items():
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"  {view_name}: {status}")
    
    all_passed = all(results.values())
    print(f"\nOverall: {'✅ ALL PASSED' if all_passed else '❌ SOME FAILED'}")
    
    return all_passed


def test_stacked_cubes(view: str = "back", letters: str = "DOG", 
                       render: bool = True, steps: int = 200):
    """Test orientation with stacked cubes (vertical word)."""
    
    print(f"\n{'#'*60}")
    print(f"# Testing Stacked Cubes - View: {view.upper()}")
    print(f"{'#'*60}")
    
    class StackedCubeTestEnv(RoboEvalEnv):
        def __init__(self, letters, view, **kwargs):
            self.letters = letters
            self.view = view
            self.cubes = []
            super().__init__(**kwargs)
        
        def _setup_scene(self):
            self.table = Table(self._mojo)
            self.cubes = ensure_cubes(self._mojo, self.letters, SemanticCube)
        
        def _on_reset(self):
            view_config = VIEW_CONFIGS.get(self.view, VIEW_CONFIGS["back"])
            face_dir = np.array(view_config["face_dir"])
            # glyph_dir is auto-computed from face_dir
            
            # Stack cubes vertically (bottom to top)
            base_x = 0.55
            base_y = 0.0
            base_z = 0.97  # First cube on table
            layer_height = 0.04  # Cube height
            
            for i, cube in enumerate(self.cubes):
                z = base_z + i * layer_height
                
                # glyph_dir is auto-computed from face_dir
                quat = cube.get_orientation_for_face_and_glyph(
                    face_dir=face_dir
                )
                
                cube.body.set_position([base_x, base_y, z])
                cube.body.set_quaternion(quat)
                
                label = cube.get_label()
                print(f"Cube '{label}': layer {i+1}, z={z:.2f}")
            
            # Let physics settle
            for _ in range(100):
                self._mojo.physics.step()
        
        def _success(self):
            view_config = VIEW_CONFIGS.get(self.view)
            face_dir = view_config["face_dir"]
            # glyph_dir is auto-computed from face_dir
            
            return all(
                cube.is_face_readable(face_dir=face_dir)
                for cube in self.cubes
            )
    
    env = StackedCubeTestEnv(
        letters=letters,
        view=view,
        render_mode="human" if render else None
    )
    
    try:
        obs = env.reset()
        
        for step in range(steps):
            action = np.zeros(env.action_space.shape)
            obs, reward, terminated, truncated, info = env.step(action)
            
            if render:
                env.render()
                time.sleep(0.02)
        
        # Check final state
        success = env._success()
        print(f"\n{'='*40}")
        print(f"Stacked cubes readable: {'✅ YES' if success else '❌ NO'}")
        print(f"{'='*40}")
        
        return success
        
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(
        description="Test SemanticCube orientation and readability"
    )
    parser.add_argument(
        "--view", 
        type=str, 
        default="top",
        choices=list(VIEW_CONFIGS.keys()),
        help="View direction for cube labels"
    )
    parser.add_argument(
        "--letters",
        type=str,
        default="DOG",
        help="Letters to display on cubes"
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Enable rendering"
    )
    parser.add_argument(
        "--all-views",
        action="store_true",
        help="Test all view configurations"
    )
    parser.add_argument(
        "--stacked",
        action="store_true",
        help="Test stacked (vertical) cube arrangement"
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=200,
        help="Number of simulation steps"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=True,
        help="Print detailed output"
    )
    
    args = parser.parse_args()
    
    if args.all_views:
        test_all_views(
            letters=args.letters,
            render=args.render,
            verbose=args.verbose
        )
    elif args.stacked:
        test_stacked_cubes(
            view=args.view,
            letters=args.letters,
            render=args.render,
            steps=args.steps
        )
    else:
        test_single_view(
            view=args.view,
            letters=args.letters,
            render=args.render,
            steps=args.steps,
            verbose=args.verbose
        )


if __name__ == "__main__":
    main()
