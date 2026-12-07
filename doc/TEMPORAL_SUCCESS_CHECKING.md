# Temporal Success Checking System

## Overview

The **Temporal Success Checker** is a modular engineering system for RoboEval that enables easy tracking of sub-stage goals and ensures tasks meet success criteria temporally (in the correct sequential order).

## Key Features

✅ **Hierarchical Sub-Goals**: Define tasks as a sequence of sub-goals  
✅ **Strict Sequential Ordering**: Ensures sub-goals are completed in the correct order  
✅ **State Transition Enforcement**: Goals must be FALSE when activated, then transition to TRUE (prevents "pre-completion")  
✅ **Optional Goals**: Support for optional sub-goals that can be skipped  
✅ **Timeout Handling**: Per-goal timeout limits with configurable behavior  
✅ **Rich Metrics**: Automatic tracking of completion times, steps, and failures  
✅ **Easy Integration**: Simple API that integrates seamlessly with RoboEval  
✅ **Debugging Tools**: Status printing and progress tracking utilities  

---

## Quick Start

### 1. Enable Temporal Success in Your Task

```python
from roboeval.roboeval_env import RoboEvalEnv

class MyTask(RoboEvalEnv):
    # Enable temporal success checking
    USE_TEMPORAL_SUCCESS = True
    
    def _initialize_env(self):
        # Create your objects
        self.blue_cube = ColoredCube(self._mojo)
        self.red_cube = ColoredCube(self._mojo)
    
    def _initialize_temporal_goals(self):
        # Define sub-goals in sequential order
        self._add_temporal_goal(
            name="pick_blue_cube",
            check_fn=lambda: self.is_holding(self.blue_cube),
            description="Pick up the blue cube"
        )
        
        self._add_temporal_goal(
            name="pick_red_cube",
            check_fn=lambda: self.is_holding(self.red_cube),
            description="Pick up the red cube"
        )
        
        self._add_temporal_goal(
            name="stack_cubes",
            check_fn=lambda: self.is_stacked(self.red_cube, self.blue_cube),
            description="Stack red cube on blue cube"
        )
```

### 2. That's It!

The base `RoboEvalEnv` class automatically:
- Creates the temporal checker
- Resets it on environment reset
- Updates it on each step (in `_on_step()`)

### 3. Overriding `_on_step()` (Important!)

**⚠️ CRITICAL:** If you override `_on_step()`, you **MUST** call `super()._on_step()` first to update the temporal checker:

```python
class MyTask(RoboEvalEnv):
    USE_TEMPORAL_SUCCESS = True
    
    def _on_step(self):
        # ✅ REQUIRED: Call super() to update temporal checker
        super()._on_step()
        
        # Now add your custom step logic
        if self.check_some_condition():
            self.custom_tracking()
```

**Common Pattern with MetricRolloutEval:**

```python
from roboeval.utils.metric_rollout import MetricRolloutEval

class MyTask(RoboEvalEnv, MetricRolloutEval):
    USE_TEMPORAL_SUCCESS = True
    
    def _on_step(self):
        super()._on_step()  # ✅ Updates temporal checker
        
        # Add metric tracking
        self._metric_step()
        
        if self.stage_1_complete():
            self._metric_stage(1)
```

### 4. Understanding State Transition Enforcement

**⚠️ IMPORTANT:** The temporal checker enforces that each goal must **transition from FALSE to TRUE** after becoming active. This prevents "pre-completion" where a future goal is already satisfied before its turn.

**Why This Matters:**

```python
# ❌ Problem: Pre-completion allows cheating
# Scenario: Task requires: "Pick red cube, THEN pick blue cube"
# Robot action: Picks blue first, then red
# Without state transition check:
#   - Step 100: Blue picked (but it's goal #2, not checked yet)
#   - Step 200: Red picked → Goal #1 completes ✓
#   - Step 201: Goal #2 becomes active, blue already picked → Instantly completes ✓
#   - Result: Task "succeeds" even though action order was WRONG!

# ✅ Solution: State transition enforcement
# With state transition check:
#   - Step 100: Blue picked (goal #2 not active)
#   - Step 200: Red picked → Goal #1 completes ✓
#   - Step 201: Goal #2 becomes active, check_fn() is TRUE
#   - Checker: "Goal was already satisfied! Must become FALSE first"
#   - Step 300: Blue released → Goal #2 becomes FALSE
#   - Step 400: Blue picked again → Goal #2 transitions TRUE → Completes ✓
```

**Key Behavior:**
- When a goal becomes active, the checker evaluates `check_fn()` immediately
- If the goal is **already TRUE** → Warning issued, goal requires a FALSE→TRUE transition
- If the goal is **FALSE** → Normal behavior, waits for TRUE
- This enforces that the **action sequence** matches the **temporal order**, not just the final state

### 5. Modular Success: Temporal + Custom Conditions

**Key Design Philosophy:** Temporal checking is **modular** - it enforces sequential sub-goals but doesn't have to be the ONLY success condition.

#### Pattern 1: Temporal Enforces Order, Standard Adds Final Goal

```python
class SequentialPickAndStack(RoboEvalEnv):
    USE_TEMPORAL_SUCCESS = True
    
    def _initialize_temporal_goals(self):
        # Temporal: Enforce pick/place ORDER
        self._add_temporal_goal("pick_red", lambda: self.is_grasped(self.red_cube))
        self._add_temporal_goal("place_red", lambda: self.is_placed(self.red_cube))
        self._add_temporal_goal("pick_blue", lambda: self.is_grasped(self.blue_cube))
        self._add_temporal_goal("place_blue", lambda: self.is_placed(self.blue_cube))
        # Note: Stacking is NOT temporal - it's a final goal
    
    def _success(self):
        """Modular composition: temporal + final stacking goal"""
        # Temporal ensures pick/place happened in correct order
        temporal_complete = (
            self._temporal_checker is not None 
            and self._temporal_checker.is_complete()
        )
        
        # Standard check: blocks must be stacked (final goal)
        blocks_stacked = self._is_blue_stacked_on_red()
        
        # Both required for success
        return temporal_complete and blocks_stacked
```

**Why This Is Useful:**
- Not all sub-goals need temporal ordering
- Some goals are "final state" checks (e.g., stacking, alignment)
- Temporal enforces process, standard checks final result

#### Pattern 2: Temporal + Additional Constraints

```python
class MyTask(RoboEvalEnv):
    USE_TEMPORAL_SUCCESS = True
    
    def _initialize_temporal_goals(self):
        # Temporal: Sequential task stages
        self._add_temporal_goal("pick_object", lambda: self.is_grasped())
        self._add_temporal_goal("move_object", lambda: self.in_target_area())
    
    def _success(self):
        """Temporal + quality constraints"""
        temporal_complete = (
            self._temporal_checker is not None 
            and self._temporal_checker.is_complete()
        )
        
        # Additional quality constraints
        no_collisions = not self.has_collision()
        within_time_limit = self._step_count < 1000
        precise_placement = self.placement_error() < 0.01
        
        return temporal_complete and no_collisions and within_time_limit and precise_placement
```

**Complete Example:** See `roboeval/envs/task_library/sequential_pick_and_stack.py`

**Important:** The temporal checker is updated automatically in `super()._on_step()` **before** `_success()` is called, so the state is always current when you check `is_complete()`.

---

## API Reference

### Class: `TemporalSuccessChecker`

#### Constructor

```python
TemporalSuccessChecker(
    allow_skip_optional: bool = True,
    reset_on_failure: bool = False
)
```

**Parameters:**
- `allow_skip_optional`: If True, optional sub-goals can be skipped on timeout
- `reset_on_failure`: If True, failing a sub-goal resets all progress

**Note:** The temporal success checker always enforces strict sequential ordering. Sub-goals must be completed in the exact order they were added.

#### Methods

##### `add_sub_goal()`

```python
def add_sub_goal(
    name: str,
    check_fn: Callable[[], bool],
    description: str = "",
    is_optional: bool = False,
    timeout_steps: Optional[int] = None,
    **metadata
) -> None
```

Add a sub-goal to the temporal sequence.

**Parameters:**
- `name`: Unique identifier for the sub-goal
- `check_fn`: Function that returns True when sub-goal is satisfied
- `description`: Human-readable description
- `is_optional`: Whether this sub-goal can be skipped
- `timeout_steps`: Maximum steps allowed for completion (None = no limit)
- `**metadata`: Additional tracking information

**Example:**
```python
checker.add_sub_goal(
    name="grasp_object",
    check_fn=lambda: gripper.is_holding(obj),
    description="Grasp the target object",
    timeout_steps=500,
    object_id=obj.id
)
```

##### `update()`

```python
def update() -> bool
```

Update the checker state (call every step). Returns True if all goals completed.

##### `is_complete()`

```python
def is_complete() -> bool
```

Check if all sub-goals have been completed successfully.

##### `has_failed()`

```python
def has_failed() -> bool
```

Check if any sub-goal has failed.

##### `get_progress()`

```python
def get_progress() -> Tuple[int, int]
```

Returns `(completed_count, total_count)`.

##### `get_metrics()`

```python
def get_metrics() -> Dict[str, Any]
```

Get detailed metrics about temporal execution:
```python
{
    "total_steps": 1234,
    "total_time": 12.5,
    "sub_goal_completion_times": [...],
    "sub_goal_completion_steps": [...],
    "failed_sub_goals": [...],
    "skipped_sub_goals": [...]
}
```

---

## RoboEval Integration Methods

### For Task Implementers

#### `_initialize_temporal_goals()`

Override this method to define your sub-goal sequence:

```python
def _initialize_temporal_goals(self):
    self._add_temporal_goal(
        name="stage_1",
        check_fn=lambda: self.check_stage_1(),
        description="Complete first stage"
    )
    self._add_temporal_goal(
        name="stage_2",
        check_fn=lambda: self.check_stage_2(),
        description="Complete second stage"
    )
```

#### `_add_temporal_goal()`

Helper method to add goals (wraps `TemporalSuccessChecker.add_sub_goal()`).

#### `get_temporal_progress()`

Get current progress: `completed, total = env.get_temporal_progress()`

#### `get_temporal_metrics()`

Get detailed metrics: `metrics = env.get_temporal_metrics()`

#### `print_temporal_status()`

Print a formatted status report: `env.print_temporal_status()`

#### `get_temporal_summary()`

Get a dictionary summary of the current state.

---

## Complete Example: Stack 3 Blocks

```python
class ThreeBlockStack(RoboEvalEnv):
    """Stack three blocks in order: A on B, then C on A."""
    
    USE_TEMPORAL_SUCCESS = True
    
    def _initialize_env(self):
        self.block_a = Cube(self._mojo)
        self.block_b = Cube(self._mojo)
        self.block_c = Cube(self._mojo)
        self.table = self._preset.get_props(Table)[0]
    
    def _initialize_temporal_goals(self):
        # Stage 1: Pick up block A
        self._add_temporal_goal(
            name="pick_block_a",
            check_fn=lambda: self._is_grasped(self.block_a),
            description="Grasp block A",
            timeout_steps=500
        )
        
        # Stage 2: Place A on B
        self._add_temporal_goal(
            name="place_a_on_b",
            check_fn=lambda: self._is_on(self.block_a, self.block_b),
            description="Stack block A on block B",
            timeout_steps=600
        )
        
        # Stage 3: Pick up block C
        self._add_temporal_goal(
            name="pick_block_c",
            check_fn=lambda: self._is_grasped(self.block_c),
            description="Grasp block C",
            timeout_steps=500
        )
        
        # Stage 4: Place C on A (final tower: C on A on B)
        self._add_temporal_goal(
            name="place_c_on_a",
            check_fn=lambda: self._is_on(self.block_c, self.block_a),
            description="Stack block C on block A (complete tower)",
            timeout_steps=600
        )
    
    def _is_grasped(self, obj):
        """Check if object is being held by any gripper."""
        return any(g.is_holding_object(obj) for g in self.robot.grippers.values())
    
    def _is_on(self, obj_top, obj_bottom):
        """Check if obj_top is stacked on obj_bottom."""
        pos_top = obj_top.get_position()
        pos_bottom = obj_bottom.get_position()
        
        # Check horizontal alignment (x, y within threshold)
        xy_dist = np.linalg.norm(pos_top[:2] - pos_bottom[:2])
        if xy_dist > 0.05:  # 5cm tolerance
            return False
        
        # Check vertical stacking (top is above bottom)
        expected_height = pos_bottom[2] + 0.05  # block height
        z_diff = abs(pos_top[2] - expected_height)
        
        return z_diff < 0.02  # 2cm tolerance
```

---

## Advanced Features

### Strict Sequential Ordering

The temporal success checker enforces strict sequential ordering - sub-goals must be completed in the exact order they were added:

```python
class SequentialTask(RoboEvalEnv):
    USE_TEMPORAL_SUCCESS = True
    
    def _initialize_temporal_goals(self):
        # Must complete in this order: 1 → 2 → 3
        self._add_temporal_goal(name="pick_blue", ...)   # Must be first
        self._add_temporal_goal(name="pick_red", ...)    # Must be second
        self._add_temporal_goal(name="pick_green", ...)  # Must be third
```

**Behavior:** If you complete goal #3 before goals #1 and #2, it **will not count** until the previous goals are satisfied. This is ideal for tasks with dependencies where each step requires the previous step to be complete (e.g., "pick → move → place").

**Example:** See `examples/tasks/sequential_block_pickup.py` for a complete working example.

### Optional Sub-Goals

```python
self._add_temporal_goal(
    name="optional_alignment",
    check_fn=lambda: self.check_alignment(),
    description="Align objects (optional bonus)",
    is_optional=True  # Can be skipped if timeout
)
```

### Timeout Handling

```python
self._add_temporal_goal(
    name="quick_grasp",
    check_fn=lambda: self.is_grasped(),
    timeout_steps=300,  # Must complete within 300 steps
    description="Grasp within time limit"
)
```

### Metadata Tracking

```python
self._add_temporal_goal(
    name="move_object",
    check_fn=lambda: self.check_position(),
    description="Move object to target",
    # Custom metadata for analysis
    object_id="cube_1",
    target_location=[0.5, 0.0, 1.0],
    difficulty="hard"
)
```

---

## Debugging & Monitoring

### Print Status During Episode

```python
# In your training loop
if step % 100 == 0:
    env.print_temporal_status()
```

Output:
```
============================================================
📊 Temporal Success Checker Status
============================================================
Progress: 2/4 (50.0%)
Steps: 234

🔄 Status: IN PROGRESS

Sub-Goals:
  ✅ pick_blue_cube
     Completed at step 87
  ✅ place_blue_cube
     Completed at step 156
  🔄 pick_red_cube 👉
  ⬜ place_red_cube
============================================================
```

### Get Progress Programmatically

```python
completed, total = env.get_temporal_progress()
print(f"Progress: {completed}/{total}")

summary = env.get_temporal_summary()
print(f"Current goal: {summary['current_sub_goal']}")
print(f"Overall status: {summary['is_complete']}")
```

### Analyze Performance Metrics

```python
metrics = env.get_temporal_metrics()

print(f"Total time: {metrics['total_time']:.2f}s")
print(f"Total steps: {metrics['total_steps']}")

for completion in metrics['sub_goal_completion_times']:
    print(f"{completion['name']}: {completion['time']:.2f}s")
```

---

## Best Practices

### ✅ DO

1. **Define clear, testable check functions**
   ```python
   check_fn=lambda: self.cube.get_position()[2] > 1.0
   ```

2. **Use descriptive names**
   ```python
   name="pick_red_cube_from_table"
   ```

3. **Set reasonable timeouts**
   ```python
   timeout_steps=500  # Based on task difficulty
   ```

4. **Add helpful descriptions**
   ```python
   description="Grasp the red cube with right gripper"
   ```

### ❌ DON'T

1. **Don't use complex logic in check functions**
   ```python
   # Bad: Too complex
   check_fn=lambda: self.complex_calculation_with_side_effects()
   
   # Good: Extract to method
   check_fn=lambda: self._check_alignment()
   ```

2. **Don't skip error handling**
   ```python
   # Good: Handle exceptions
   def _is_grasped(self, obj):
       try:
           return self.gripper.is_holding_object(obj)
       except AttributeError:
           return False
   ```

3. **Don't create circular dependencies**
   ```python
   # Bad: Goal 2 depends on Goal 1 completing, but Goal 1 checks Goal 2
   ```

4. **⚠️ CRITICAL: Don't override `_on_step()` without calling `super()`**
   ```python
   # ❌ BAD: Temporal checker won't update!
   def _on_step(self):
       self._metric_step()  # Missing super() call
   
   # ✅ GOOD: Always call super() first
   def _on_step(self):
       super()._on_step()  # Updates temporal checker
       self._metric_step()
   ```

---

## Comparison with Standard Success Checking

### Standard Approach

```python
def _success(self) -> bool:
    # Check everything at once
    blue_stacked = self._is_stacked(blue, red)
    red_on_table = self._is_on_table(red)
    green_stacked = self._is_stacked(green, blue)
    
    return blue_stacked and red_on_table and green_stacked
```

**Problems:**
- ❌ No ordering enforcement
- ❌ Can't track which stage failed
- ❌ No intermediate progress
- ❌ Hard to debug

### Temporal Approach

```python
USE_TEMPORAL_SUCCESS = True

def _initialize_temporal_goals(self):
    self._add_temporal_goal("stack_blue_on_red", ...)
    self._add_temporal_goal("place_red_on_table", ...)
    self._add_temporal_goal("stack_green_on_blue", ...)
```

**Benefits:**
- ✅ Enforces correct order
- ✅ Tracks progress per stage
- ✅ Rich metrics and debugging
- ✅ Easy to modify sequence

### Using Both Systems Together

You can combine temporal success checking with `MetricRolloutEval` stage tracking:

```python
from roboeval.utils.metric_rollout import MetricRolloutEval

class MyTask(RoboEvalEnv, MetricRolloutEval):
    USE_TEMPORAL_SUCCESS = True  # Controls task success
    
    def _on_reset(self):
        super()._on_reset()
        # Initialize metric tracking
        self._metric_init(track_collisions=True, robot=self.robot)
    
    def _initialize_temporal_goals(self):
        # Temporal checker controls when task succeeds
        self._add_temporal_goal("grasp", lambda: self.check_grasp())
        self._add_temporal_goal("place", lambda: self.check_place())
    
    def _on_step(self):
        super()._on_step()
        
        # Record metrics independently (for analytics)
        if self.check_grasp():
            self._metric_stage(1)  # Stage 1: grasped
        if self.check_place():
            self._metric_stage(2)  # Stage 2: placed
        
        self._metric_step()  # Per-step metrics
    
    def _on_episode_end(self):
        metrics = self._metric_finalize()
        # metrics["task_stage_reached"] = {1: True, 2: True}
        return metrics
```

**Key Difference:**
- **Temporal Success**: Controls task completion (episode ends when complete)
- **Metric Rollout**: Records analytics data (doesn't affect episode termination)

---

## FAQ

**Q: Can I use both temporal and standard success checking?**

A: Yes! With `USE_TEMPORAL_SUCCESS = True`, override `_success()` to add additional conditions alongside temporal checking (see "Combining with Additional Success Conditions" in Quick Start). The temporal checker is updated in `_on_step()` before `_success()` is called, so you can safely check `self._temporal_checker.is_complete()` in your `_success()` method. You can also use `metric_rollout.py` for stage tracking alongside either approach.

**Q: What happens if a sub-goal times out?**

A: If the sub-goal is optional and `allow_skip_optional=True`, it's skipped. Otherwise, the task fails.

**Q: Can I change the sequence at runtime?**

A: No, the sequence is defined at initialization. Reset the environment to change it.

**Q: How do I handle bimanual tasks?**

A: Define sub-goals for each arm's actions in the desired order:
```python
self._add_temporal_goal("left_arm_grasp", ...)
self._add_temporal_goal("right_arm_grasp", ...)
self._add_temporal_goal("bimanual_transfer", ...)
```

**Q: Can I nest sub-goals (hierarchical)?**

A: Not directly. Define a flat sequence representing the hierarchical order. For complex hierarchies, consider multiple checkers or custom logic.

**Q: Do ALL my sub-goals need to be temporal? What if only some actions need ordering?**

A: **No!** Temporal checking is modular. Use it to enforce order on specific sub-goals, then add other conditions in `_success()`. Example:

```python
# Temporal: Only enforce pick/place ORDER
self._add_temporal_goal("pick_red", ...)
self._add_temporal_goal("pick_blue", ...)

def _success(self):
    # Temporal ensures order, then check final stacking goal
    return self._temporal_checker.is_complete() and self._is_stacked()
```

See `sequential_pick_and_stack.py` for a complete example.

**Q: Why does a goal show a warning about being "already satisfied"?**

A: The temporal checker enforces that each goal must **transition from FALSE to TRUE** after becoming active. If a goal is already satisfied when it becomes active, this violates temporal ordering:

```python
# Example: Task requires "Pick red, THEN pick blue"
# Problem: Robot picked blue FIRST, then red
# Step 100: Blue picked (not checked yet)
# Step 200: Red picked → Goal #1 completes
# Step 201: Goal #2 becomes active, but blue is ALREADY picked!
# Result: Warning issued - goal must become FALSE first, then TRUE again
```

This prevents "pre-completion" where the robot completes steps out of order but the task still succeeds because the final states happen to be correct. To fix: ensure your robot performs actions in the correct temporal order, or release/reset objects between stages.

**Q: What's the difference between temporal success and MetricRolloutEval stage tracking?**

A: **Temporal Success Checker** controls task completion (the `success` property) - when it completes, the episode ends successfully. **MetricRolloutEval** (`_metric_stage()`) is for recording analytics and metrics - it tracks which stages were reached but doesn't control task success. You can use both together:

```python
class MyTask(RoboEvalEnv, MetricRolloutEval):
    USE_TEMPORAL_SUCCESS = True
    
    def _initialize_temporal_goals(self):
        # This controls task success
        self._add_temporal_goal("pick_object", lambda: self.is_grasped())
    
    def _on_step(self):
        super()._on_step()
        
        # This records metrics only
        if self.is_grasped():
            self._metric_stage(1)  # Records stage 1 reached
        
        self._metric_step()  # Records per-step metrics
```

---

## See Also

- `roboeval/utils/temporal_success_checker.py` - Implementation
- `roboeval/envs/examples/sequential_block_pickup.py` - Complete example
- `roboeval/utils/metric_rollout.py` - Complementary metrics system for analytics

---

**Happy temporal task design! 🎯**
