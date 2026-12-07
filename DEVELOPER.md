# Some extra tips to keep in mind while developing the library

## YCB objects
To use these objects as normal props, use the `ycb.py` module. This defines a
generic object for any YCB object. You just have to download the dataset using
the provided script `tools/ycb_downloader.py`:

```bash
# This will download and place the YCB dataset in the correct folder location
python tools/ycb_downloader.py
```

Once you have the dataset loaded, you can generate the XML models that can be
used in MuJoCo using the `toosl/ycb_converter.py` helper script:

```bash
# This will grab the YCB models and create an XML in the right path in roboeval
python tools/ycb_converter.py
```

If you need to use a version of the YCB models that contains a bounding box, you
can use the `tools/ycb_boundary_calc.sh` script to process the YCB models and
save its AABB as a site in the model.

```bash
# This will process all YCB models and compute the AABB as a site
sh tools/ycb_boundary_calc.sh
```

An example of how to use these objects can be found in the `kitchen.py`
environment:

```python
from abc import ABC

import numpy as np

from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.ycb import YcbProp


class KitchenEnv(RoboEvalEnv, ABC):

    _PRESET_PATH = PRESETS_PATH / "kitchen.yaml"

    def _initialize_env(self):
        self.cracker_box = YcbProp("003_cracker_box", self._mojo)
        self.sugar_box = YcbProp("004_sugar_box", self._mojo)
        self.mustard_bottle = YcbProp("006_mustard_bottle", self._mojo)

    def _on_reset(self):
        self.cracker_box.set_pose(position=np.array([2.7, 2.0, 1.06]))
        self.sugar_box.set_pose(position=np.array([2.7, 1.5, 1.06]))
        self.mustard_bottle.set_pose(position=np.array([2.7, 1.75, 1.06]))
```

## Benchmark Environments
New benchmark environments will be placed under `roboeval/envs/$TASK_NAME$`. 

To visualize a specific environment, we can use one of the examples script to launch a barebones environment in MuJoCo. 

Edit the `examples/launch_reach_target_state.py` file as such
```python
"""An example of using RoboEval with state."""
from roboeval.action_modes import TorqueActionMode
from roboeval.envs.reach_target import ReachTarget
from roboeval.envs.stack_books import StackBooksEnv, PickSingleBookEnv, PickBookFromStackEnv, InsertBookInStackEnv


print("Running 1000 steps without pixels...")

## INSERT Target Environment to visualize
env = InsertBookInStackEnv( 
    action_mode=TorqueActionMode(floating_base=True),
    render_mode="human",
)

print("Observation Space:")
print(env.observation_space)
print("Action Space:")
print(env.action_space)

env.reset()
for i in range(10000):
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    img = env.render()
    if i % 200 == 0:
        env.reset()
env.close()

```

And simply run `python -m examples.launch_reach_target_state` to launch the custom environment.