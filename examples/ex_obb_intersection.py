import time

import mujoco as mj
import mujoco.viewer

from roboeval.utils.geometry import check_obb_intersection


TEST_SCENE_XML = """
<mujoco model="scene">
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="120" elevation="-20"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>

  <worldbody>
    <light pos="1 -1 1.5" dir="-1 1 -1" diffuse="0.5 0.5 0.5" directional="true"/>
    <body name="obj1" pos="-0.075 0 0">
      <joint type="ball"/>
      <geom name="col-obj1" size="0.025 0.125 0.125" type="box" rgba="0 1 0 1"/>
    </body>
    <body name="obj2" pos="0.075 0 0">
      <joint type="ball"/>
      <geom name="col-obj2" size="0.025 0.125 0.125" type="box" rgba="0 1 0 1"/>
    </body>
  </worldbody>
  <contact>
    <exclude body1="obj1" body2="obj2"/>
  </contact>
</mujoco>
"""


def main() -> int:
    model = mj.MjModel.from_xml_string(TEST_SCENE_XML)
    data = mj.MjData(model)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()

            obj1_idx = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "col-obj1")
            obj2_idx = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "col-obj2")

            pos1 = data.geom_xpos[obj1_idx]
            rot1 = data.geom_xmat[obj1_idx].reshape(3, 3)
            size1 = model.geom_size[obj1_idx]

            pos2 = data.geom_xpos[obj2_idx]
            rot2 = data.geom_xmat[obj2_idx].reshape(3, 3)
            size2 = model.geom_size[obj2_idx]

            if check_obb_intersection(pos1, rot1, size1, pos2, rot2, size2):
                model.geom_rgba[obj1_idx] = [1, 0, 0, 1]
                model.geom_rgba[obj2_idx] = [1, 0, 0, 1]
            else:
                model.geom_rgba[obj1_idx] = [0, 1, 0, 1]
                model.geom_rgba[obj2_idx] = [0, 1, 0, 1]

            mj.mj_step(model, data)

            viewer.sync()

            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
