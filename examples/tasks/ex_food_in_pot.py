import time
from pathlib import Path

import mujoco as mj
import mujoco.viewer

from roboeval.envs.props.partnet import PARTNET_ASSETS_PATH
from roboeval.envs.props.ycb import YCB_ASSETS_PATH
from roboeval.utils.geometry import check_sites_intersection


RESOURCES_FOLDER = Path(__file__).parent.parent.parent / "resources"


def main() -> int:
    kitchenpot_file = PARTNET_ASSETS_PATH / "kitchenpot" / "mobility.xml"
    kitchenpot_spec = mj.MjSpec.from_file(str(kitchenpot_file.resolve()))
    kitchenpot_rootbody = kitchenpot_spec.worldbody.first_body()
    kitchenpot_rootbody.add_freejoint()
    kitchenpot_rootbody.pos = [0, 0, 0.5]

    apple_file = YCB_ASSETS_PATH / "013_apple" / "model_aabb.xml"
    apple_spec = mj.MjSpec.from_file(str(apple_file.resolve()))
    apple_rootbody = apple_spec.worldbody.first_body()
    apple_rootbody.add_freejoint()
    apple_rootbody.pos = [0.4, 0, 0.75]

    banana_file = YCB_ASSETS_PATH / "011_banana" / "model_aabb.xml"
    banana_spec = mj.MjSpec.from_file(str(banana_file.resolve()))
    banana_rootbody = banana_spec.worldbody.first_body()
    banana_rootbody.add_freejoint()
    banana_rootbody.pos = [-0.4, 0, 0.75]

    scene_file = RESOURCES_FOLDER / "empty_floor.xml"
    scene_spec = mj.MjSpec.from_file(str(scene_file.resolve()))
    attach_frame = scene_spec.worldbody.add_frame()
    attach_frame.attach_body(kitchenpot_rootbody, "prop-kitchenpot-", "")
    attach_frame.attach_body(apple_rootbody, "ycb-apple-", "")
    attach_frame.attach_body(banana_rootbody, "ycb-banana-", "")

    model: mj.MjModel = scene_spec.compile()
    data: mj.MjData = mj.MjData(model)

    with open("mjmodel.xml", "w") as fhandle:
        fhandle.write(scene_spec.to_xml())

    kitchenpot_site_name = "prop-kitchenpot-interior"
    apple_site_name = "ycb-apple-boundary"
    banana_site_name = "ycb-banana-boundary"

    kitchenpot_site_idx = mj.mj_name2id(
        model, mj.mjtObj.mjOBJ_SITE, kitchenpot_site_name
    )
    apple_site_idx = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, apple_site_name)
    banana_site_idx = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, banana_site_name)

    first_site_idx = kitchenpot_site_idx
    second_site_indices = [apple_site_idx, banana_site_idx]

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()

            mj.mj_step(model, data)

            num_items = len(second_site_indices)
            count_hits = 0
            for second_site_idx in second_site_indices:
                if check_sites_intersection(
                    model, data, first_site_idx, second_site_idx
                ):
                    count_hits += 1
                    model.site_rgba[second_site_idx] = [1, 0, 0, 0.25]
                else:
                    model.site_rgba[second_site_idx] = [0, 1, 0, 0.25]
            if count_hits >= num_items:
                model.site_rgba[first_site_idx] = [1, 0, 0, 0.25]
            else:
                model.site_rgba[first_site_idx] = [0, 1, 0, 0.25]

            viewer.sync()

            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
