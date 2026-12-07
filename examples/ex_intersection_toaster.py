import time

import mujoco as mj
import mujoco.viewer

from roboeval.envs.props.partnet import PARTNET_ASSETS_PATH
from roboeval.utils.geometry import check_obb_intersection


def check_intersection(
    hole_idx: int, toast_idx: int, model: mj.MjModel, data: mj.MjData
) -> bool:

    pos_hole = data.site_xpos[hole_idx]
    rot_hole = data.site_xmat[hole_idx].reshape(3, 3)
    size_hole = model.site_size[hole_idx]

    pos_toast = data.geom_xpos[toast_idx]
    rot_toast = data.geom_xmat[toast_idx].reshape(3, 3)
    size_toast = model.geom_size[toast_idx]

    return check_obb_intersection(
        pos_hole, rot_hole, size_hole, pos_toast, rot_toast, size_toast
    )


def main() -> int:
    scene_filepath = PARTNET_ASSETS_PATH / "toaster" / "scene.xml"
    model = mj.MjModel.from_xml_path(str(scene_filepath.resolve()))
    data = mj.MjData(model)

    HOLES_NAMES = [f"hole_{i + 1}" for i in range(4)]
    HOLES_INDICES = [
        mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, site_name)
        for site_name in HOLES_NAMES
    ]

    TOAST_NAMES = [f"toast{i + 1}" for i in range(4)]
    TOAST_INDICES = [
        mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, geom_name)
        for geom_name in TOAST_NAMES
    ]

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()

            for hole_idx in HOLES_INDICES:
                model.site_rgba[hole_idx] = [0, 1, 0, 0.25]

            for toast_idx in TOAST_INDICES:
                for hole_idx in HOLES_INDICES:
                    if check_intersection(hole_idx, toast_idx, model, data):
                        model.site_rgba[hole_idx] = [1, 0, 0, 0.25]

            mj.mj_step(model, data)

            viewer.sync()

            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
