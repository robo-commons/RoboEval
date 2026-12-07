# RoboEval

[**RoboEval: Where Robotic Manipulation Meets Structured and Scalable Evaluation**](https://www.arxiv.org/abs/2507.00435)  
[Yi Ru Wang](https://helen9975.github.io/)<sup>1</sup>, [Carter Ung](https://carteruh.github.io/)<sup>1</sup>, [Grant Tannert](https://www.linkedin.com/in/grant-tannert/)<sup>1</sup>, [Jiafei Duan](https://www.duanjiafei.com)<sup>1,2</sup>,  [Josephine Li](https://www.linkedin.com/in/josephine-li-90ba02324/)<sup>1</sup>, [Amy Le](https://www.linkedin.com/in/amyle139/)<sup>1</sup>, [Rishabh Oswal](https://www.linkedin.com/in/rishabh-oswal/)<sup>1</sup>, [Markus Grotz](https://www.markusgrotz.com/)<sup>1</sup>,  [Wilbert Pumacay](https://wpumacay.github.io/)<sup>1</sup>, [Yuquan Deng](https://www.linkedin.com/in/yuquand/)<sup>2</sup>, [Ranjay Krishna](https://ranjaykrishna.com/index.html)<sup>1,2</sup>, [Dieter Fox](https://homes.cs.washington.edu/~fox/)<sup>*1</sup>,  [Siddhartha Srinivasa](https://goodrobot.ai/)<sup>*1</sup>

<sup>1</sup>University of Washington, <sup>2</sup>Allen Institute for AI, <sup>*</sup>Equal advising



RoboEval is a structured benchmark for bimanual manipulation, featuring diverse tasks with varying coordination and complexity. Unlike existing benchmarks that evaluate policies solely based on task success, RoboEval introduces an initial suite of tiered, semantically diverse manipulation tasks with fine-grained diagnostic metrics to probe the capabilities and failure modes of learning-based agents. Our benchmark provides an initial set of 8 tasks, with 4-5 variations each, that target specific skills such as coordination, precision, and interaction under variability, and are accompanied with 3,000+ total human-collected demonstrations. It additionally includes a standardized asset library—collision meshes, annotated sites, and manipulable objects—for building and augmenting tasks with spatial perturbations and distractors; a VR-based teleoperation interface enables realistic data collection; and rich evaluation tools that go beyond binary success, measuring task progression, coordination, trajectory efficiency, and spatial proximity.

For more information, please visit our [full documentation site](https://josephinel6.github.io/roboeval-documentation/)

## Install

```commandline
git clone https://github.com/robo-commons/RoboEval
cd RoboEval
git submodule update --init thirdparty/mujoco_menagerie thirdparty/tsr
conda create -n roboeval python=3.10
conda activate roboeval
pip install -e .
```

## Download Data
Download relevant datasets from [here](https://drive.google.com/drive/folders/1Tf0GXwpqpHTeL-hM4dU86-X1fKBxcEMp?usp=share_link) 

### Teleop example
```commandline
cd PATH_TO_ROBOEVAL
python -m roboeval.data_collection.demo_recorder input_mode=Keyboard robot="Bimanual Panda" env="Empty Environment"
```

## Tasks

| Task                                                                                                                  | Description                                                                                                                | Preview                                                                                                         |
| --------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| [BreadInToaster](https://josephinel6.github.io/roboeval-documentation/data/tasks/bread-in-toaster.html)              | This task involves picking up a piece of toast that’s standing upright and dropping it into one of the slots of a toaster. | <img src="https://josephinel6.github.io/roboeval-documentation/_images/bread_in_toaster.png" width=320>        |
| [LiftPot](https://josephinel6.github.io/roboeval-documentation/data/tasks/lift-pot.html)                             | Grip the kitchen pot by its handles and raise it above the table.                                                          | <img src="https://josephinel6.github.io/roboeval-documentation/_images/lift_pot.png" width=320>                |
| [LiftTray](https://josephinel6.github.io/roboeval-documentation/data/tasks/lift-tray.html)                           | Grasp the breakfast tray with the two grippers and lift it clear of the source table.                                      | <img src="https://josephinel6.github.io/roboeval-documentation/_images/lift_tray.png" width=320>               |
| [PackBox](https://josephinel6.github.io/roboeval-documentation/data/tasks/pack-box.html)                             | Have each arm interact with the two-flap packing box and close both flaps until the opening is fully covered.              | <img src="https://josephinel6.github.io/roboeval-documentation/_images/pack_box.png" width=320>                |
| [PickSingleBookFromTable](https://josephinel6.github.io/roboeval-documentation/data/tasks/pick-book-from-table.html) | Grip the target book on the table and lift it up.                                                                          | <img src="https://josephinel6.github.io/roboeval-documentation/_images/pick_single_book.png" width=320>        |
| [RotateValve](https://josephinel6.github.io/roboeval-documentation/data/tasks/rotate-valve.html)                     | Rotate each valve counterclockwise.                                                                                        | <img src="https://josephinel6.github.io/roboeval-documentation/_images/rotate_valve.png" width=320>            |
| [StackSingleBookShelf](https://josephinel6.github.io/roboeval-documentation/data/tasks/stack-single-book-shelf.html) | Pick up the book from the table and place it in contact with one of the shelves.                                           | <img src="https://josephinel6.github.io/roboeval-documentation/_images/stack_single_book_shelf.png" width=320> |
| [StackTwoCubes](https://josephinel6.github.io/roboeval-documentation/data/tasks/stack-two-cubes.html)                | Manipulate two cubes placed on the table so that they are stacked.                                                         | <img src="https://josephinel6.github.io/roboeval-documentation/_images/stack_two_blocks.png" width=320>        |

## License

RoboEval is released under the [Apache License 2.0](LICENSE). It builds on [BiGym](https://github.com/chernyadev/bigym).

## Optional task authoring

[RoboCommons](https://github.com/robo-commons/robocommons) is a separate
repository and consumes RoboEval as a pinned framework submodule. Native RoboEval
tasks run without RoboCommons. To generate new RoboEval tasks from language, follow
RoboCommons' setup instructions and run `robocommons-author --domain blocks -i` (or `--domain kitchen -i`).
