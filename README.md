# Cobot Waste Segregation

A ROS 2 Jazzy simulation of a Panda arm sorting waste into blue and green bins. Gazebo runs the workcell and RGB-D camera, MoveIt plans the arm motions, and RViz displays the robot and detections.

## What is included

The ROS workspace lives in [`pick-place-robot`](pick-place-robot/).

| Package | Purpose |
| --- | --- |
| `pick_place_description` | Robot and camera description, Gazebo world, controller settings and RViz layout |
| `pick_place_perception` | YOLO inference, RGB-D localization and detection markers |
| `pick_place_moveit_config` | Panda planning groups, kinematics, limits and controllers |
| `pick_place_tasks` | C++ pick-and-place state machine and waste configuration |
| `pick_place_bringup` | Launches the complete simulation |

The configured sorting destinations are:

| Object | Category | Bin |
| --- | --- | --- |
| Plastic bottle | Dry | Blue |
| Egg | Dry | Blue |
| Apple | Wet | Green |
| Orange | Wet | Green |
| Banana | Wet | Green |

## Simulation screenshots

### Gazebo workcell

The Panda arm, waste objects and the blue and green bins in the simulated workcell.

![Gazebo workcell](docs/images/gazebo-workcell.png)

### RViz detections

The RViz view shows the robot and colored labels for detected waste.

![RViz waste detection labels](docs/images/rviz-detections.png)

### RGB-D perception visualization

A closer view of the RViz markers and camera point cloud during perception.

![RViz perception and point cloud](docs/images/rviz-perception.png)

## Setup

Use Ubuntu with ROS 2 Jazzy, Gazebo Harmonic, MoveIt 2, `ros_gz`, `gz_ros2_control`, `colcon` and `rosdep`. Install the Panda description package `moveit_resources_panda_description` as well.

Clone into a ROS workspace, or use your existing checkout.

```bash
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws/src
git clone https://github.com/VibhuDevs/Panda-arm-based-waste-segregation.git cobot_ros2
cd ~/ros2_ws/src/cobot_ros2/pick-place-robot
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src -r -y
```

Set up the inference environment with access to the system ROS Python packages. Keep NumPy on version 1.x for Jazzy's `cv_bridge` compatibility.

```bash
python3 -m venv --system-site-packages .venv-waste
source .venv-waste/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -r src/pick_place_perception/requirements-inference.txt
deactivate
```

The launch file expects `.venv-waste/bin/python3` in the workspace root, where the build creates `install/`. Set `WASTE_PYTHON` to an absolute Python executable path if your environment is elsewhere.

**Mesh paths:** the current workcell SDF contains absolute paths to `/home/vibhu/ros2_ws/src/pick-place-robot/src/pick_place_description/meshes/waste/`. For another checkout location, update the mesh URIs in `src/pick_place_description/worlds/pick_place_workcell.sdf` to the actual mesh paths before launching. The visual mesh directory is not installed by the description package's current CMake install rule.

## Build and launch

From `pick-place-robot`, in a terminal with ROS Jazzy sourced

```bash
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
ros2 launch pick_place_bringup pick_place.launch.py
```

Gazebo, RViz, MoveIt, the camera bridge, perception and the automatic task start together. To start the task manually, launch with `auto_start:=false`, then call the service from a sourced terminal.

```bash
ros2 service call /pick_place/start std_srvs/srv/Trigger '{}'
```

Launch options include `rviz:=false`, `auto_start:=false` and `gz_flags:='-s -r -v 3'` for a server without the Gazebo GUI.

## How it works

1. The camera publishes RGB, depth and camera calibration through the Gazebo bridge.
2. The localizer uses YOLO proposals and depth to estimate poses. In this simulation it associates proposals with known model locations and assigns the configured class and category. This is a simulation aid and does not establish real-world classification accuracy.
3. The task selects a target, plans a grasp and uses a Gazebo detachable joint to carry it to the matching bin. Banana detections receive priority.
4. The task releases the object and continues with further detected objects until the batch becomes idle.

## Inspect the system

```bash
ros2 topic echo /perception/detections --once
ros2 topic echo /perception/object_class
ros2 topic echo /perception/waste_category
ros2 topic echo /pick_place/status
ros2 node list
```

The localizer publishes `/perception/debug_image`, `/perception/object_marker`, `/perception/object_pose` and `/perception/objects` as well. If nothing moves, check the task status and launch output for initialization, controller, TF or inference errors. Check that the camera topics are publishing and that the mesh paths resolve. Restart the launch after rebuilding changes to C++ or the world.

## Configuration

- `src/pick_place_perception/config/object_localizer.yaml` controls camera topics, detection thresholds and simulation object associations.
- `src/pick_place_tasks/config/task.yaml` controls motion and bin positions.
- `src/pick_place_tasks/config/waste_registry.yaml` records object categories and destinations.
- `src/pick_place_description/worlds/pick_place_workcell.sdf` defines the workbench, bins and simulated objects.

Adding an object also requires its Gazebo grasp plugin, bridge topics and task mapping. Keep the simulation association coordinates consistent with the world.

## Model attribution and licensing

The included checkpoint is from [waste-sorting-model](https://github.com/siyad23/waste-sorting-model). See the [bundled notice](pick-place-robot/src/pick_place_perception/third_party/waste-sorting-model/NOTICE.md) for AGPL-3.0 terms and attribution to [the associated paper](https://doi.org/10.1016/j.rineng.2026.111286). The project includes a [license file](pick-place-robot/LICENSE); third-party components retain their respective licenses.
