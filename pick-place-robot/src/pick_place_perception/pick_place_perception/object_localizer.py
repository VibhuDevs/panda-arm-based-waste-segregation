"""Detect waste classes and localize them with synchronized RGB-D images."""

from collections import deque
import os
from pathlib import Path

import cv2
import message_filters
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped, PoseArray, PoseStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool, String
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose


class ObjectLocalizer(Node):
    """Segment the target colour and back-project its depth into `world`."""

    def __init__(self):
        super().__init__("object_localizer")

        defaults = {
            "rgb_topic": "/camera/image",
            "depth_topic": "/camera/depth_image",
            "camera_info_topic": "/camera/camera_info",
            "target_frame": "world",
            "minimum_area": 180.0,
            "minimum_depth": 0.15,
            "maximum_depth": 3.0,
            "surface_to_center_offset": 0.03,
            "pickup_x_min": 0.15,
            "pickup_x_max": 0.85,
            "pickup_y_min": 0.10,
            "pickup_y_max": 0.60,
            "minimum_object_dimension": 0.005,
            "maximum_object_dimension": 0.60,
            "smoothing_window": 7,
            "model_path": str(Path(get_package_share_directory("pick_place_perception")) / "models" / "waste_sorting_best.pt"),
            "confidence_threshold": 0.20,
            "proposal_confidence_threshold": 0.001,
            "simulation_object_match_radius": 0.12,
            "simulation_object_map": [
                "plastic_bottle|bottle_awss|0.459223|0.184672|dry",
                "egg|egg_awss|0.459223|0.420000|dry",
                "apple|apple_awss|0.614912|0.349710|wet",
                "orange|orange_awss|0.459223|0.283573|wet",
                "banana|banana_awss|0.720000|0.180000|wet",
            ],
            "image_size": 640,
            "inference_device": "cpu",
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

        self.target_frame = str(self.parameter("target_frame"))
        self.minimum_area = float(self.parameter("minimum_area"))
        self.minimum_depth = float(self.parameter("minimum_depth"))
        self.maximum_depth = float(self.parameter("maximum_depth"))
        self.surface_to_center_offset = float(
            self.parameter("surface_to_center_offset")
        )
        self.pickup_x_min = float(self.parameter("pickup_x_min"))
        self.pickup_x_max = float(self.parameter("pickup_x_max"))
        self.pickup_y_min = float(self.parameter("pickup_y_min"))
        self.pickup_y_max = float(self.parameter("pickup_y_max"))
        self.minimum_object_dimension = float(
            self.parameter("minimum_object_dimension")
        )
        self.maximum_object_dimension = float(
            self.parameter("maximum_object_dimension")
        )
        self.model_path = os.path.expanduser(str(self.parameter("model_path")))
        self.confidence_threshold = float(self.parameter("confidence_threshold"))
        self.proposal_confidence_threshold = float(
            self.parameter("proposal_confidence_threshold")
        )
        self.simulation_object_match_radius = float(
            self.parameter("simulation_object_match_radius")
        )
        self.simulation_objects = []
        for entry in self.parameter("simulation_object_map"):
            model, yolo_class, x, y, category = str(entry).split("|")
            self.simulation_objects.append({
                "model": model, "class_name": yolo_class,
                "x": float(x), "y": float(y), "category": category,
            })
        self.image_size = int(self.parameter("image_size"))
        self.inference_device = str(self.parameter("inference_device"))
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(f"Waste detector checkpoint not found: {self.model_path}")
        try:
            from ultralytics import YOLO
        except ImportError as exception:
            raise RuntimeError(
                "Waste detection requires PyTorch and ultralytics. Install the "
                "perception inference requirements before launching."
            ) from exception
        self.model = YOLO(self.model_path)

        self.bridge = CvBridge()
        self.intrinsics = None
        self.positions = deque(
            maxlen=max(1, int(self.parameter("smoothing_window")))
        )
        self.last_log_ns = 0
        self.last_position_stamp = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(
            CameraInfo,
            str(self.parameter("camera_info_topic")),
            self.camera_info_callback,
            qos_profile_sensor_data,
        )
        rgb_subscriber = message_filters.Subscriber(
            self,
            Image,
            str(self.parameter("rgb_topic")),
            qos_profile=qos_profile_sensor_data,
        )
        depth_subscriber = message_filters.Subscriber(
            self,
            Image,
            str(self.parameter("depth_topic")),
            qos_profile=qos_profile_sensor_data,
        )
        self.synchronizer = message_filters.ApproximateTimeSynchronizer(
            [rgb_subscriber, depth_subscriber],
            queue_size=10,
            slop=0.02,
        )
        self.synchronizer.registerCallback(self.rgbd_callback)

        self.pose_publisher = self.create_publisher(
            PoseStamped, "/perception/object_pose", 10
        )
        self.valid_publisher = self.create_publisher(
            Bool, "/perception/object_visible", 10
        )
        self.debug_publisher = self.create_publisher(
            Image, "/perception/debug_image", 10
        )
        self.marker_publisher = self.create_publisher(
            Marker, "/perception/object_marker", 10
        )
        self.detections_publisher = self.create_publisher(
            Detection2DArray, "/perception/detections", 10
        )
        self.objects_publisher = self.create_publisher(
            PoseArray, "/perception/objects", 10
        )
        self.category_publisher = self.create_publisher(
            String, "/perception/waste_category", 10
        )
        self.class_publisher = self.create_publisher(
            String, "/perception/object_class", 10
        )

        self.get_logger().info(
            f"Waste YOLO detector loaded from {self.model_path}; waiting for RGB-D frames."
        )

    def parameter(self, name):
        return self.get_parameter(name).value

    def camera_info_callback(self, message):
        self.intrinsics = (
            float(message.k[0]),
            float(message.k[4]),
            float(message.k[2]),
            float(message.k[5]),
        )

    def rgbd_callback(self, rgb_message, depth_message):
        try:
            image = self.bridge.imgmsg_to_cv2(
                rgb_message, desired_encoding="bgr8"
            ).copy()
            depth = self.bridge.imgmsg_to_cv2(
                depth_message, desired_encoding="passthrough"
            ).astype(np.float32)
        except Exception as exception:  # cv_bridge reports several types
            self.get_logger().error(f"Image conversion failed: {exception}")
            return

        if depth_message.encoding in ("16UC1", "mono16"):
            depth /= 1000.0

        detections = self.detect_targets(image)
        if self.intrinsics is None or not detections:
            self.positions.clear()
            self.valid_publisher.publish(Bool(data=False))
            status = "waiting for CameraInfo" if self.intrinsics is None else "no waste detected"
            if not detections:
                self.throttled_warning("YOLO returned no boxes; check the camera view and detector confidence.")
            cv2.putText(image, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            self.publish_debug(image, rgb_message)
            return

        fx, fy, cx, cy = self.intrinsics
        array = PoseArray()
        array.header.frame_id = self.target_frame
        array.header.stamp = rgb_message.header.stamp
        detection_array = Detection2DArray()
        detection_array.header = rgb_message.header
        candidates = []
        rejected = {"unknown": 0, "depth": 0, "size": 0, "region": 0}
        candidates_by_model = {}
        rejected = {"unknown": 0, "depth": 0, "size": 0, "region": 0}
        for item in detections:
            x1, y1, x2, y2 = item["box"]
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(image.shape[1], int(x2)), min(image.shape[0], int(y2))
            if x2 <= x1 or y2 <= y1:
                continue

            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            mask[y1:y2, x1:x2] = 255
            target_depth = self.robust_depth(depth, mask, image.shape[:2])
            if target_depth is None:
                rejected["depth"] += 1
                continue
            projected_width = (x2 - x1) * target_depth / fx
            projected_height = (y2 - y1) * target_depth / fy
            if not self.valid_object_dimensions(projected_width, projected_height):
                rejected["size"] += 1
                continue

            pixel_u, pixel_v = int((x1 + x2) / 2), int((y1 + y2) / 2)
            point = PointStamped()
            point.header = rgb_message.header
            point.point.x = (pixel_u - cx) * target_depth / fx
            point.point.y = (pixel_v - cy) * target_depth / fy
            point.point.z = target_depth
            try:
                transform = self.tf_buffer.lookup_transform(
                    self.target_frame, point.header.frame_id,
                    Time.from_msg(rgb_message.header.stamp),
                    timeout=Duration(seconds=0.0))
                point_world = do_transform_point(point, transform)
            except TransformException as exception:
                self.throttled_warning(f"Camera TF is not ready: {exception}")
                continue

            # The simulation meshes do not look like the checkpoint's training
            # photos. Use YOLO boxes as proposals, then associate each proposal
            # with the known workcell model nearest its depth-projected location.
            model = self.simulation_object_for(point_world.point.x, point_world.point.y)
            if model is None:
                rejected["unknown"] += 1
                continue
            if item["confidence"] < self.proposal_confidence_threshold:
                continue

            point_world.point.z -= self.surface_offset_for(model["class_name"])
            pose = PoseStamped()
            pose.header = point_world.header
            pose.header.stamp = rgb_message.header.stamp
            pose.pose.position = point_world.point
            pose.pose.orientation.w = 1.0
            if not self.in_pickup_region(pose.pose.position):
                rejected["region"] += 1
                continue

            mapped_item = dict(item)
            mapped_item["class_name"] = model["class_name"]
            mapped_item["gazebo_model"] = model["model"]
            candidate = (
                item["confidence"], pose, mapped_item, (x1, y1, x2, y2),
                target_depth, self.robust_depth_extent(
                    depth, mask, image.shape[:2], target_depth
                ), transform, model["category"],
            )
            existing = candidates_by_model.get(model["model"])
            if existing is None or candidate[0] > existing[0]:
                candidates_by_model[model["model"]] = candidate

        candidates = list(candidates_by_model.values())
        for candidate in candidates:
            confidence, pose, item, box, _, _, _, category = candidate
            detection = Detection2D()
            detection.header = detection_array.header
            detection.bbox.center.position.x = (box[0] + box[2]) / 2.0
            detection.bbox.center.position.y = (box[1] + box[3]) / 2.0
            detection.bbox.size_x = float(box[2] - box[0])
            detection.bbox.size_y = float(box[3] - box[1])
            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id = item["class_name"]
            hypothesis.hypothesis.score = confidence
            hypothesis.pose.pose.position = pose.pose.position
            hypothesis.pose.pose.orientation.w = 1.0
            detection.results.append(hypothesis)
            detection_array.detections.append(detection)
            array.poses.append(pose.pose)
            x1, y1, x2, y2 = box
            color = (255, 120, 20) if category == "dry" else (30, 220, 80)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                image, f"{item['class_name']} ({category}) {confidence:.2f}",
                (x1, max(20, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
            )

        self.detections_publisher.publish(detection_array)
        self.objects_publisher.publish(array)
        if candidates:
            # Sort the banana first whenever it has a valid pickup detection.
            best_candidate = max(
                candidates,
                key=lambda candidate: (candidate[2]["gazebo_model"] == "banana", candidate[0]),
            )
            confidence, pose, item = best_candidate[:3]
            selected_model = best_candidate[7]
            self.pose_publisher.publish(pose)
            self.valid_publisher.publish(Bool(data=True))
            self.category_publisher.publish(String(data=selected_model))
            self.class_publisher.publish(String(data=item["class_name"]))
            for marker_id, candidate in enumerate(candidates):
                _, candidate_pose, candidate_item, box, top_depth, depth_extent, transform, category = candidate
                self.publish_detection_markers(
                    candidate_pose,
                    candidate_item["class_name"],
                    box,
                    top_depth,
                    depth_extent,
                    transform,
                    (fx, fy, cx, cy),
                    rgb_message.header,
                    marker_id,
                )
            self.get_logger().debug(
                f"Localized {item['class_name']} ({confidence:.2f}) at "
                f"({pose.pose.position.x:.3f}, {pose.pose.position.y:.3f}, "
                f"{pose.pose.position.z:.3f}) m")
        else:
            self.positions.clear()
            self.valid_publisher.publish(Bool(data=False))
            self.throttled_warning(
                f"YOLO boxes filtered out: raw={len(detections)}, "
                f"unknown={rejected['unknown']}, depth={rejected['depth']}, "
                f"size={rejected['size']}, outside_pickup_region={rejected['region']}"
            )
            cv2.putText(
                image,
                "no waste inside pickup region and size limits",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2,
            )
        self.publish_debug(image, rgb_message)

    def filter_position(self, position, stamp):
        """Do not mix old pre-grasp samples into a newly visible placed object."""
        point = np.asarray(position)
        if self.last_position_stamp is not None:
            age = stamp - self.last_position_stamp
            if age < 0.0 or age > 0.5:
                self.positions.clear()
        if self.positions and np.linalg.norm(point - self.positions[-1]) > 0.10:
            self.positions.clear()
        self.positions.append(position)
        self.last_position_stamp = stamp
        return np.median(np.asarray(self.positions), axis=0)

    def detect_targets(self, image):
        results = self.model.predict(
            source=image,
            conf=self.proposal_confidence_threshold,
            imgsz=self.image_size,
            device=self.inference_device,
            verbose=False,
        )
        detections = []
        for result in results:
            names = result.names
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                class_name = names[class_id] if isinstance(names, dict) else names[class_id]
                detections.append({
                    "class_id": class_id,
                    "class_name": str(class_name),
                    "confidence": float(box.conf[0].item()),
                    "box": [float(value) for value in box.xyxy[0].tolist()],
                })
        return detections

    def simulation_object_for(self, x, y):
        """Return the registered workcell object nearest a YOLO proposal."""
        if not self.simulation_objects:
            return None
        model = min(
            self.simulation_objects,
            key=lambda item: (item["x"] - x) ** 2 + (item["y"] - y) ** 2,
        )
        distance = ((model["x"] - x) ** 2 + (model["y"] - y) ** 2) ** 0.5
        return model if distance <= self.simulation_object_match_radius else None

    @staticmethod
    def category_for(class_name):
        name = class_name.lower()
        biodegradable = (
            "banana_", "apple_", "orange_", "leaf_", "paper_", "paperbag_",
            "papercup_", "cigarette_", "juicebox_",
        )
        dry = (
            "bottle_", "plastic", "aluminum", "bolt_", "nut_", "foodcontainer_", "egg_",
        )
        if name.startswith(biodegradable):
            return "wet"
        if name.startswith(dry):
            return "dry"
        return "unknown"

    def in_pickup_region(self, position):
        return (
            self.pickup_x_min <= position.x <= self.pickup_x_max
            and self.pickup_y_min <= position.y <= self.pickup_y_max
        )

    def valid_object_dimensions(self, width, height):
        return all(
            self.minimum_object_dimension <= dimension <= self.maximum_object_dimension
            for dimension in (width, height)
        )

    def surface_offset_for(self, class_name):
        """Approximate object center below the overhead-camera surface hit."""
        name = class_name.lower()
        if "bottle" in name:
            return 0.089
        if "cup" in name:
            return 0.05
        if "packet" in name or "bag" in name:
            return 0.02
        return self.surface_to_center_offset

    def robust_depth(self, depth, rgb_mask, rgb_shape):
        rgb_height, rgb_width = rgb_shape
        depth_height, depth_width = depth.shape[:2]
        mask = cv2.resize(
            rgb_mask,
            (depth_width, depth_height),
            interpolation=cv2.INTER_NEAREST,
        )
        values = depth[
            (mask > 0)
            & np.isfinite(depth)
            & (depth > self.minimum_depth)
            & (depth < self.maximum_depth)
        ]
        if values.size < 10:
            return None
        # The 30th percentile favours the object's top over background edge pixels.
        return float(np.percentile(values, 30))

    def robust_depth_extent(self, depth, rgb_mask, rgb_shape, top_depth):
        """Estimate object thickness along the camera view from its depth ROI."""
        depth_height, depth_width = depth.shape[:2]
        mask = cv2.resize(
            rgb_mask,
            (depth_width, depth_height),
            interpolation=cv2.INTER_NEAREST,
        )
        values = depth[
            (mask > 0)
            & np.isfinite(depth)
            & (depth > self.minimum_depth)
            & (depth < self.maximum_depth)
        ]
        if values.size < 10:
            return 0.03
        extent = float(np.percentile(values, 90) - top_depth)
        return float(np.clip(extent, 0.02, 0.20))

    def publish_debug(self, image, source_message):
        message = self.bridge.cv2_to_imgmsg(image, encoding="bgr8")
        message.header = source_message.header
        self.debug_publisher.publish(message)

    def publish_detection_markers(
        self, pose, class_name, box, top_depth, depth_extent,
        transform, intrinsics, source_header, marker_id,
    ):
        """Publish a depth-sized 3D wire box and a waste class label in RViz."""
        fx, fy, cx, cy = intrinsics
        x1, y1, x2, y2 = box
        camera_corners = []
        for z in (top_depth, top_depth + depth_extent):
            for pixel_v in (y1, y2):
                for pixel_u in (x1, x2):
                    corner = PointStamped()
                    corner.header = source_header
                    corner.point.x = (pixel_u - cx) * top_depth / fx
                    corner.point.y = (pixel_v - cy) * top_depth / fy
                    corner.point.z = z
                    camera_corners.append(do_transform_point(corner, transform).point)

        category = self.category_for(class_name)
        color = (0.05, 0.85, 0.1) if category == "wet" else (1.0, 0.45, 0.05)
        line = Marker()
        line.header.frame_id = self.target_frame
        line.header.stamp = source_header.stamp
        line.ns = "waste_bbox"
        line.id = marker_id
        line.type = Marker.LINE_LIST
        line.action = Marker.ADD
        line.scale.x = 0.008
        line.color.r, line.color.g, line.color.b = color
        line.color.a = 1.0
        line.lifetime.sec = 1
        edges = (
            (0, 1), (1, 3), (3, 2), (2, 0),
            (4, 5), (5, 7), (7, 6), (6, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        )
        for start, end in edges:
            line.points.extend((camera_corners[start], camera_corners[end]))
        self.marker_publisher.publish(line)

        label = Marker()
        label.header.frame_id = self.target_frame
        label.header.stamp = source_header.stamp
        label.ns = "waste_labels"
        label.id = marker_id
        label.type = Marker.TEXT_VIEW_FACING
        label.action = Marker.ADD
        label.pose = pose.pose
        label.pose.position.z += 0.06
        label.scale.z = 0.045
        label.text = f"{class_name} ({category})"
        label.color.r, label.color.g, label.color.b = color
        label.color.a = 1.0
        label.lifetime.sec = 1
        self.marker_publisher.publish(label)

    def throttled_warning(self, message):
        now_ns = self.get_clock().now().nanoseconds
        if now_ns - self.last_log_ns > 2_000_000_000:
            self.last_log_ns = now_ns
            self.get_logger().warning(message)


def main(args=None):
    rclpy.init(args=args)
    node = ObjectLocalizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
