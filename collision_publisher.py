#!/usr/bin/env python3
import math
from typing import Tuple, List

import rclpy
from rclpy.node import Node
from shape_msgs.msg import SolidPrimitive
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject, PlanningScene


# --- Quaternion helpers (yaw-only + generic operations) ---
def quaternion_from_yaw(yaw: float) -> Tuple[float, float, float, float]:
    half = yaw / 2.0
    return (0.0, 0.0, math.sin(half), math.cos(half))


def quat_multiply(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    x = aw * bx + ax * bw + ay * bz - az * by
    y = aw * by - ax * bz + ay * bw + az * bx
    z = aw * bz + ax * by - ay * bx + az * bw
    w = aw * bw - ax * bx - ay * by - az * bz
    return (x, y, z, w)


def rotate_vector_by_quat(v, q):
    vx, vy, vz = v
    qx, qy, qz, qw = q

    ix = qw * vx + qy * vz - qz * vy
    iy = qw * vy + qz * vx - qx * vz
    iz = qw * vz + qx * vy - qy * vx
    iw = -qx * vx - qy * vy - qz * vz

    rx = ix * qw + iw * -qx + iy * -qz - iz * -qy
    ry = iy * qw + iw * -qy + iz * -qx - ix * -qz
    rz = iz * qw + iw * -qz + ix * -qy - iy * -qx
    return (rx, ry, rz)


# ----------------------------------------------------------------------
# Main Node
# ----------------------------------------------------------------------
class CollisionPublisher(Node):
    def __init__(self):
        super().__init__('collision_publisher')

        #
        # ★★ DEFAULT PARAMETERS NOW MATCH ORIGINAL ABSOLUTE WORLD POSITIONS ★★
        #
        self.declare_parameters(
            namespace='',
            parameters=[
                # Table group reference (absolute world position of table center)
                ('table_point', [0.6985, 0.3556, 0.14605]),
                ('table_yaw', 0.0),
                ('table_frame', 'world'),

                # Wheelchair group reference (original wall center)
                ('wheelchair_point', [0.0, -0.39, 0.12065]),
                ('wheelchair_yaw', 0.0),
                ('wheelchair_frame', 'world'),
            ]
        )

        self.scene_pub = self.create_publisher(PlanningScene, 'planning_scene', 10)
        self.timer = self.create_timer(1.0, self.publish_objects)
        self.get_logger().info("CollisionPublisher node started with original default positions")

    # ---- message helpers ----
    def make_box_primitive(self, size: List[float]) -> SolidPrimitive:
        box = SolidPrimitive()
        box.type = SolidPrimitive.BOX
        box.dimensions = list(size)
        return box

    def make_pose(self, position, yaw=0.0):
        p = Pose()
        p.position.x, p.position.y, p.position.z = position
        q = quaternion_from_yaw(yaw)
        p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = q
        return p

    def apply_base_to_local(self, base: Pose, local: Pose):
        out = Pose()

        bq = (base.orientation.x, base.orientation.y,
              base.orientation.z, base.orientation.w)

        local_pos = (local.position.x, local.position.y, local.position.z)
        rotated = rotate_vector_by_quat(local_pos, bq)

        out.position.x = base.position.x + rotated[0]
        out.position.y = base.position.y + rotated[1]
        out.position.z = base.position.z + rotated[2]

        lq = (local.orientation.x, local.orientation.y,
              local.orientation.z, local.orientation.w)
        rx, ry, rz, rw = quat_multiply(bq, lq)
        out.orientation.x = rx
        out.orientation.y = ry
        out.orientation.z = rz
        out.orientation.w = rw
        return out

    # ------------------------------------------------------------------
    # Publisher
    # ------------------------------------------------------------------
    def publish_objects(self):
        # Load parameters
        table_point = tuple(self.get_parameter('table_point').value)
        table_yaw = float(self.get_parameter('table_yaw').value)
        table_frame = str(self.get_parameter('table_frame').value)

        wheel_point = tuple(self.get_parameter('wheelchair_point').value)
        wheel_yaw = float(self.get_parameter('wheelchair_yaw').value)
        wheel_frame = str(self.get_parameter('wheelchair_frame').value)

        # Base poses
        base_table_pose = self.make_pose(table_point, table_yaw)
        base_wheel_pose = self.make_pose(wheel_point, wheel_yaw)

        scene = PlanningScene()
        scene.is_diff = True

        # --------------------------------------------------
        # Original ABSOLUTE POSITIONS (same as your working code)
        # --------------------------------------------------

        # --- Wheelchair group ---
        wall_size = [0.51, 0.5, 0.2413]
        wall_y = -0.39
        wall_z = wall_size[2] / 2
        wall_abs_pose = self.make_pose((0.0, wall_y, wall_z))

        person_size = [0.3048, 0.5, 1.143]
        person_abs_pose = self.make_pose((0.0, wall_y, wall_size[2]))

        wheelchair_ref = (wall_abs_pose.position.x,
                          wall_abs_pose.position.y,
                          wall_abs_pose.position.z)

        def abs_to_local(abs_pose: Pose, ref):
            local = Pose()
            local.position.x = abs_pose.position.x - ref[0]
            local.position.y = abs_pose.position.y - ref[1]
            local.position.z = abs_pose.position.z - ref[2]
            local.orientation = abs_pose.orientation
            return local

        # Construct wheelchair object
        wheelchair = CollisionObject()
        wheelchair.id = "wheelchair"
        wheelchair.header.frame_id = wheel_frame
        wheelchair.operation = CollisionObject.ADD
        wheelchair.primitives.append(self.make_box_primitive(wall_size))
        wheelchair.primitive_poses.append(abs_to_local(wall_abs_pose, wheelchair_ref))
        wheelchair.primitives.append(self.make_box_primitive(person_size))
        wheelchair.primitive_poses.append(abs_to_local(person_abs_pose, wheelchair_ref))

        # --- Table + Shelf group ---
        table_size = [0.762, 1.8288, 0.2921]
        table_abs_pose = self.make_pose((0.6985, 0.3556, 0.14605))

        # Shelf geometry
        shelf_outer_size = [0.3048, 1.1176, 0.5842]
        table_edge_to_shelf = 0.4572
        shelf_origin_x = 0.3175 + table_edge_to_shelf
        shelf_origin_y = 0.0
        shelf_origin_z = table_size[2]

        shelf_thickness = 0.02
        half_shelf_thickness = shelf_thickness / 2.0
        bottom_to_shelf1 = 0.073025
        bottom_to_shelf2 = 0.23495
        bottom_to_top = 0.5842
        shelf_heights = [
            bottom_to_shelf1 - half_shelf_thickness,
            bottom_to_shelf2 - half_shelf_thickness,
            bottom_to_top - half_shelf_thickness,
        ]
        shelf1_to_shelf2 = bottom_to_shelf2 - bottom_to_shelf1
        shelf2_to_top = bottom_to_top - bottom_to_shelf2
        left_to_part1 = 0.37465

        table_shelf = CollisionObject()
        table_shelf.id = "table_shelf"
        table_shelf.header.frame_id = table_frame
        table_shelf.operation = CollisionObject.ADD

        table_ref = (table_abs_pose.position.x,
                     table_abs_pose.position.y,
                     table_abs_pose.position.z)

        # Collect absolute poses
        prims = []

        prims.append((self.make_box_primitive(table_size), table_abs_pose))

        # Shelf boards
        for z_rel in shelf_heights:
            z = shelf_origin_z + z_rel + shelf_thickness / 2
            pose = self.make_pose((shelf_origin_x + shelf_outer_size[0] / 2, 0.0, z))
            prims.append((self.make_box_primitive([shelf_outer_size[0], shelf_outer_size[1], shelf_thickness]), pose))

        # Side panels
        left_pose = self.make_pose(
            (shelf_origin_x + shelf_outer_size[0]/2,
             shelf_origin_y - shelf_outer_size[1]/2,
             shelf_origin_z + shelf_outer_size[2]/2)
        )
        prims.append((self.make_box_primitive([shelf_outer_size[0], 0.02, shelf_outer_size[2]]), left_pose))

        right_pose = self.make_pose(
            (shelf_origin_x + shelf_outer_size[0]/2,
             shelf_origin_y + shelf_outer_size[1]/2,
             shelf_origin_z + shelf_outer_size[2]/2)
        )
        prims.append((self.make_box_primitive([shelf_outer_size[0], 0.02, shelf_outer_size[2]]), right_pose))

        # Back panel
        back_pose = self.make_pose(
            (shelf_origin_x + shelf_outer_size[0] - 0.01,
             0.0,
             shelf_origin_z + shelf_outer_size[2]/2)
        )
        prims.append((self.make_box_primitive([0.02, shelf_outer_size[1], shelf_outer_size[2]]), back_pose))

        # Bottom panel
        bottom_pose = self.make_pose(
            (shelf_origin_x,
             0.0,
             shelf_origin_z + bottom_to_shelf1/2)
        )
        prims.append((self.make_box_primitive([0.02, shelf_outer_size[1], bottom_to_shelf1 - half_shelf_thickness]), bottom_pose))

        # Vertical dividers
        middle_to_part = (shelf_outer_size[1]/2) - left_to_part1

        pose = self.make_pose(
            (shelf_origin_x + shelf_outer_size[0]/2,
             middle_to_part,
             shelf_origin_z + shelf1_to_shelf2)
        )
        prims.append((self.make_box_primitive([shelf_outer_size[0], 0.02, shelf1_to_shelf2]), pose))

        pose = self.make_pose(
            (shelf_origin_x + shelf_outer_size[0]/2,
             -middle_to_part,
             shelf_origin_z + shelf1_to_shelf2)
        )
        prims.append((self.make_box_primitive([shelf_outer_size[0], 0.02, shelf1_to_shelf2]), pose))

        pose = self.make_pose(
            (shelf_origin_x + shelf_outer_size[0]/2,
             0.0,
             shelf_origin_z + bottom_to_shelf1 + shelf2_to_top - shelf_thickness/2)
        )
        prims.append((self.make_box_primitive([shelf_outer_size[0], 0.02, shelf2_to_top]), pose))

        # Convert ABS → local
        for prim, abs_pose in prims:
            local = Pose()
            local.position.x = abs_pose.position.x - table_ref[0]
            local.position.y = abs_pose.position.y - table_ref[1]
            local.position.z = abs_pose.position.z - table_ref[2]
            local.orientation = abs_pose.orientation
            table_shelf.primitives.append(prim)
            table_shelf.primitive_poses.append(local)

        # Apply transforms
        wheelchair.primitive_poses = [self.apply_base_to_local(base_wheel_pose, lp)
                                      for lp in wheelchair.primitive_poses]

        table_shelf.primitive_poses = [self.apply_base_to_local(base_table_pose, lp)
                                       for lp in table_shelf.primitive_poses]

        # Publish
        scene.world.collision_objects.append(wheelchair)
        scene.world.collision_objects.append(table_shelf)
        self.scene_pub.publish(scene)

        self.get_logger().info(f"Published scene with Option B defaults")


def main(args=None):
    rclpy.init(args=args)
    node = CollisionPublisher()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
