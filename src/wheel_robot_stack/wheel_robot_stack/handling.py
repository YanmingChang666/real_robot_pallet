"""Measured-box checks shared by pickup, transport and release."""
import math


def rotation_matrix(pose):
    if len(pose) != 7 or not all(math.isfinite(v) for v in pose):
        raise ValueError('box feedback is missing a valid XYZ  and quaternion')
    x, y, z, w = pose[3:]
    norm = math.sqrt(x*x+y*y+z*z+w*w)
    if norm < 1e-6:
        raise ValueError('the box quaternion is invalid')
    x,y,z,w = (v/norm for v in (x,y,z,w))
    return ((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)),
            (2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)),
            (2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)))


def signed_box_yaw(pose):
    """Yaw of the box's local X axis, folded into [-90, 90] degrees in radians.

    A half turn leaves a rectangle on the same footprint, so 180 degrees is
    the same as 0.
    """
    matrix = rotation_matrix(pose)
    yaw = math.atan2(matrix[1][0], matrix[0][0])
    return (yaw + math.pi / 2) % math.pi - math.pi / 2


def pose_angles(pose):
    matrix = rotation_matrix(pose)
    tilt = math.acos(max(-1., min(1., matrix[2][2])))
    return tilt, abs(signed_box_yaw(pose))


def box_half_extents(pose, size):
    matrix = rotation_matrix(pose)
    return tuple(sum(abs(matrix[i][j])*size[j]/2 for j in range(3)) for i in range(3))


def overlaps_station(pose, station, size, margin=.04):
    half = box_half_extents(pose, size)
    return all(abs(pose[i]-station[i]) < half[i]+size[i]/2+margin for i in range(3))


def pickup_pose_ok(pose, station, size):
    """True when a box is level and still on the stand.

    A 1.77 kg box settles a few centimetres and a few degrees off the
    nominal center. That is still a grasp. Twelve degrees or 4 cm is not.
    The 5 degree check that blocks a crooked release is separate.
    """
    tilt, yaw = pose_angles(pose)
    return (tilt <= math.radians(5) and yaw <= math.radians(8)
            and math.hypot(pose[0]-station[0], pose[1]-station[1]) <= .035
            and abs(pose[2]-station[2]) <= .015)


def relative_pose(parent, child):
    """Child xyz/xyzw in parent's frame, preserving the measured grasp."""
    matrix = rotation_matrix(parent)
    rotation_matrix(child)
    d = [child[i]-parent[i] for i in range(3)]
    xyz = tuple(sum(matrix[j][i]*d[j] for j in range(3)) for i in range(3))
    def unit(q):
        n=math.sqrt(sum(v*v for v in q))
        return tuple(v/n for v in q)
    px,py,pz,pw=unit(parent[3:])
    x,y,z,w=unit(child[3:])
    a,b,c,d=-px,-py,-pz,pw
    quat=(d*x+a*w+b*z-c*y, d*y-a*z+b*w+c*x,
          d*z+a*y-b*x+c*w, d*w-a*x-b*y-c*z)
    return xyz+quat


def downward_quaternion(base_yaw):
    """Base-frame tool rotation giving Rx(pi) in the world frame."""
    return (math.cos(base_yaw/2), -math.sin(base_yaw/2), 0., 0.)


def world_down_quaternion(base_yaw, yaw_bias=0.0):
    """Rx(pi) in the world, plus ``yaw_bias``, for a chassis at ``base_yaw``."""
    yaw = float(base_yaw)
    local_x, local_y, local_z, local_w = downward_quaternion(yaw + float(yaw_bias))
    half = 0.5 * yaw
    parent_z, parent_w = math.sin(half), math.cos(half)
    return (
        parent_w * local_x - parent_z * local_y,
        parent_w * local_y + parent_z * local_x,
        parent_w * local_z + parent_z * local_w,
        parent_w * local_w - parent_z * local_z,
    )


def orientation_distance(a, b):
    """Angular difference independent of quaternion magnitude and sign."""
    rotation_matrix(a)
    rotation_matrix(b)
    qa,qb=a[3:],b[3:]
    divisor=math.sqrt(sum(v*v for v in qa)*sum(v*v for v in qb))
    cosine=abs(sum(x*y for x,y in zip(qa,qb)))/divisor
    return 2*math.acos(max(0.,min(1.,cosine)))
