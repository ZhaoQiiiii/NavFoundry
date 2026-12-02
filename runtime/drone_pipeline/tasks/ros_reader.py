"""ROS1 container reader with explicit per-type decode scope.

Historical custom messages can contain incompatible embedded definitions. They
are inventoried and traversed as raw bytes, never silently decoded using guessed
definitions. The selected PointCloud2 must match the standard ROS1 wire digest.
"""
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore, get_types_from_msg
from drone_pipeline.tasks.base import DataError


class ReviewReader:
    def __init__(self, paths):
        if len(paths)!=1:
            raise DataError("single_bag_episode_required")
        self.reader=Reader(paths[0])
        self.store=get_typestore(Stores.ROS1_NOETIC)

    def __enter__(self):
        self.reader.open()
        self.connections=self.reader.connections
        return self

    def __exit__(self,*args):
        self.reader.close()

    def messages(self,connections=None):
        return self.reader.messages(connections=connections or ())

    def deserialize(self,raw,msgtype):
        if msgtype!="sensor_msgs/msg/PointCloud2":
            raise DataError("message_type_outside_decode_scope")
        expected=self.store.generate_msgdef(msgtype,ros_version=1)[1]
        if any(c.digest!=expected for c in self.connections if c.msgtype==msgtype):
            raise DataError("selected_pointcloud_wire_hash_mismatch")
        return self.store.deserialize_ros1(raw,msgtype)


def definition_status(connection):
    try:
        # Independent store per connection prevents conflicting custom
        # definitions from changing the decoder for standard pointclouds.
        store=get_typestore(Stores.EMPTY)
        store.register(get_types_from_msg(connection.msgdef.data,connection.msgtype))
        computed=store.generate_msgdef(connection.msgtype,ros_version=1)[1]
        return {"declared_digest":connection.digest,"computed_digest":computed,
                "definition_status":"matched" if computed==connection.digest else "mismatch",
                "payload_decode":"pointcloud_only" if connection.msgtype=="sensor_msgs/msg/PointCloud2" else "not_performed"}
    except Exception:
        return {"declared_digest":connection.digest,"definition_status":"unverified","payload_decode":"not_performed"}
