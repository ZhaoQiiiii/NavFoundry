"""Legacy ROS exports; canonical implementations are below this responsibility group."""
def __getattr__(name):
    from importlib import import_module
    return getattr(import_module('video2data.tasks.processing.standardize.sensor_standardize.rosbag'), name)
