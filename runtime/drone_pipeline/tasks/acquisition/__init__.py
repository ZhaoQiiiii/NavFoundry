"""Legacy ROS exports; canonical implementations are below this responsibility group."""
def __getattr__(name):
    from importlib import import_module
    return getattr(import_module('drone_pipeline.tasks.acquisition.real.rosbag_ingest'), name)
