"""Shared I/O interfaces; video primitives stay lazy for ROS-only environments."""
def __getattr__(name):
    if name == 'DataLoader':
        from .data_loader import DataLoader
        return DataLoader
    if name == 'DataSaver':
        from .data_saver import DataSaver
        return DataSaver
    raise AttributeError(name)
