import sys
from importlib import import_module
_impl=import_module("deploy.environment")
sys.modules[__name__]=_impl
if __name__=="__main__":
    _impl.main()
