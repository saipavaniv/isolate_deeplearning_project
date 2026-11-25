import os, platform, sys
print('python', sys.version.split()[0], '| os', platform.platform(), '| cpu', platform.processor(), '| logical cores', os.cpu_count())
try:
    import torch; print('torch', torch.__version__, '| threads', torch.get_num_threads())
except Exception as e: print('torch missing', e)
try:
    import psutil; print('ram GB', round(psutil.virtual_memory().total / 2**30, 1))
except Exception: pass
