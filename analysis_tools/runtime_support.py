"""用途：向终端和日志文件同步写入运行信息，供正式方案求解入口调用。
仅提供Tee日志对象，不包含敏感性试验或优化方法。
"""
import sys


class Tee:
    def __init__(self, file):
        self.file = file

    def write(self, value):
        sys.__stdout__.write(value)
        sys.__stdout__.flush()
        self.file.write(value)
        self.file.flush()
        return len(value)

    def flush(self):
        self.file.flush()
