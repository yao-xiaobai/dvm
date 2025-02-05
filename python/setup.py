from setuptools import setup, find_packages

setup(
    name="dvm",  # 包名
    version="0.1",  # 版本号
    packages=find_packages(),  # 自动查找包
    package_data={
        'dvm': ['_dvm_py.so'],  # 包含 _dvm_py.so 文件
    },
    entry_points={
        "console_scripts": [
            "dvmpi=dvm.dvmpi:main",  # 将 dvmpi.py 的 main 函数注册为命令行工具
        ],
    },
    install_requires=[],  # 依赖项（如果有）
)