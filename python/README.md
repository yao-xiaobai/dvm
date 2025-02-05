# dvmpi

## 简介

可配合tmux将不同进程的 io 置于不同的 pane 中

## 安装指南

在 dvm/python 目录下，使用

`pip install .`

安装 dvmpi 指令

## 使用指南

格式为 dvmpi -n [RANK_SIZE] -- [COMMANDS] ...

例如想启动4卡进程 debug 通信算子实现：

`dvmpi -n 4 -- gdb --args python -m test_allreduce.py`

## 常用 tmux 命令
`Ctrl-b + &`: 关闭当前window
`Ctrl-b + z`: 切换当前窗格
`Ctrl-b + space`: 切换窗格排布