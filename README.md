# Device Virtual Machine(DVM)

---

#### 项目介绍
DVM(Device Virtual Machine)是业界唯一的微秒级实时AI编译和执行框架， 用于对深度神经网络中的融合或手写算子在运行时根据具体Shape做实时算子编译和执行。借助实时编译，使得DVM可以原生支持动态Shape、动态图等复杂动态模型场景。


#### 编译说明
1. source env.sh
2. make
3. python test_xxx.py

#### Profiling编译
1. source env.sh 910B1
2. cd tests/profiling
3. bash build.sh test_reduce_0.cc


#### 贡献
欢迎参与贡献。 具体细节参考MindSpore贡献者Wiki。 作为普通开发者， 您可以贡献场景：
+ 提交Bug修复, 避免其他人遇到同样问题；
+ 提交在您具体使用场景遇到的新需求或新问题(issue), 支持我们后续开发改进；
+ 提交您的一些方案想法(issue), 跟我们一起讨论，大家共同进步;
+ 提交新特性支持。 最好先提交issue进行方案讨论，避免拒绝合入或返工，浪费您的宝贵时间。


#### 许可证
[Apache License 2.0](https://gitcode.com/mindspore/dvm/blob/master/LICENSE)