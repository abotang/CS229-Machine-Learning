# 配套实验的参考输出

以下为本书构建时的 CPU 实测，环境为 Python 3.12.7、NumPy 1.26.4、PyTorch 2.13.0+cpu。本页只记录默认命令。部分数值受随机种子、版本和设备影响，请优先检查趋势及断言。

## lab_agent.py

```text
R7 的 4 条记录中有 3 条有效，均值为 24.0 摄氏度。［R7］
T17 采样间隔为 2 秒。［A2］
分词 ['t17', '采样', '样间', '间隔', '0.5']

 原问题
   R7 采样间隔 首项 A2 ok T17 采样间隔为 2 秒。［A2］
   R7 记录格式 首项 B2 ok T17 记录格式为 CSV。［B2］
   R7 显示精度 首项 C2 ok T17 显示精度为小数点后 1 位。［C2］
   R7 多久读一次 首项 - unknown 没有识别到受支持的手册字段。
   R7 保存成什么文件 首项 D2 unknown 没有识别到受支持的手册字段。
   R8 采样周期 首项 A1 unknown 没有识别到受支持的手册字段。
   R8 显示精度 首项 - unknown 证据不足，请明确手册字段。
   R7 电源电压 首项 - unknown 没有识别到受支持的手册字段。
   R7 T71 采样间隔 首项 - clarify 请核对运行号和型号。
   R9 采样间隔 首项 - denied 没有可用记录或未授权。
可答题首项命中 4/6，状态及引用正确 7/10，实际回答 3 次

 词典归一化
   R7 采样间隔 首项 A2 ok T17 采样间隔为 2 秒。［A2］
   R7 记录格式 首项 B2 ok T17 记录格式为 CSV。［B2］
   R7 显示精度 首项 C2 ok T17 显示精度为小数点后 1 位。［C2］
   R7 多久读一次 首项 A2 ok T17 采样间隔为 2 秒。［A2］
   R7 保存成什么文件 首项 B2 ok T17 记录格式为 CSV。［B2］
   R8 采样周期 首项 A1 ok T17 采样间隔为 4 秒。［A1］
   R8 显示精度 首项 - unknown 证据不足，请明确手册字段。
   R7 电源电压 首项 - unknown 没有识别到受支持的手册字段。
   R7 T71 采样间隔 首项 - clarify 请核对运行号和型号。
   R9 采样间隔 首项 - denied 没有可用记录或未授权。
可答题首项命中 6/6，状态及引用正确 10/10，实际回答 6 次

全部自检通过。结果只适用于这组人工构造的例子。
```

## lab_core.py

```text
learning rate 0.1 | step  w  b  MSE
0 0.0 0.0 9.0
1 0.8 0.2 3.52
2 1.28 0.36 1.4464
3 1.568 0.488 0.635392
4 1.7408 0.5904 0.302141
5 1.84448 0.67232 0.155747
learning rate 0.25 | step  w  b  MSE
0 0.0 0.0 9.0
1 2.0 0.5 0.25
2 2.0 0.75 0.0625
3 2.0 0.875 0.015625
4 2.0 0.9375 0.003906
5 2.0 0.96875 0.000977
learning rate 0.6 | step  w  b  MSE
0 0.0 0.0 9.0
1 4.8 1.2 15.72
2 -1.92 0.96 30.7344
3 7.488 1.008 60.236352
4 -5.6832 0.9984 118.063127
5 12.75648 1.00032 231.403724
last label 10 | minimizer (3, 2) | MSE 2.0
start / end / F -0.5 -1.0 -0.0
start / end / F 0.0 0.0 0.416667
start / end / F 0.5 2.0 -2.25
prior / posterior 0.01 0.15384615384615385
prior / posterior 0.1 0.6666666666666667
p, loss after one step 0.5621765008857981 0.5759394198788437
checks passed
```

## lab_deep.py

```text
01. preactivation, hidden, gradient: [ 0.6 -0.4] [0.6 0. ] [-0.35 -0.   -0.   -0.   -0.42 -0.  ]
    loss before / after: 0.24499999999999997 0.21505649444999994
02. feature map: [[0, 6], [0, 6]] reversed: [[-6, 0], [-6, 0]]
03. c_1=0.6200, h_1=0.2756
    steps     f=.5       f=.9       f=.99
        1  5.000e-01  9.000e-01  9.900e-01
        5  3.125e-02  5.905e-01  9.510e-01
       20  9.537e-07  1.216e-01  8.179e-01
       50  8.882e-16  5.154e-03  6.050e-01
      100  7.889e-31  2.656e-05  3.660e-01
04. full [0.40111209 0.19777581 0.40111209] -> 28.0222, masked [0.66976155 0.33023845 0.        ] -> 13.3024
05. A, B initial gradient norms: 0.0 207.02064098419683
    base params, adapter params: 192 56
    max absolute difference: 1.7763568394002505e-15
OK: all five experiments passed
```

## lab_hybrid.py

```text
busy probability = 0.35
method     discounted return       invalid per episode
rule           11.67216              0.00000
BC             11.28196              0.00000
Q              13.10881              0.00000
masked-Q       13.07350              0.00000
masked minus plain, paired mean and SE: -0.03531 0.07538
busy probability = 0.8
method     discounted return       invalid per episode
rule           20.35247              0.00000
BC             17.65174              0.00000
Q              22.27663              0.00000
masked-Q       21.87465              0.00000
masked minus plain, paired mean and SE: -0.40198 0.06423
```

## lab_ml.py

```text
kmeans 0 [1. 8.] [0 0 1 1] 2.0
kmeans 1 [1.5 8.5] [0 0 1 1] 1.0
kmeans 2 [1.5 8.5] [0 0 1 1] 1.0
PCA: eigenvalues, explained ratio, reconstruction [1. 3.] 0.75 [2. 2.]
logistic 0 [0. 0.] 0.69315
logistic 1 [0.1458 0.    ] 0.61645
logistic 10 [ 0.7285 -0.0934] 0.45035
logistic 100 [ 1.1907 -0.558 ] 0.41315
logistic 500 [ 1.214 -0.607] 0.413
RMSE random split vs new devices: 0.09826243343655702 2.62105335261754
checks passed
```

## lab_papers.py

```text
[1] Target effect by replay status: [ 3.3 76.1]
    Difference in differences: 72.8
[2] Bernoulli policy repeated updates
    eps=0.1: p=0.56218, trace=[0.562 0.562 0.562 0.562 0.562 0.562 0.562 0.562 0.562 0.562]
    eps=0.2: p=0.62155, trace=[0.562 0.622 0.622 0.622 0.622 0.622 0.622 0.622 0.622 0.622]
    eps=0.3: p=0.67510, trace=[0.562 0.622 0.675 0.675 0.675 0.675 0.675 0.675 0.675 0.675]
    eps=inf: p=0.87067, trace=[0.562 0.622 0.675 0.721 0.76  0.792 0.817 0.839 0.856 0.871]
[3] Best response to the latest pure strategy
    response: [0. 1. 0.] vs last: 1.0 worst: 0.0
    response: [0. 0. 1.] vs last: 1.0 worst: 0.0
    response: [1. 0. 0.] vs last: 1.0 worst: 0.0
    uniform vs each pure opponent: [0.5 0.5 0.5]
[4] Pair split, both candidates reused: 30/30
    Prompt split, record overlap: 0
Checks passed.
```

## lab_python.py

```text
{
  "valid": 5,
  "rejected": [
    {
      "line": 7,
      "reason": "missing"
    },
    {
      "line": 8,
      "reason": "invalid number"
    },
    {
      "line": 9,
      "reason": "nonfinite"
    },
    {
      "line": 10,
      "reason": "duplicate"
    }
  ],
  "mse_zero": 9.0,
  "mse_model": 0.0
}
OK: read, clean, calibrate, JSON round trip
```

## lab_retrieval.py

```text
seed=17, N=2048, d=16, queries=80, k=5
粗簇 16，子空间 4，每个码本 16 个码字
候选精排上限 40，原始向量 262144 字节
实际编码 8192 字节，理想打包编码 4096 字节
粗中心与码本字节数 4096
只报告指定数组，不含倒排编号和 Python 对象。
探查簇数  平均扫描数  IVF原向量  残差PQ  PQ后精排
     1       130.9      0.3525    0.2175    0.3475
     2       260.7      0.5475    0.2675    0.5250
     4       517.5      0.7325    0.2900    0.6600
     8      1032.5      0.9175    0.3125    0.7675
    16      2048.0      1.0000    0.3175    0.7975
查表、覆盖与精排上界自检通过。
```

## lab_rl.py

```text
[1] Value iteration: k, V(A), V(B)
1 2.0 4.0
2 2.6 4.72
3 3.248 4.8496
fixed point [3.390244 4.878049]
action values by state, rows A and B
[[2.       3.390244]
 [1.       4.878049]]

[2] Q-learning: q and visit count
epsilon = 0.0 
 [[2. 0.]
 [0. 0.]] 
 [[6000    0]
 [   0    0]]
epsilon = 0.2 
 [[2.      3.40213]
 [1.      4.88635]] 
 [[1032 4968]
 [ 642 5428]]

[3] DQN and Double DQN
mean by action [4. 4.]
mean max 4.5
DQN [4.5 5. ] Double DQN [2.7 5. ]

[4] REINFORCE, GAE, PPO, GRPO
baseline 0.0 mean 1.0 var 2.25
baseline 3.0 mean 1.0 var 0.0
lambda 0.0 advantages [-0.3 -0.3  2. ]
lambda 0.8 advantages [0.5208 1.14   2.    ]
lambda 1.0 advantages [1.05 1.5  2.  ]
PPO surrogate [ 2.4  1.  -1.6 -3. ] loss 0.3
group [0. 0. 1. 1.] advantages [-1. -1.  1.  1.]
group [1. 1. 1. 1.] advantages [0. 0. 0. 0.]

[5] Delayed feedback on a simulated linear stage, 64 paired trials
delay 0: fast=0.41936, slow=0.62822, diff=-0.20886, CI=(-0.23295, -0.18485)
delay 4: fast=5.28670, slow=0.50784, diff=4.77886, CI=(4.59251, 4.96487)
delay 8: fast=51.96893, slow=2.08196, diff=49.88697, CI=(49.56128, 50.21755)
Checks passed.
```

## lab_signal.py

```text
01. max difference between sampled 200 Hz / 800 Hz: 7.605582830194635e-13
02. tone, window, peak frequency, peak amplitude, amplitude at 220 Hz
    200 Hz  rect  200.0 Hz   1.500000  0.000000
    200 Hz  hann  200.0 Hz   1.500000  0.000000
    201 Hz  rect  202.0 Hz   0.955889  0.051312
    201 Hz  hann  200.0 Hz   1.273240  0.000563
03. measurement, gain, estimate, variance
     22.0  0.5000  21.0000  2.0000
     20.0  0.4286  20.5714  1.7143
     None  0.0000  20.5714  2.7143
     23.0  0.4815  21.7407  1.9259
04. horizon, origins, MAE persistence / AR(1), mean coefficient
    1  400  0.8516  0.8064  0.7844
    6  395  1.7752  1.3257  0.7843
OK: signal experiments passed
```

## lab_tiny.py

```text
parameters 9515
train shape (48, 6) vocab 11
entropy floor 0.6452001684846485
future probe: masked=0.00000000  unmasked=0.052683
updates=  0 train_CE=2.485004
updates= 10 train_CE=1.319155
updates= 30 train_CE=0.692092
updates= 60 train_CE=0.658964
updates=100 train_CE=0.647116
updates=150 train_CE=0.646046
future probe: masked=0.00000000  unmasked=3.409908
train | exact 48/48 ^ac=ac; ^ad=ad; ^ae=ae; ^af=af;
adjacent | exact 8/8 ^ab=ab; ^bc=bc; ^cd=cd; ^de=de;
repeated | exact 8/8 ^aa=aa; ^bb=bb; ^cc=cc; ^dd=dd;
train without start marker | exact 0/48 ac=cca ad==dc ae=eec af==fc
OK: loss decreased and suffix perturbation checks passed
```

## lab_torch.py

```text
Train tensors: torch.Size([512, 2]) torch.Size([512])
Confusion matrices use true rows and predicted columns.

 Linear parameters 6
step   1  loss_before=0.90076  grad=0.41410  val_after=0.5117
step  10  loss_before=0.75556  grad=0.25526  val_after=0.4961
step  40  loss_before=0.69613  grad=0.05960  val_after=0.5000
step 120  loss_before=0.69298  grad=0.00062  val_after=0.5273

 MLP parameters 42
step   1  loss_before=0.78380  grad=0.39098  val_after=0.7148
step  10  loss_before=0.58618  grad=0.20154  val_after=0.7109
step  40  loss_before=0.07193  grad=0.06971  val_after=1.0000
step 120  loss_before=0.01246  grad=0.00516  val_after=1.0000

Linear test 0.4912
tensor([[256, 256],
        [265, 247]])
MLP test 0.9961
tensor([[509,   3],
        [  1, 511]])
OK: forward, gradients, evaluation, save/load
```
