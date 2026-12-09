# 具身数据怎样训练一个语言模型？

从代码补全到打开柜门，再到机器人末端的一行坐标。沿着同一条数据链，看观测如何变成文字、教师如何留下可学的决定、哪些 token 真正更新了学生。

[打开博客](https://cjgogo27.github.io/LLM-Embodied-Pretrain/eef-transfer-study/#findings) · [English](https://cjgogo27.github.io/LLM-Embodied-Pretrain/eef-transfer-study/en.html#findings)

- [主要发现](#findings)
- [一、具身数据与文本、代码数据有何区别](#data-comparison)
- [二、具身数据怎样一步一步进入纯文本 LLM](#training)
- [三、怎样取得 GPT 或 Claude 的具身任务监督，并蒸馏给 LLM](#distillation)
- [四、用原子评估反向设计训练数据](#evaluation)

<a name="findings"></a>

## 主要发现

- 核对观测、指令和实测位移。 沿一条 Piper 真机记录找到每个字段的原始来源。 [查看实录 ↗](#source-row)
- 从同一条轨迹生成三种训练样本。 持续预训练、下一动作预测和后果预测各有自己的输入边界。 [比较训练样本 ↗](#cpt)
- 按顺序记录教师监督。 记录当时可见的理由、执行前的工具命令，以及执行后的环境回执。 [追踪蒸馏样本 ↗](#teacher-loop)

<a name="data-comparison"></a>

## 一、具身数据与文本、代码数据有何区别

先看一次开柜门。语言文档可以记下“打开柜门”，程序可以写 open(cabinet)，具身轨迹还要记下当时柜门是否关闭、智能体实际发了什么命令、环境随后报告了什么。我们要训练的是读文本、生成文本的语言模型。

<a name="types"></a>

### 1.1 一条文本、一段代码和一次机器人决策

| 数据 | 原始记录 | 文本 LLM 读到的前缀 | 要预测什么，怎样核对 |
| --- | --- | --- | --- |
| 语言预训练 | 文档及边界 | 当前文档前面的 token | 预测下一个词元；留出文本测负对数似然。 |
| 代码 / 指令微调 | 题意、函数签名、参考程序。交互式编程还可有执行回执。 | 题面、上下文和到当前位置的代码。 | 参考代码 token；功能正确性另由测试检验。普通源码也能直接用于预训练。 |
| 仿真具身轨迹 | 场景、指令、每步观测、已执行动作、后续观测和终局。 | ALFWorld 直接提供房间描述和交互回执；几何仿真则须导出当前可读状态。 | 下一条环境命令、子目标或 EEF 文本；执行后核对目标谓词或落点。 |
| 真机具身轨迹 | 带时间戳的视频、传感器、关节、夹爪和指令，偶尔还有接触记录。 | 同步后可测的位姿、外部感知识别的对象、已有回执，注明单位、坐标系和缺失值。 | 示范的下一操作或未来窗口的实际变化；离线比对示范，闭环另测。 |

差别出现在这条训练行的边界。函数签名到函数体通常可以放进一条样本。机器人时刻 t 发出的命令会改变 t+1 看见的世界；「夹爪已关」和「已抓住目标」还可能是两件不同的事。建数据时应保留 episode、步序、动作来源和回执，先按整条轨迹分训练与测试，再截取窗口。

[ALFWorld](https://alfworld.github.io/) · [HumanEval](https://github.com/openai/human-eval)

<a name="data"></a>

### 1.2 真机与仿真：相同的动作字符串来自哪里？

| 环节 | RoboDojo 真机记录 | 本项目 MuJoCo 仿真示范 |
| --- | --- | --- |
| 生成一次决策 | 人在记录中的实际运动由相机和编码器采样。头部视频与关节表分开存储。 | 双臂、桌面、圆柱、目标圈、相机和接触模型共同产生渲染画面与下一状态。脚本能读取物体和目标真值。 |
| 对齐当前观测 | 按 episode 找视频分片，起始偏移加当前帧号 t 取图，同时取左右各六关节和一个夹爪值。 | 先读取当前腕位、渲染当前画面，再记录脚本此时下的命令，最后推进物理引擎。 |
| 建立标签 | 30 Hz 下取 t+15 帧。用正运动学分别求两腕在本臂基座内的位姿，求半秒实测平移、相对旋转和夹爪终值。 | 标签来自专家发出的半秒指令。伺服误差、接触或滑移可以让实际运动偏离它。 |
| 给文本学生什么 | 可写当前机械臂状态；若另需蓝圈位置，须由可用的标定与感知模块提供，纯 RGB 文件名不含位置。 | 只导出部署时同样能观测的字段。精确目标和未来成败可以造标签、筛记录，放到输入会泄漏答案。 |

项目中的 TCP（工具中心点）定义为末节局部 z 轴向前 135.8 mm。真实相机外参与硬件 TCP 没有外部实测标定。因此这批数据能算本臂基座内的腕部位移；仅凭这张 RGB，不能把蓝圈精确换算成基座里的毫米坐标。

<a name="record-format"></a>

### 1.3 LeRobot v3 里一帧的文件与字段

LeRobot v3 用 episode 索引把表格和媒体接起来。同一 Parquet 或 MP4 分片可装多个 episode；选中 episode 后，还要定位行范围和视频时间范围。meta/info.json 定义 fps、字段名、类型、形状、分片路径模板等。meta/episodes/ 下的 Parquet 记录 episode 到数据和视频的映射。任务表的索引可用于恢复任务文字。

```text
meta/info.json                         → schema, fps, video_path
meta/episodes/chunk-000/file-000.parquet → episode 1, camera shard, start time
data/chunk-000/file-000.parquet          → episode_index=1, frame 15, state and action
videos/<camera>/<chunk>/<file>.mp4       → head-camera frame at episode start + 15/30 s
```

这是下节实录的读取顺序。归档脚本还用断言验证这批 RoboDojo 记录的 action[t] 与 observation.state[t+1] 数值对齐。本项目用 q[t] 与 q[t+15] 经正运动学求实测 EEF 差值。另一个 LeRobot 数据集可以把 action 写成控制器发出的关节目标或末端增量，必须以采集代码和字段说明为准。

| 同样是 7 个数 | 字段含义 |
| --- | --- |
| 单臂 Piper 的关节 state | 6 个观测关节角＋1 个夹爪读数。本文的双臂记录以 14 个数按左右臂分组。 |
| EEF state | 可用 3 个绝对位置值＋3 个旋转向量分量＋1 个夹爪值。若用四元数表示姿态，则是 3＋4＋1。 |
| EEF action | 示例协议允许 3 个平移增量＋3 个相对旋转分量＋1 个目标夹爪值。还要注明参照系、单位、控制时域及命令或实测来源。 |

UMI 用手持夹爪记录示范。其相对轨迹表示仍依赖已知的相机与夹爪几何关系。把测量转到共同的工具坐标时，需要对应外参和尺度。相机位置变化也会改变可见范围和遮挡，即使位姿通过标定已可比较。缺少实测关节角的视频可以产出可核验的末端或物体轨迹，缺失的关节值保留为未知。

[LeRobot Dataset v3](https://github.com/huggingface/lerobot/blob/main/docs/source/lerobot-dataset-v3.mdx) · [RoboDojo](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo) · [UMI](https://umi-gripper.github.io/)

<a name="source-row"></a>

### 1.4 顺着一条实录查到标签

真机训练窗口 001-0015 的任务是把笔放入笔筒。第 15 帧的左腕在本臂基座内约为 (191.76, −0.58, 228.52) mm。第 30 帧只参与做标签。两次 FK 相减得到左腕位移 (+14.385, −0.043, +47.126) mm。旋转按 log(R₃₀ R₁₅ᵀ) 转为角度，夹爪取第 30 帧的 0.927。

原记录将平移逐轴取最近档位 (+20, 0, +40) mm，编码成 647；三轴旋转近零，编码为 444；夹爪最近档 0.875，对应 7。左右手拼成 64744476484447。仿真放物样本 train-0-place-0 的首条命令则为 84444404444447，左手请求沿基座 x 移动 +80 mm，保持闭爪。前者是实测位移的量化，后者是请求值，两条记录都没有附教师解释。

![真机第 15 帧](eef-transfer-study/real-001-0015.jpg)

真机 · 001-0015，取自样本归档。

![仿真放物首帧](eef-transfer-study/aligned-data-front/train-0-place-0-0.jpg)

仿真 · train-0-place-0 的第一个决策。

[RoboDojo · 公开数据集](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo)

<a name="clock-alignment"></a>

### 1.5 从采集日志到可训练的时间窗

真机采集常把相机、关节状态、发出的命令写到不同话题中。MCAP 等日志容器按通道保留时间戳与消息。导出时先把设备时钟映射到同一时间基准，再按决策时刻关联数据。若时钟相差 10 ms、末端速度为 2 m/s，直接按时间配对可能产生约 2 cm 的位置偏差。这个数字用来解释量级。

```text
camera / joints / commands → timestamps on a shared clock
→ latest available observation at decision t + issued command at t
→ separately join measured state at t+Δ and record join latency
→ attach span labels and verify coverage → episode windows
```

为前缀找观测时，按部署时的可用时间取最近一条，并设最大时间差。过期读数写为缺失；未来帧只参与造答案。用 URDF 重算末端位姿，和独立跟踪核对时间、关节符号、坐标系和 TCP。将采样故障与真实的打滑、碰撞、等待区分开，后几类可以成为问题和标签。

语言标注可以有四个索引层级：整段任务、子任务阶段、具体动作、支撑描述的片段。以放杯为例，任务是放到托盘，子任务是搬运，动作是向上抬，片段保存动作起止帧和可复核的观测。用同一问题在抓握前后各问一次时，证据帧要随时间变，任务指令保持一致。

[MCAP 规范](https://mcap.dev/spec)

<a name="training"></a>

## 二、具身数据怎样一步一步进入纯文本 LLM

训练环节可以沿一条线读：原始记录 → 可观察的文本前缀与教师目标 → 角色模板 → token ID → batch 和掩码 → 语言主干 → 下一 token 损失 → 更新权重。最容易出错的是在第二步把未来事实写进输入，或者在第六步要求学生预测环境才能提供的读数。

<a name="ordinary"></a>

### 2.1 普通 LLM 怎样吃进一条代码问答

以 decoder-only LLM 为例。预训练先将文档去重、划分，再分词并切成长度受限的序列；一个位置的目标是原文中的下一个 token。指令微调多了一层角色边界。题意与函数签名放进 user，参考程序放进 assistant。聊天模板把角色、正文、轮次终止标记排成一条序列。部署不会提供参考程序。

Tokenizer 把字符串映射为整数 ID。比如用公开 SmolLM2-135M 词表单独编码 Python 片段 return x + 1，得到 [5406, 1792, 1232, 216, 33]。ID 是查表索引，216 在这个例子表示空格。脚本按模型的聊天模板编码整行；不同词表和相邻字符可能改变分词。

组 batch 时产生 input_ids[B,L]、attention_mask[B,L] 和 labels[B,L]。短行可补齐，padding 不参与预测；也可按样本边界打包。词嵌入表把每个 ID 变成一个 d 维向量，得到 [B,L,d]。因果语言层只用该位置及其左边的有效信息，语言头产生词表 V 上的 logits。teacher forcing 让模型用参考答案前缀预测下一个参考 token。指令 SFT 常将 user 和 padding 的 label 设为 −100，交叉熵只累加选中的 assistant 目标。反向传播后，优化器更新语言参数或可训练适配器。

[本页分词示例使用的固定词表](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/tokenizer.json)

<a name="text-interface"></a>

### 2.2 具身数据多出的步骤：先决定语言模型能观察什么

| 原始信号 | 进入 LLM 之前 | 分词器实际收到的内容 |
| --- | --- | --- |
| 相机 RGB / 深度 | 如任务需要视觉：外部检测、跟踪、标定或描述器产出对象及关系；投影到 3D 还需深度与坐标变换。保留置信度与遮挡。 | 对象名、可见性、关系、带单位的位置；没有外部读数就写 unknown。原始像素留在日志。 |
| 关节与夹爪 | 关联时间戳、做 FK、确定左右臂与基座、在训练和推理采用相同精度。 | 按固定顺序序列化的字段和值，再走普通 tokenizer；十进制数可能拆成多枚 token。 |
| 仿真环境的文本观测 | ALFWorld 的 TextWorld 接口已经给出可见物体、可交互位置和上步反馈。 | 环境原句直接进入上下文。发生在 t+1 的反馈，等 t 的动作执行后才可加入。 |
| 指令、动作与工具 | 任务放入历史；被调用的工具名、参数和执行结果分别记录。传感器回执有来源和时间。 | 任务和旧回执是输入，当前教师命令可作 assistant 目标。下一轮再把这次命令和真实回执加入输入。 |

这一步决定了能力上限。文本里只说「有一个杯子」时，学生无法从词嵌入还原画面里杯柄的毫米坐标。可以增加外部测量，或让学生学会请求测量。两条路径进入语言主干的仍然都是字符串经 tokenizer 得到的 ID。

<a name="batch"></a>

### 2.3 跟一轮开柜门：环境文字 → token → loss → 新观测

AgentTuning 项目公开的 ALFWorld 提示示例里，任务是把喷瓶放到马桶上。智能体刚查看 2 号柜，环境返回下面第一行。第二行由智能体生成，第三行是执行后的回执。这里摘的是作者仓库的示例对话；论文的训练规模另据表 1。

```text
environment  The cabinet 2 is closed.
assistant    ACTION: open cabinet 2
environment  You open the cabinet 2. The cabinet 2 is open. In it, you see a candle 1, and a spraybottle 2.
```

取「下一条命令」做一次 SFT。前缀 x 包括任务、截至本轮的历史和 The cabinet 2 is closed.；目标 y 是 ACTION: open cabinet 2。下一条回执中透露了喷瓶位置，对这一次预测不可见。保留到下一步，才有依据生成取喷瓶的命令。

```text
SmolLM2 tokenizer · isolated spans · no role markers
observation IDs    [504, 19565, 216, 34, 314, 6370, 30]
action IDs         [45441, 42, 1440, 19565, 216, 34]
labels, observation   −100   −100   −100   −100   −100   −100   −100
labels, action        45441     42   1440  19565    216     34
```

上面把两段单独分词，展示实际 token ID；AgentLM 原论文训练的是 Llama 2，使用它自己的词表和聊天模板。训练时拼好的完整序列只需一次前向计算：assistant 开头前缀的最后一个隐状态预测 ACTION，看过 ACTION 再预测冒号。对动作各 token 的 −log p 求平均，得到本行的动作损失。这里的 −100 属于 labels，表示不将该位置作为预测目标；对应观测仍通过注意力影响每一项预测。推理时学生逐 token 自己生成命令，环境执行，返回新文字，再开始下一轮。

[核对仓库原句 · put 示例](https://github.com/THUDM/AgentTuning/blob/e33a45d7eab2b63cac4d1956da1e6377fca9fcc7/AgentBench.old/src/tasks/alfworld/prompts/alfworld_multiturn_react.json) · [复核示例分词](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/tokenizer.json) · [核对 AgentLM 训练口径](https://arxiv.org/html/2310.12823)

<a name="eef-text"></a>

### 2.4 把同样的步骤用在 EEF 数字上

回到 001-0015。如果选择让纯文本学生预测下一段 EEF，先把任务和 t=15 的可用观测写成 user 文本，再把 t+15 派生的连续数值或离散码写成 assistant 文本；两者只选一个输出协议。连续三轴字符串 [14.385, -0.043, 47.126] 在上述词表中占 23 个 token。量化码则先牺牲精度，让每个标量只取有限个值；具体一串数字占多少 token 要用学生自己的词表检查。

解码后先还原左右臂顺序、单位和坐标系，再与实测标签比较。这个训练行节选监督未来半秒的位移。若目标是监督动作理由，再加入可核验的教师说明。

<a name="numeric"></a>

### 2.5 一组几何数值怎样过词表和 loss

state_t 描述当时已观察到什么，action_t 描述当时请求、示范或记录了哪项操作，state_(t+Δ) 描述后来发生什么。相同声明的 7 个字段可分别作为输入、动作答案或后果答案。一步动作是 [7]。以 10 Hz 定义未来 50 步时，动作块是 [50,7]，覆盖 5 秒；需要保留起始时刻、顺序和有效长度。只用发布时可见的窗口构建前缀。

| 路线 | 实际变换 | 语言模型怎样用 |
| --- | --- | --- |
| 动作、测量或关系写成文本 | 规范字段 → JSON 数值或自然语言 → 原有 tokenizer。可分别写出关节位、EEF 或空间关系。 | 词表和模型接口可直接沿用。数字可能占多个 token，评估时重新解析并在原单位下算误差。 |
| 把标量量化后序列化 | 每个字段按训练集分位数裁剪和缩放 → 取桶号 → 十进制或受控词元。 | 桶号、token ID 和数值是三层。自定义词元须有明确映射，并随词表和权重一同发布。 |
| 动作块先压缩 | 固定采样率和窗口 → 逐通道沿时间轴做 DCT → 选择、量化系数 → 写成文本序列，或另训码本。 | 保留全部实数系数时 DCT 可逆。丢弃高频或量化可能丢掉快速接触与夹爪变化。按任务比较重建误差、序列长度和模型效果。 |

这里用归档动作的 Δx=14.385 mm 示范另一套编码。假定训练集该字段 q01=−50 mm、q99=+50 mm，均匀分 256 个桶。实现约定 b=min(255,floor(256·u))，u=clip((x−q01)/(q99−q01),0,1)，常量字段单独处理。此时 u=0.64385，b=164，桶中心是 14.258 mm。边界两侧的值会折到末端桶，协议应同时记录饱和率。训练集统计和 256 桶在这里用于演示，归档实录使用的是第一章的粗档位。

```text
14.385 mm → 0.64385 → bin 164 → "164"
SmolLM2 isolated text: ["1", "6", "4"] → [33, 38, 36] → 3 embedding rows
causal prefix → logits over vocabulary → −log p(next target ID) → gradient
```

把字符串 “164” 放入实际聊天模板后，逐个目标 ID 用 CE 计分。若只有一个目标 ID 且预测概率为 0.25，该位置损失是 1.386 nats。若拆成三枚 token，则各自用不同长度的参考前缀预测，再按有效位置平均。CE 由词表概率决定，相邻桶的物理距离要靠解码后的毫米误差另测。

跨本体合并先定义共同的工具参照系和单位。若另外要存关节槽位，固定并注明具体关节语义。例如存 7 个关节槽与 1 个夹爪槽，单臂 Piper 可存 [q1,q2,q3,q4,q5,q6,0,g]，对应有效位 [1,1,1,1,1,1,0,1]。给学生写文本时第七槽可省略或写 unknown。此有效位屏蔽测量字段，attention mask 屏蔽序列 padding，而 label mask 控制训练目标，各自在不同环节生效。

<a name="cpt"></a>

### 2.6 同一条轨迹怎样生成 CPT 文档和 SFT 样本

持续预训练（CPT）可以把多步记录写成完整文档，带文档边界与固定字段顺序，与通用文档或代码语料在 token 层混合，再做因果语言建模。SFT 把一次判断包装成问答，只给目标位置算 loss。交互式数据里环境回执由执行器产生，故 SFT 做下一动作时通常把回执放在后续轮上下文。若任务明确是后果预测，同一回执可作为另一条样本的答案。

```text
CPT document: state_t → command_t → receipt_t → state_(t+Δ) → next turn …
SFT action:   [task, history through state_t] → [command_t]
SFT outcome:  [task, history through state_t, command_t] → [receipt_t or state_(t+Δ)]
```

实际训练先把一整个 episode 分到独立集合，再按窗口导出文档或问答。用目标模型的 tokenizer，把 ID 按文档边界写入 loader 支持的索引格式，例如 Megatron 的 .bin/.idx。训练器读定长序列，移位得到下一 token 目标。混合比例需记录采用 token、样本还是文档计数，并在固定更新预算下评估。分享讨论中的大规模 CPT 是拟议方案，本文的训练实例来自所引用的公开论文。

[Megatron-LM · preprocess_data.py](https://github.com/NVIDIA/Megatron-LM/blob/main/tools/preprocess_data.py)

<a name="distillation"></a>

## 三、怎样取得 GPT 或 Claude 的具身任务监督，并蒸馏给 LLM

第二章假设动作标签已经存在。这里追问它是怎样来的：谁真的做过任务，谁写下理由，谁判断这一步成功，学生最终学哪一段文字？下列论文中，只有作者实测的是实测结果，数据接口示意不计作实验。

<a name="cot-types"></a>

### 3.1 两个维度：教师留下了什么，最后由谁执行？

「直接出 EEF」和「调用工具」描述动作接口。「决策前的公开理由」「摘要」「看过正确答案后补写的解释」描述文字来源。两轴可以组合：教师只回一组 EEF，有动作标签；回复里另带可见的任务证据，才多一份解释标签；发了工具调用，还要等执行器真实返回，才能组成交互轨迹。

| 记录形态 | 可采集的字段 | 学生能学的输出 |
| --- | --- | --- |
| 直接 EEF | 同一时刻的观察，教师返回的位置、朝向、夹爪；说明绝对/增量与坐标系。 | 文本动作或离散码。单靠最终数值无法识别当时的内部推导。 |
| 可见说明 + 决定 | 本轮调用时给教师的观察、它公开写出的任务证据或子目标、它选择的下一步。 | 可同时监督说明与命令，也可只监督命令。是否让学生部署时写说明要和训练格式一致。 |
| 工具或代码 | 可用工具签名、名称、参数、调用 ID、真实执行回执、下一轮观察。可见理由另存。 | 选工具、填参数、读回执再行动。工具返回的坐标或错误信息由环境提供。 |
| 回看后的纠错 / 总结 | 完整失败记录、首错位置、教师修改建议；保留教师是否见过答案、奖励或后续状态。 | 用纠正后的决定监督原前缀；也可用有额外信息的教师为动作评分。 |

已有一份可直接检查的 EEF 回答：EHR21G 实验要求 GPT 只返回绝对末端位姿。归档 L1 输出含 xyz_m 和 quat_xyzw；其中 xyz_m 为 [0.62233158, 0.26702967, 0.13476151]。这是另一个机器人、另一套单位和协议，也只有回答，没有存任何理由。对这样一行事后追问得到的文字，应单列为「事后解释」。

<a name="teacher-loop"></a>

### 3.2 GPT 真正做一遍任务：AgentTuning 的采集与蒸馏

这是早期工作（2023），也是一条完整的「GPT 做具身任务 → 纯文本 Llama 学」公开链路。作者把目标、接口格式和一条成功示范交给 GPT-4-0613。ALFWorld 每轮返回文字观察，GPT 给出可见的思考/行动文本，环境解析并执行动作，再返回下一观察。给教师的是可交互环境；原始训练材料是一连串有先后次序的消息。

作者按任务奖励筛选。ALFWorld 从 954 个训练任务指令得到 336 条筛后轨迹，平均 13.52 轮。训练 AgentLM 时将 AgentInstruct 与通用指令数据混合，对 Llama 2 Chat 的模型输出计算损失。环境文字保留在上下文中。回到开柜门的例子，只要训练目标是学会动作，就能用当前前缀预测 open cabinet 2；保留教师可见说明时，学生还会学到如何把观察写成决策依据。336 是轨迹条数，35.2% 是筛后比例，二者都不是学生成功率。

论文表 4 的 ALFWorld 评估有 50 条任务。7B 的 Llama 2 Chat 报告 2.0% 成功率，同规模 AgentLM 为 84.0%。这一对照衡量整个指令微调方案的效果。要单独估计可见理由的贡献，还需要固定动作标签和训练预算，再比较有无理由监督。

[论文 §2、表 1 与表 4](https://arxiv.org/html/2310.12823) · [AgentInstruct](https://huggingface.co/datasets/THUDM/AgentInstruct) · [作者代码与训练入口](https://github.com/THUDM/AgentTuning)

<a name="methods"></a>

### 3.3 最近两个月：GPT 或 Claude 在训练链里分别做了什么？

检索窗口为 2026-10-07 至 12-07。下表对齐的是教师权限、学生的可见输入和训练信号。成绩按论文自己的任务与对照解释；网页、代码和文字化家务环境各有不同的成功定义。

| 工作与任务 | 教师如何提供监督 → 学生如何更新 | 论文内对照与代价 |
| --- | --- | --- |
| [ECOS · 2026-11](https://arxiv.org/html/2611.12232v1) · ALFWorld / WebShop | 先从成功和失败轨迹生成材料，每组让 GPT-6.1 sol 写 8 条反思和 1 条归纳技能。用这些文本初始化分析能力。在线阶段再由能读额外技能的同模型教师给动作 token 偏好；结合相似观测下执行不同命令的环境回报加权。部署的 Qwen2.5 只读正常观测。 | 未见 ALFWorld 任务，同协议下 3B / 7B 相对 GRPO 高 11.0 / 7.6 个百分点。可利用失败信息；需要环境交互及本地教师的分布。GPT 在初始化阶段写反思。 |
| [WebKD · 2026-10](https://arxiv.org/html/2610.19834v1) · 网页文本代理 | 浏览器先把页面变成带元素 ID 的无障碍树。学生在这些文本状态上跑失败轨迹；闭源教师定位首错，针对学生原先访问的每个后续状态，参照学生文风改写理由、记忆和动作。更新时依据理由对正确动作概率的贡献给理由加权。 | 相同提示、状态和风格样例下，论文的编辑器替换对照给出 GPT-5.5 为 41.1%，Claude Opus 5 为 33.3%。这是网页学生成绩；优势是监督覆盖学生自己会访问的失败状态，代价是逐步调用教师。 |
| [Retrospective Self-Distillation · 2026-10](https://arxiv.org/html/2610.27495v1) · ALFWorld 等 | Claude Opus 4.8 修改受限的上下文配置，例如检索哪些先例、是否带反思或事后信息。带额外上下文的本地模型重评学生已执行的动作，将分布差异蒸馏回只看正常历史的 Qwen3。 | 适合回顾失败和比较替代信息。这里 Claude 产出的是配置改动，真正给动作概率的是本地教师，不能把它统计成 Claude 原始 CoT 样本。 |
| [Stepwise-Querying · 2026-10](https://arxiv.org/html/2610.41769v1) · 数学与代码 | 取简短公开解答，拆成待检查步骤，分别让教师推导、检查条件和纠错，再拼成可见解答做常规 SFT。论文实测教师为 DeepSeek-V4-Pro 与 GLM-5.2。 | 16 个教师×学生×基准组合中 14 个列第一。无需教师内部概率，成本随步骤增加。能借用其询问方式；论文没有测试 GPT 操作机械臂。 |
| [TraceForge v3 · 2026-10](https://arxiv.org/html/2610.29680v3) · 代码 | 固定任务和教师最终答案，由另外训练的生成器写符合学生模型家族风格的推导，critic 选样，再对 Qwen3.5-9B-Base 做 prompt-masked SFT。可给只有 GPT 可见答案的数据补上合成解释。 | 同一组 Fable 5 答案、5,000 个样本，表 1 的 HumanEval+ 为 64.63→68.29，MBPP+ 为 52.38→59.52。优势是可以固定答案比较解释；生成与筛选额外耗算力，风格相似不能证明原推导被恢复。 |

ECOS 和回顾式蒸馏有两个不同的教师阶段，读论文时尤其容易看错。闭源模型写的反思或配置可以保存成文本；后续逐 token 的教师概率来自研究者能运行的本地语言模型。只有答案与公开说明的 API 记录，足够做文本 SFT，却不能据此重建闭源教师在每个位置的整张概率表。

<a name="capture"></a>

### 3.4 「把 CoT 套出来」：哪些内容实际可得？

Hua 的综述 v1 发布于 10 月 21 日，v2 发布于 11 月 30 日。其公开摘要将 3–10 月的八项研究分为三类：从可见输出重建、把中间内容诱导到可见通道、重放已有轨迹。三类所声称取得的对象不同。重建算法可以为同一答案生成多条相互不同但都合理的推导。要声称逐字恢复，必须有同次生成的参考轨迹来核对；下游任务涨分只支持训练效用。

实际采集时，可以把请求设成有明确用途的任务输出，例如让教师指出当前观测支持的事实、给出下一条命令、列出执行后要检查的反馈。保存实际可见回复、模型版本、教师当时可见的历史、是否已给参考答案。若接口返回 reasoning summary，原样标为摘要。OpenAI 的 reasoning item 将 summary 与 encrypted_content 分列；Claude 对支持的模型/配置区分 summarized 与 omitted 显示。空摘要、用量计数、签名或加密字段没有可直接作为文字标签的步骤。

若手里只有 EEF 和终局，可走两条已发表的思路。按 Stepwise-Querying 询问可单独核对的局部判断，或按 TraceForge 的思路给既有答案配一条新解释。用于具身数据时，可核对「柜门是否关着」「参考动作在当时是否可执行」。生成后应标上谁写的、写的时候是否看过答案；不能从一次成功位移推断教师当时一定采用了哪条推理。这里对具身字段的映射属于应用说明，两篇论文的实测任务是数学或代码。

[综述 v2](https://doi.org/10.20944/preprints202610.2022.v2) · [版本及公开摘要](https://api.crossref.org/works/10.20944/preprints202610.2022.v2) · [OpenAI SDK](https://github.com/openai/openai-python/blob/main/src/openai/types/responses/response_reasoning_item.py) · [Anthropic SDK](https://github.com/anthropics/anthropic-sdk-python/blob/main/src/anthropic/types/thinking_config_adaptive_param.py)

<a name="loss"></a>

### 3.5 同一份教师日志，可以教学生三种不同的事

| 训练方式 | 输入与 loss | 用什么证据判断有用 |
| --- | --- | --- |
| 只学命令 | 任务与当前可见历史 → 下一 EEF 字符串或工具名及参数。loss 只覆盖命令。若部署不写理由，训练输入里也不给标准理由。 | 固定参数协议，检查可解析率、实测动作偏差、终局或任务成功率。速度成本低。 |
| 可见说明 + 命令的 SFT | 按顺序生成说明 r 和命令 a。可分开平均 L_reason 与 L_action 后加权，避免长说明仅凭长度主导训练。部署若先生成 r，也要在自生成的 r 上测 a。 | 对比命令-only，控制原始任务、样本量与更新预算；测未见任务、无效调用、令牌和延迟。 |
| 失败后的步骤纠正或动作蒸馏 | 学生先执行，冻结首错前缀，教师写改正标签；或由额外上下文的本地教师给学生动作概率差。未来结果只给标注器，学生仍读当时可见信息。 | 在学生自己的失败状态测恢复。WebKD 有额外教师查询成本，ECOS 有环境采样和本地模型计算成本。 |

以下字段示意沿用公开柜门轨迹中的动作。reason 字段是本页编写的可见证据示例。采集时应先冻结学生前缀，再请求教师输出文字与动作。解析动作并交给环境执行，将真实回执另存。导出本轮时只保留截至当前的前缀和要监督的 assistant 字段。

```text
student_prefix = [task, prior_turns, "The cabinet 2 is closed."]
visible_reason = "The closed cabinet blocks inspection of its contents."
command = "ACTION: open cabinet 2"
receipt = env.step(command)

export(action_only):    prefix → command                     loss: command
export(reason_action):  prefix → visible_reason + command    loss: reason + command
next_turn_prefix:       prefix + command + receipt
```

保留教师模型版本、回答形式和是否看过参考动作或未来回执。若教师在看完结果后写解释，将它标成事后标签。若教师调用外部测量工具，由工具真实回执提供数据，学生监督的是选择工具、生成参数与读完回执后的下一条决定。

<a name="latent"></a>

### 3.6 显式蒸馏与潜在推理训练

显式蒸馏把可见证据、子目标或纠错写成 assistant token，按对应 span 算 CE，推理时可读、可核对。Coconut 给出了文本 LLM 的另一种实现：先用带步骤的文本监督，再逐步用模型自身最后一层的连续隐藏向量替换中间文本步骤，把向量当成下一位置的输入，仍用剩余文本与最终答案的 CE 反传。比如「看到门关着 → 先开门 → 输出 open cabinet 2」中，两句推导可逐步替换为内部计算，工具命令仍是可见文本。这个例子是任务映射，Coconut 的公开评估覆盖数学和逻辑推理。

[Coconut · Training Large Language Models to Reason in a Continuous Latent Space](https://arxiv.org/abs/2412.06769)

<a name="evaluation"></a>

## 四、用原子评估反向设计训练数据

同一个任务成功率会同时受到感知、规划和执行的影响。要检验纯文本 LLM 的某项具身能力，可以把一个问题做成一对尽量相同的前缀，只改真正决定答案的证据。

<a name="atomic-eval"></a>

### 4.1 五种能力对应五种训练行

| 要测的能力 | 学生看到的配对输入 | 标签来源、评分和测试难例 |
| --- | --- | --- |
| 执行状态 | 同问题问两个时刻，例如夹爪闭合后杯子是否跟随。给夹爪和杯子观测，保留未知项。 | 用同步物体轨迹、接触或人工复核标注未开始、进行中、完成、失败。测宏平均 F1 和配对全对率。用空夹、打滑、先抓住又掉落作难例。 |
| 空间关系 | 同指令只换参照物或位置。给部署可取得的对象位置、相对方位和坐标系。 | 用标定后的 3D 轨迹或仿真标注，测关系准确率和厘米误差。目标若是推断坐标，输入只留可用的间接测量。按未见布局和物体留出。 |
| 物理后果 | 同场景和推力，只换支撑、姿态或可观测的材质。询问会滑、会倒还是保持。 | 取有重复的实测回放或经校验的仿真回放。测结果准确率和配对翻转准确率。隐藏摩擦参数时允许不确定或预测分布。 |
| 动作与语言对齐 | 给带单位、工具坐标系和时间窗的片段，选语言描述，反向也做一遍。负项只换方向、开合或目标对象。 | 以示范时间段和独立动作标注对齐。测选择准确率或 Recall@k，按轨迹留出，同任务内抽难负项。 |
| 单步状态转移 | 给同一个初态与两条相异命令，例如往左或往右推，同样预测半秒后的变化。 | 用仿真分支或重置后的真机回放标注未来实际位置和状态。测厘米 MAE、谓词准确率与配对正确率。保留无效命令和无变化的支路。 |

每行记录 episode、时间窗、输入字段、标签来源和配对 ID，同一对留在同一数据划分。普通 SFT 可以分别训练每一项。显式配对的损失才要求按实现把两条样本同时取出。评估时同时报告单项与整对正确率，再做仅给题面、置换当前观测、移除动作的对照。对比基座与继续训练后的模型时，也要在同一套通用文本和代码题上评估。

<a name="real2sim"></a>

### 4.2 real2sim 如何产出可信的反事实样本

原始的真机视频先用于定位关键物体和恢复相对尺度。柜门任务还需重建转轴、把手、限位和碰撞网格，滑动任务要估计接触面、质量和摩擦。用带位姿或可跟踪标记的真实交互日志约束参数，再用预留交互作回放校验。Real2Worlds2Real 描述了用编码 agent 建交互资产、运行任务相关仿真检查、失败后迭代，再生成场景变体。该论文提供的是仿真构建与机器人操作的证据。这篇博客把经验证的场景用于生成文本标签。

```text
real calibration + interaction logs
  → recover geometry, articulation, contact and parameter ranges
  → replay held-out hardware actions and compare angles, paths and contacts
  → branch from one state with changed action or one scene variable
  → roll out and label outcome with episode, time, version and provenance
  → serialize observable prefix and paired text targets
```

例如采集几次不同开门角度的真机回放，用其中一部分拟合铰链和限位，再核对预留回放中的门角、接触时刻与拉动结果。仿真通过这组检查后，可从同一初始开度分别生成拉把手、推门板、在门外空拉的分支。给学生当下的门和把手观测以及动作描述，答案取模拟器的后续门角和是否打开，标签标记为 sim。再用独立真机样本检验相同问题；两域成绩分别报告。扩展时按通过回放验证的资产数、保留的反事实对数和真机校验覆盖来衡量。

[Real2Worlds2Real · execution-grounded verification](https://arxiv.org/abs/2611.31098)

<a name="references"></a>

## 来源、日期与原始材料

近期方法按 2026-10-07 至 12-07 定向查询 arXiv、OpenAlex，逐篇核对任务、学生输入与作者的方法段。AgentTuning 和 ALFWorld 作为窗口外的早期实现。综述分类取自 Crossref 收录的作者摘要。本文没有运行新的策略训练或服务器任务；分词实例仅核对输入表示。

<a name="papers"></a>

[ECOS](https://arxiv.org/html/2611.12232v1) · [Retrospective Self-Distillation](https://arxiv.org/html/2610.27495v1) · [WebKD](https://arxiv.org/html/2610.19834v1) · [Stepwise-Querying](https://arxiv.org/html/2610.41769v1) · [TraceForge v3](https://arxiv.org/html/2610.29680v3) · [Hua · v2](https://doi.org/10.20944/preprints202610.2022.v2)

<a name="datasets"></a>

[AgentInstruct](https://huggingface.co/datasets/THUDM/AgentInstruct) · [ALFWorld · ReAct](https://github.com/THUDM/AgentTuning/blob/e33a45d7eab2b63cac4d1956da1e6377fca9fcc7/AgentBench.old/src/tasks/alfworld/prompts/alfworld_multiturn_react.json) · [AgentTuning](https://github.com/THUDM/AgentTuning) · [RoboDojo](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo)

<a name="downloads"></a>



[归档 MuJoCo 放物回放，可对照首帧、动作与物体变化。](eef-transfer-study/aligned-place.mp4)

<a name="citation"></a>

## 引用

EEF / VLM Lab，《具身数据怎样训练一个语言模型？》，2026-12-09。引用论文成绩时，请引用相应作者和表格。
