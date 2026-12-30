# 小风游戏道具制作与验收

面向 Blender 的游戏道具技能，支持原创设计、按原画还原、局部返修和静态资产验收。当前版本为 **2.19.0**。

单独写方案、复盘、周报或验收答复时，按[报告归属和日期命名](.agents/skills/xiaofeng-game-prop-production/references/制作全流程.md#独立文档与项目复盘)先确定落盘位置。

单件报告随被验版本，项目级文档按已有分类存放。文件和批次各自标注日期与时间。

支持[自主原画](.agents/skills/xiaofeng-game-prop-production/references/道具原画.md)、[多视图和圈注返修](.agents/skills/xiaofeng-game-prop-production/references/原画制作.md)与[原画版本与返修记录](.agents/skills/xiaofeng-game-prop-production/references/原画记录.md)。在 Codex 里直接给出原图、标注或修改意见即可。已有参考图提示词技能时按需读取，单独安装也能使用。无需固定图数、项目表单或建模。原画工具使用 Python 3.11+ 和 Pillow。工具只负责准备指令与本地文件，由具备图像能力的宿主按用户要求执行生成。

保留自主创作、已有分档和本地制图方法。按需选择[同机位比较、共享图集与指定材质验收](.agents/skills/xiaofeng-game-prop-production/references/对照与回读.md)。自动取景、逐网格 UV 和查图摘要的原有用途不变。使用预览的 --match 才锁定基准，FBX 的 --spec 仅检查声明的成员和通道。检查不要求用户先填写规格文件。

## 2.19.0 离线 3D 展示

静态道具模型默认使用[三维展示页](.agents/skills/xiaofeng-game-prop-production/references/三维展示页.md)。单版自动取景，多版可在同一模型上滑动比较底色。保留光照、纯底色、法线和线框检查，机位与名称按资产设置。本版也补全结构法线、框口接色及手绘笔触的验收。

在技能目录中用 Node.js 20+ 运行 `node scripts/prop_viewer.cjs config.json output.html`。输入示例为 `{"model":"asset.glb","title":"台灯"}`。按展示页说明准备项目外依赖后，可在仓库根运行 `node --test tests/viewer.test.cjs`。仅成品内嵌当前道具和查看器，技能源码不含示例项目模型或贴图。

## 2.18.0 高模倒角与结构法线

从[高模、UV 与法线回贴](.agents/skills/xiaofeng-game-prop-production/references/高模倒角与法线烘焙.md)按需取用。依据画面与实际网格判断是补轮廓、调整倒角，还是查接缝、投射与灯光。保留用户对本版 UV 的审核。工具、顺序、局部参数和对照方式由模型按委托选择。此次更新为制作与验收指导，未增加烘焙程序或运行依赖。

## 开始使用

在支持项目技能的客户端打开仓库，或将完整的 [xiaofeng-game-prop-production](.agents/skills/xiaofeng-game-prop-production/) 目录复制到客户端的技能目录。保留仓库根目录的 [MIT 许可证](LICENSE) 和随包的第三方许可文件。新会话中的技能入口为 [SKILL.md](.agents/skills/xiaofeng-game-prop-production/SKILL.md)。

可以直接这样提需求。

> 用 $xiaofeng-game-prop-production 设计一只旧航海箱。先看轮廓和黄铜包角，暂时不用出贴图或 FBX。

> 检查书柜 FBX 的尺寸、材质和 UV，确认三角面不超过 900。只报告问题，保留原文件。

## 按交付目标选择工具

在技能目录中运行命令，输入文件保持只读，输出目录须为新路径。各项工具独立调用。

| 任务 | 运行条件 |
| --- | --- |
| 可编辑母版布线 | [源模型核对](.agents/skills/xiaofeng-game-prop-production/references/验收用法.md#源模型布线核对)使用 Blender 后台底座，分别报告原始面型和折算三角数。贴图与导出所需的三角化在临时数据上完成。 |
| GLB 校验 | Python 3.11+、Node.js 和随包的 glTF-Validator，无需安装 npm 包 |
| FBX 独立回读 | 在独立 Blender 后台进程中运行 [audit_fbx.py](.agents/skills/xiaofeng-game-prop-production/scripts/audit_fbx.py) |
| 导出 FBX、五视图预览、稀疏 UV 修复 | 另需兼容的 Blender 后台任务运行器，由使用环境提供。导出与修复需要 Node.js，修复还需 Pillow |
| Unity 离线交接 | Python 3.11+ 和配套的导出目录。生成验收脚本后需审查，实际导入另行验证 |

例如，在技能目录中检查一个 GLB 文件。

```sh
python -B scripts/prop_tools.py validate model.glb check-output
```

更多参数见[验收用法](.agents/skills/xiaofeng-game-prop-production/references/验收用法.md)。Blender 实测版本为 5.3.1。工具包不预设本机路径。`topology`、`preview`、`export` 和 `repair` 需要用 `--toolbox` 指定可信的后台目录，其下应有 `backend/run_blender_task.py`。也可沿用已配置的工具箱根目录，详见验收用法。可用 `--blender` 指定 Blender 程序。`validate` 和 `unity-plan` 可独立运行。

用户审核本版 UV 通过后，默认按[贴图分区与精修](.agents/skills/xiaofeng-game-prop-production/references/贴图分区与精修.md)采用 E 自主混合。大模型按原画和实际效果选择保留、替换、重画或混合。脚本或 Blender Texture Paint 可负责定位和绘制，可编辑分层用 Ucupaint，程序材质可选 Designer 或 Material Maker，局部 AI 可选 Krita AI 或 ComfyUI。按需使用已获授权的环境，不要求全部安装或调用。贴图制作与回贴检查见[图集制作](.agents/skills/xiaofeng-game-prop-production/references/atlas.md)。

[外部生成](.agents/skills/xiaofeng-game-prop-production/references/外部生成与接收.md)按需启用。Tripo 仅使用官方 Studio MCP 个人积分。先做离线评估，实际建模、上传与扣费须在用户确认范围内。旧开发者接口已停用。可按需使用[分件与局部返工](.agents/skills/xiaofeng-game-prop-production/references/分件制作.md)。仓库不包含账户配置、访问凭据或示例模型。

## 离线验证

用已具备 NumPy 和 Pillow 的 Python 3.11+ 在仓库根目录运行 `python -B -m unittest discover -s tests`。测试使用合成数据，不启动 Blender、SP 或 Unity，不连接外部服务。不能替代实际导入、棚拍和成品视觉验收。前文 Blender 5.3.1 的历史实测仅对应先前功能，2.2 新增的宿主接口需要单独实测。

## 许可

本项目自有代码与文档按 [MIT](LICENSE) 许可发布，版权归 buer7593 所有。

随包的 [Khronos glTF-Validator](https://github.com/KhronosGroup/glTF-Validator) 2.0.0-dev.3.10 保留 [Apache-2.0](.agents/skills/xiaofeng-game-prop-production/scripts/vendor/gltf-validator/LICENSE) 和[第三方声明](.agents/skills/xiaofeng-game-prop-production/scripts/vendor/gltf-validator/NOTICES)。外部服务、工具和素材适用各自的条款。

## 2.4.0 更新

道具可按需核对装配方向、轴向与运动抽样，识别图集中完全未采样的成员。原画修订继承上版引用，分别说明修改范围、意图和确认依据。使用原画草案脚本时，取消、进度、失败与恢复也要传最近一次返回的 --stamp，旧草案先用 status --task 读取。日常创作可直接从对话开始。

## 2.9.0 更新

支持[非邻面穿越、组内装配与子帧复核](.agents/skills/xiaofeng-game-prop-production/references/联动复核.md)。沿用 asset_review，可选方向探针、接合声明和镜头可见性，支持按实际覆盖对照返修前后。由大模型按用途自由选用，历史案例只辅助判断。

两类返修回归见 [离线样例](tests/test_motion29.py) 和 [实物对照](tests/blender_regression.py)。真实项目文件与本地反馈不随技能分发。

## 2.8.0 更新

可按需从 [联动复核](.agents/skills/xiaofeng-game-prop-production/references/联动复核.md) 取用只读装配检查。它能区分同向重叠、反向贴合、不同材质的外露采样和网格内部的分离部件。可按镜头、活动状态和预算复查局部形体。省略 `fit_check` 时沿用原有行为。保留自由创作，不设固定工作流。

表面检查复用小风场景搭建的几何算法。随附 [MIT 来源声明](.agents/skills/xiaofeng-game-prop-production/licenses/LKC218-MIT.txt) 及本仓许可。

## 2.5.0 更新

建模前按件进行道具面数智能评估。按装配意图检查活动件父子链，比较网格复用候选与屏幕细节成本。母版、实例和镜头按实际引用跟踪版本。保留旧项目，按需补绑。见[联动复核](.agents/skills/xiaofeng-game-prop-production/references/联动复核.md)。工具只读复核已保存工程，不强制建库。

## 2.10.0 更新

沿用 [asset_review](.agents/skills/xiaofeng-game-prop-production/references/联动复核.md)，可独立测量伸缩件的有效轴向套接、脱开间距，以及相对随动支架的多级传动相位。保留子帧证据与缺测原因。模型按实际需求自由选择，不加固定流程，历史案例只作辅助。

## 2.11.0 更新

按需检查局部修改后没动的邻件，定位接缝外露、平滑面转角变化和源四边面的扭曲。可用同机位区分结构外露和装饰遮挡。见[局部复核](.agents/skills/xiaofeng-game-prop-production/references/联动复核.md#局部修改的连带影响)。大模型自主选择检查范围，历史案例只作参考。

## 2.11.1 更新

[制作资料随版本归位](.agents/skills/xiaofeng-game-prop-production/references/制作全流程.md#制作资料随版本归位)。不再单设「制作记录」目录。配方、脚本输入、核验数据和补交的报告跟随对应产出，整理存量时先验证引用和保留位置，再清理重复文件。

## 2.11.2 更新

工具环境和缓存必须放在项目目录外。默认不生成压缩包，直接交付对应版本的实体文件。 只有用户明确要求或交付规范要求单一压缩包时才打包。具体路径、依赖检查和验收规则见[工具环境与打包](.agents/skills/xiaofeng-game-prop-production/references/制作全流程.md#工具环境与打包)。

## 2.17.0 同机位感知检查

默认沿用 E 自主混合，用 Ucupaint 保留最终笔触的可编辑分层与蒙版。由大模型根据作品、玩家视距和返修范围选择工具、参数和检查方式。按需对同一机位的成图运行 [NVIDIA FLIP](https://github.com/NVlabs/flip)，查看全图和选区差异，追踪接缝、错位和意外改动。保留原有像素保护检查和人工判断。没有固定的 FLIP 合格线。

在 `scripts/compare_views.py` 原命令后加 `--flip`。可选使用官方 `flip-evaluator`（BSD-3-Clause）和 NumPy，不在技能中分发二进制。只做原 RGB 比对时仍用 Pillow。参数、清单和限制见[对照与回读](.agents/skills/xiaofeng-game-prop-production/references/对照与回读.md#nvidia-flip-感知检查)。

## 2.16.0 自主绘制与可编辑返修

贴图默认用 E 自主混合，正式制图在 Ucupaint 保留可独立修改的终稿层与蒙版。按部位判断是否需要[校准原画投射](.agents/skills/xiaofeng-game-prop-production/references/贴图分区与精修.md)，可以保留现有成果、局部重画或只撤回一处。仅明确要求转 SP 时另存副本。

[UV 共用](.agents/skills/xiaofeng-game-prop-production/references/UV共用与审核.md)由模型结合图案、纹向、受光与后续单改需求决定。保留本版 UV 送审约定。可选的贴图核验区分遮挡、选区和扩色，排布报告区分释放的像素与主视面实得像素。没有固定的层数、工具清单、参数或混合比例。

## 2.15.0 手游 UV 共用与审核

原画先定母件、镜像、色差和独占图案，建模规划复用。白模初拆后核对完整岛、不同切分的同足迹和整数格偏移。每个图集整体排布，主面优先，复用组只排一次。[部件标记与操作](.agents/skills/xiaofeng-game-prop-production/references/UV共用与审核.md) 包含 `production.py candidates / pack / review`。在用户明确通过本次 UV 后才执行绘制、回贴和修复转移。贴图混合、局部回填与稀疏修复的命令已更新。现有 NumPy 可运行基础排布，可选 SciPy 用于全局精排。

## 2.14.1 更新

贴图默认沿用 E 自主混合。分层使用 Blender 的 Ucupaint。仅当用户明确要求转成 Substance 3D Painter（SP）工程或交付 `.spp` 时，才为指定成果另存转换副本。只要求可编辑、提供旧样例或询问能否转换均不启动 SP。大模型可只用一个来源，按画面决定工具、步骤、参数和混合比例。

## 2.14.0 更新

[生产副本和 UV 复核](.agents/skills/xiaofeng-game-prop-production/references/生产复核.md)区分修形减面、只改贴图、仅重排和重拆缝。支持同位截面、实际切边差异、直条目标、成对密度与净距、逐角贴图回接。多级缩图对比同时报告局部新增风险和未采样小面。可用保存的相机或测试角度采样。对照材料可交由[独立盲评](.agents/skills/xiaofeng-game-prop-production/references/独立盲评.md)，观感与技术证据分阶段审核。最终选择归人工。

Python 3.11+，复用 NumPy 与 Pillow。仅抓取源文件时需要 Blender 后台底座。在技能目录用 `python -B scripts/production.py --help`、`python -B scripts/mip_review.py --help` 与 `python -B scripts/blind_review.py --help` 查看参数。离线比较不等同于引擎验收。

## 2.13.0 更新

E 自主混合让模型按参考图、现有工程和回贴效果选材。无需多套方案或固定参数。已有图案位置错误时可先校正或单独重画。可选的 `texture_regions.py mix` 支持给不同基础色指定相对权重图，保留未覆盖区域。用法和边界见[贴图分区与精修](.agents/skills/xiaofeng-game-prop-production/references/贴图分区与精修.md)。

## 2.12.0 更新

让模型按原画、现有成果和上模差异选择贴图工具、次序与参数。新增可选的离线交接工具 `scripts/texture_regions.py`，支持生成灰度蒙版、按选区回填差值和检查越界。工具使用 NumPy 和 Pillow，不启动宿主或推理服务。
