# 小风游戏道具制作与验收

面向 Blender 的游戏道具技能，支持原创设计、按原画还原、局部返修和静态资产验收。当前版本为 **2.0.1**。

## 开始使用

在支持项目技能的客户端打开仓库，或将完整的 [xiaofeng-game-prop-production](.agents/skills/xiaofeng-game-prop-production/) 目录复制到客户端的技能目录。保留仓库根目录的 [MIT 许可证](LICENSE) 和随包的第三方许可文件。新会话中的技能入口为 [SKILL.md](.agents/skills/xiaofeng-game-prop-production/SKILL.md)。

可以直接这样提需求。

> 用 $xiaofeng-game-prop-production 设计一只旧航海箱。先看轮廓和黄铜包角，暂时不用出贴图或 FBX。

> 检查书柜 FBX 的尺寸、材质和 UV，确认三角面不超过 900。只报告问题，保留原文件。

## 按交付目标选择工具

在技能目录中运行命令，输入文件保持只读，输出目录须为新路径。各项工具独立调用。

| 任务 | 运行条件 |
| --- | --- |
| GLB 校验 | Python 3.11+、Node.js 和随包的 glTF-Validator，无需安装 npm 包 |
| FBX 独立回读 | 在独立 Blender 后台进程中运行 [audit_fbx.py](.agents/skills/xiaofeng-game-prop-production/scripts/audit_fbx.py) |
| 导出 FBX、五视图预览、稀疏 UV 修复 | 另需兼容的 Blender 后台任务运行器，由使用环境提供。导出与修复需要 Node.js，修复还需 Pillow |
| Unity 离线交接 | Python 3.11+ 和配套的导出目录。生成验收脚本后需审查，实际导入另行验证 |

例如，在技能目录中检查一个 GLB 文件。

```sh
python -B scripts/prop_tools.py validate model.glb check-output
```

更多参数见[验收用法](.agents/skills/xiaofeng-game-prop-production/references/验收用法.md)。Blender 实测版本为 5.3.1。其他安装位置通过 `--blender` 指定程序，通过 `--toolbox` 指定含 `backend/run_blender_task.py` 的可信后台目录。

[外部生成](.agents/skills/xiaofeng-game-prop-production/references/外部生成与接收.md)按需启用。Tripo 默认为本地演练。只有明确授权上传和费用后才可提交任务。公开仓库不含示例模型、账户配置或凭据。

## 许可

本项目自有代码与文档按 [MIT](LICENSE) 许可发布，版权归 buer7593 所有。

随包的 [Khronos glTF-Validator](https://github.com/KhronosGroup/glTF-Validator) 2.0.0-dev.3.10 保留 [Apache-2.0](.agents/skills/xiaofeng-game-prop-production/scripts/vendor/gltf-validator/LICENSE) 和[第三方声明](.agents/skills/xiaofeng-game-prop-production/scripts/vendor/gltf-validator/NOTICES)。外部服务、工具和素材适用各自的条款。
