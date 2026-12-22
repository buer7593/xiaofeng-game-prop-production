"""生成本次导出的 UnityMCP 编辑器验收脚本，未导入 Unity 时不产生宿主通过回执。"""
import hashlib
import json
from pathlib import Path
import uuid


def _digest(path: Path) -> str:
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"缺少或空的验收输入: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(output: Path) -> Path:
    """UnityMCP 按 Data、主文件顺序创建，等待每次重载，核对回执后反序移除。"""
    output = output.resolve(strict=True)
    target = output / "UnityPropQA.cs"
    for name in ("unity.json", "unity.png", target.name, "UnityPropQAData.cs"):
        if (output / name).exists():
            raise FileExistsError(f"拒绝覆盖宿主证据: {output / name}")
    source = Path(__file__).with_name("UnityPropQA.cs.template").read_text(encoding="utf-8")
    source = source.replace("@@RUN@@", uuid.uuid4().hex[:16])
    source = source.replace("@@FBX@@", _digest(output / "export/model.fbx"))
    source = source.replace("@@COLOR@@", _digest(output / "export/texture_01.png"))
    source = source.replace("@@OUTPUT@@", json.dumps(output.as_posix() + "/", ensure_ascii=True))
    # 当前 UnityMCP 按单个 8192 字节缓冲区读 JSON，预留转义及协议头空间。
    header, fields = source.split("    const string Root", 1)
    data, actions = fields.split("    [UnityEditor.Callbacks", 1)
    actions, checks = actions.split("    static Bounds Verify", 1)
    data = header + "    const string Root" + data + "    static Bounds Verify" + checks
    data = data.replace("Editor/UnityPropQA.cs", "Editor/UnityPropQAData.cs", 1)
    main = header + "    [UnityEditor.Callbacks" + actions + "}\n#endif\n"
    for path, part in ((output / "UnityPropQAData.cs", data), (target, main)):
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write("\n".join(line.strip() for line in part.splitlines()) + "\n")
    return target
