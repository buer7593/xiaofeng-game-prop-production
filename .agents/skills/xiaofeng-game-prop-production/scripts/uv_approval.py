"""UV 送审与制图前校验。记录真实用户决定，不代替人工核实消息来源。"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

from prop_binding import unique


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    require(path is not None, "缺少用户 UV 审核记录，停止在制图前")
    obj = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
    require(isinstance(obj, dict), "审核记录须为对象")
    return obj


def seal(obj):
    data = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def evidence(path):
    require(path is not None, "缺少审核对象")
    p = Path(path).resolve(strict=True)
    require(p.is_file() and p.stat().st_size > 0, "审核资料为空或并非文件")
    with p.open("rb") as src:
        return dict(path=str(p), sha256=hashlib.file_digest(src, "sha256").hexdigest())


def store(path, obj):
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    path = Path(path)
    require(path.suffix.lower() == ".json" and not path.is_symlink(), "请用新的 JSON 路径")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(data)
    require(seal(read(path)) == seal(obj), "写后复核不符")
    return obj


def label(s):
    return isinstance(s, str) and 0 < len(s) <= 256 and s.strip() == s and s.isprintable()


def create_review(kind, model, atlas, files, summary, out):
    """由布局验证或修复预案调用。所有路径绑定到同一套可回读实物。"""
    require(kind in ("layout", "repair") and label(atlas), "审核类型或图集名不正确")
    require(isinstance(files, dict) and files and all(map(label, files)), "缺少审核资料")
    require(isinstance(summary, dict) and summary and not summary.get("blockers"), "审核前先排除阻塞项")
    review = dict(schema="prop.uv-review/1", status="awaiting_user", kind=kind, atlas=atlas,
                  model=evidence(model), files={k: evidence(p) for k, p in files.items()}, summary=summary)
    return store(out, dict(review, review_id=seal(review)))


def review_at(path):
    review = read(path)
    ident = review.pop("review_id", None)
    require(ident == seal(review) and review.get("schema") == "prop.uv-review/1"
            and review.get("status") == "awaiting_user" and review.get("kind") in ("layout", "repair")
            and label(review.get("atlas")) and review.get("files") and review.get("summary")
            and not review["summary"].get("blockers"), "送审内容无效或已经变更")
    for info in [review["model"], *review["files"].values()]:
        require(evidence(info["path"]) == info, "模型、UV 或送审附件已改变，请重新送审")
    return dict(review, review_id=ident)


def check_event(event, ident):
    require(set(event) == {"role", "reference", "review_id", "decision", "reply"}
            and event["role"] == "user" and event["review_id"] == ident
            and event["decision"] == "approve_uv" and label(event["reference"]),
            "需要用户对当前送审版本的明确回复及消息定位")
    raw = event["reply"]
    require(isinstance(raw, str) and 0 < len(raw.strip()) <= 2000, "缺少用户原文")
    text = re.sub(r"[\s，、。！,.!]+", "", raw).lower()
    # 限定用户直接指向本次 UV 的肯定表态。只认可模型、假设句及否定句均不得推进。
    require(not re.search(r"[?？]|如果|假如|能否|请问|不通过|没通过|未通过|尚未|没看|不要|暂缓|先别|不确认|不同意|不批|不认可|否决|暂不|待审|未审|之前|上版|旧版|上次|技术|脚本|盲评", text),
            "回复未明确授权当前 UV")
    scope = r"(?:[\w、＋+与及和·-]{1,48}的)?"
    ver = r"(?:(?:这一版|这版|这个|本版|本次|当前版本|当前|此版|该版|最终版|这次)的?)?"
    subject = r"uv(?:方案|排布|布局|版本|图集)?"
    done = r"(?:我)?(?:已|已经)?(?:审核|审查|审定|验收)?(?:通过|批准|确认|没问题|可以|同意|定稿|合格)(?:了)?"
    verb = r"(?:我)?(?:同意|确认|批准|通过|采用|认可|就用)"
    onward = r"(?:(?:请|可以|现在|继续|就|直接|开始|正式|再|给我){0,4}(?:制作|绘制|画|做|开始|进入|继续)?(?:正式)?(?:贴图|上色|制图)(?:吧|了)?)?"
    pattern = r"(?:好|可以|好的)?" + r"(?:" + scope + ver + subject + done + r"|" + verb + scope + ver + subject + r"(?:" + done + r")?)" + onward
    require(re.fullmatch(pattern, text) is not None, "需明确批准本版 UV，不能代填、替换或改写用户原话")



def record(review_path, out, *, ident, reference, reply):
    review = review_at(review_path)
    event = dict(role="user", decision="approve_uv", reference=reference, reply=reply, review_id=ident)
    check_event(event, review["review_id"])
    value = dict(schema="prop.uv-decision/1", review=evidence(review_path), event=event)
    require(review_at(review_path) == review, "录入时送审版本发生变化")
    return store(out, dict(value, record_id=seal(value)))


def require_approval(receipt, model, atlas, kind="layout"):
    """每次写入前按当前实际模型和图集核实用户批准的具体版本。"""
    require(receipt and model and atlas, "正式绘制前需提供本版的 UV 审核记录、模型和图集")
    data = read(receipt)
    fingerprint = data.pop("record_id", None)
    require(fingerprint == seal(data) and data.get("schema") == "prop.uv-decision/1",
            "缺少有效批准记录，送审单本身不能授权")
    path = data["review"]["path"]
    review = review_at(path)
    require(evidence(path) == data["review"], "送审单已改变")
    check_event(data["event"], review["review_id"])
    require(kind == review["kind"] and atlas == review["atlas"] and evidence(model) == review["model"],
            "模型版本、图集或操作与批准范围不符")
    return review


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    new = commands.add_parser("record", help="仅记录用户对完整送审编号的真实审核回复")
    new.add_argument("review", type=Path)
    new.add_argument("out", type=Path)
    new.add_argument("--review-id", required=True)
    new.add_argument("--reference", required=True, help="用户回复的消息定位，不得用测试、附件或代理意见")
    new.add_argument("--reply", required=True, help="本次用户对 UV 的原话")
    check = commands.add_parser("check", help="制图前重新核实当前模型及图集")
    check.add_argument("receipt", type=Path)
    check.add_argument("model", type=Path)
    check.add_argument("--atlas", required=True)
    check.add_argument("--kind", choices=("layout", "repair"), default="layout")
    a = cli.parse_args(argv)
    try:
        if a.action == "record":
            record(a.review, a.out, ident=a.review_id, reference=a.reference, reply=a.reply)
            print("已记入指定版本的用户决定", a.review_id)
        else:
            value = require_approval(a.receipt, a.model, a.atlas, a.kind)
            print("与记录的用户决定一致", value["review_id"], value["atlas"])
    except (KeyError, TypeError, AttributeError, OSError, ValueError) as exc:
        cli.error(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
