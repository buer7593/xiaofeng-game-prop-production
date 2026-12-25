"""离线核查两份资产在两个版本下的可比证据，不载入 .blend 或发送请求。

python blender_regression.py 旧检旧件.json 旧检新版.json 新检旧件.json 新检新版.json
输入由 Blender 的 asset_review 任务用同一组 quality、motion.pairs 与时刻对照生成。
可在行尾加一份修前和一份修后 within + probes 行程报告。
不依赖特定项目名称或本机路径。
"""
from pathlib import Path
import json
import sys


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify(pre,post,bad,good,extended=()):
    for a,b in ((pre,bad),(post,good)):
        check(a.get("sha256") and a["sha256"]==b["sha256"],"不同版本需检查同一份工程")
    check(bad["sha256"]!=good["sha256"],"修前与修后的工程应不同")
    rows=[pre,post,bad,good]
    check(all(r["motion"]["frames"]==bad["motion"]["frames"] for r in rows),"采样时刻不一致")
    common=[d["pair"] for d in bad["motion"]["clearance"]]
    names=sorted(bad["source_faces"])
    check(common and names and bad["motion"]["frames"],"请选择部件、自交面检查和采样时刻")
    for r in rows:
        check([d["pair"] for d in r["motion"]["clearance"]]==common,"测距对象不一致")
        check(sorted(r["source_faces"])==names,"源网格不一致")
    def measures(r):
        return r["motion"]["clearance"]
    def issue_count(r):
        return sum(r["source_faces"][n]["nonadjacent"]["pair_count"] for n in names)
    check(issue_count(bad)>0 and issue_count(good)==0,"旧件应有非邻面穿越，修正后应清零")
    check(all(x["minimum"][1]==0 for x in measures(pre)),"旧件表面距离应为零")
    check(all(x["minimum"][1]>0 for x in measures(post)),"返修后应留出活动间隙")
    check(all(x["penetration_frames"] for x in measures(bad)),"未识别所有穿插")
    check(all(not x["penetration_frames"] and x["minimum"][1]>0 for x in measures(good)),"修后误报或未脱离")
    result=dict(common_samples=len(bad["motion"]["frames"]),pairs=len(common),
                old_classified=all("penetration_frames" in item for item in measures(pre)),
                old_checked_self=all("nonadjacent" in x for x in pre["source_faces"].values()),
                before_self=issue_count(bad),after_self=issue_count(good))
    if extended:
        check(len(extended)==2,"扩展行程需成对提供")
        frames=extended[0]["motion"]["frames"]
        check(frames and frames==extended[1]["motion"]["frames"] and any(int(f)!=f for f in frames),"应比较相同子帧")
        requested={tuple(sorted(p)) for p in common}
        for target,doc in zip((bad,good),extended):
            check(target["sha256"]==doc["sha256"],"行程与静态文件不同")
            m=doc["motion"]["internal"]
            rows={tuple(sorted(x["pair"])):x for x in m["hits"] if x["penetration_frames"]}
            expected=target is bad
            if expected:
                check(requested <= set(rows),"组内漏检")
                check(all(len(rows[p]["penetration_frames"])==len(frames) for p in requested),"缺少部分时刻的穿插证据")
            else:
                check(not requested.intersection(rows),"组内返修未通过")
            signed={tuple(sorted(z["spec"]["pair"])):z for z in m["probes"] if "face" in z["spec"]}
            for p in requested:
                check(p in signed and signed[p]["coverage"]=="complete","指定方向缺测")
                z=signed[p]
                check([t[0] for t in z["samples"]]==frames,"方向时刻缺测")
                check(z["maximum"][1]<0 if expected else z["minimum"][1]>0,"方向测量不符")
        result["motion_samples"]=len(frames)
    return result


if __name__=="__main__":
    check(len(sys.argv) in (5,7),"需四份报告，可增加两份组内复测报告")
    files=[json.loads(Path(f).read_text(encoding="utf-8-sig")) for f in sys.argv[1:]]
    print(json.dumps(verify(*files[:4],extended=files[4:]),ensure_ascii=False,indent=2))
