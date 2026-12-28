"""从送审快照生成一份无贴图的部件索引与占区图。"""
from xml.sax.saxutils import escape
import numpy as np

COLORS = ("#40c9b5", "#fdaf5e", "#c098f1", "#75adfa", "#ef8b95", "#b1d469", "#78dce5")


def polygon(points, color, line="#122032"):
    xy = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return f'<polygon points="{xy}" fill="{color}" stroke="{line}" stroke-width=".46"/>'


def draw(path, data, spec, state, summary):
    ids = state["group_ids"]
    groups = spec.get("groups", [])
    front = spec.get("front")
    azimuth = {"-Y": (.55, -1.), "+Y": (-.55, 1.), "+X": (1., .55), "-X": (-1., -.55)}
    x0, y0 = azimuth[front or "-Y"]
    titles = ["斜前方 · 从 "+front+" 侧", "斜后方"] if front else ["观察 A · 从 −Y 侧", "观察 B · 从 +Y 侧"]
    titles.append("折回去重 · 采样区" if state["shifts"] else "全图 UV · 去重占位")
    top = 552
    h = top+max(1, len(groups))*41+118
    marks = []
    for i in range(len(data["f"])):
        if ids[i] < 0:
            marks.append("#b4c6db" if state["weights"].get(int(state["isl"][i]), 1) > 1 else "#50647b")
        else:
            marks.append(COLORS[ids[i] % len(COLORS)])
    with path.open("x", encoding="utf-8", newline="\n") as out:
        def line(t):
            out.write(t+"\n")
        def text(x, y, s, size=16, color="#eef5ff"):
            line(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{escape(str(s))}</text>')
        line(f'<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="{h}" viewBox="0 0 1320 {h}" '
             'font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">')
        line('<rect width="100%" height="100%" rx="16" fill="#0f1828"/>')
        title = "需返修 · 禁止制图" if summary["blockers"] else (
            "仅离线试排 · 不可批准" if summary["status"] == "simulation_only" else "待用户审核 · 未制图")
        text(24, 36, title+"　/　"+spec["atlas"][:35], 23, "#71e4c9")
        text(24, 66, f'{summary["triangles"]:,} 三角面　·　{summary["original_islands"]} 个物理岛　·　'
             f'{summary["unique_islands"]} 个占位　·　{summary["size"]} 下去重覆盖 '
             f'{summary["levels"][0]["coverage"]:.2%}　·　几何投影为索引，遮挡按面中心近似')
        for c, s in enumerate(titles):
            text(c*432+27, 104, s)
            line(f'<rect x="{c*432+24}" y="119" width="408" height="408" fill="#19273a"/>')
        for c, v in enumerate(((x0, y0, .38), (-x0, -y0, .38))):
            view = np.array(v)/np.linalg.norm(v)
            right = np.cross([0., 0., 1.], view)
            right /= np.linalg.norm(right)
            xyz = data["v"] @ np.array([right, np.cross(right, view), view]).T
            xy = xyz[:, :2]
            xy = (xy-(xy.min(0)+xy.max(0))*.5)*(378/np.ptp(xy, axis=0).max())+[228+c*432,323]
            for i in np.argsort(xyz[data["f"], 2].mean(1), kind="stable"):
                line(polygon(xy[data["f"][i]], marks[i]))
        for i in np.flatnonzero(state["roots"] == state["isl"]):
            points = state["uv"][i] * [408., -408.] + [888.,527.]
            line(polygon(points, marks[i]))
        for j, g in enumerate(groups):
            y = top+j*41
            line(f'<rect x="26" y="{y-12}" width="17" height="17" rx="4" fill="{COLORS[j%len(COLORS)]}"/>')
            def brief(name):
                return name.removeprefix(g["name"]+"_") or name
            text(54, y+2, f'{j+1:02d}　'+g["name"][:22]+'　·　母件 '+brief(g["members"][0])[:22]+'　·　跟随 '+
                 '、'.join(map(brief, g["members"][1:]))[:31], 15)
        if not groups:
            text(24, top, "无已声明叠放。所有独立成员共同核对占区。")
        nearest = summary.get("nearest")
        gap = f'{nearest["px"]:.2f} px' if nearest else "单一占位"
        levels = "　".join(f'{z["size"]} 档 {z["missed_triangles"]} 面' for z in summary["levels"])
        text(24, h-89, f'最近岛距 {gap}　·　边距 {summary["margin_px"]:.2f} px　·　漏采　{levels}', 16, "#fec276")
        text(24, h-55, "灰蓝为其他部位，浅蓝为独立加权区。组色按编号循环。未确认的部件、朝向、主视面和留边请指出。", 15)
        text(24, h-25, "来源摘要　"+data["meta"]["source_sha256"][:16]+"　完整分组与验收数据见同目录清单。", 13, "#9fb7d1")
        line("</svg>")
