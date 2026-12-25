"""Read-only asset audit for the Blender background runner."""
from pathlib import Path
import runpy
from blender_backend.job import TaskDefinition


def register():
    return TaskDefinition("asset_review","装配与镜头复核","按需检查源网格、邻件与镜头变化、曲面与四边面、装配、子帧运动、有效套接长度与传动相位",run)


def run(context,params):
    tool=Path(__file__).resolve().parents[2]/"asset_review.py"
    return runpy.run_path(str(tool))["run"](context,params)
