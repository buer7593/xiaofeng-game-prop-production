"""旧入口已停用。仅保留明确的迁移提示，任何参数都不会发起请求。"""
import sys


def main():
    print("此入口已停用。请通过 Tripo Studio MCP 使用个人积分，建模和扣分前先确认。"
          "离线检查请使用 scripts/studio_plan.py。", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
