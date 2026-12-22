#!/usr/bin/env python3
"""Tripo API v3 adapter. Dry-run by default and never prints the API key."""
from __future__ import annotations
import argparse, json, os, sys, time, urllib.error, urllib.request
from pathlib import Path

DEFAULT_BASE = "https://openapi.tripo3d.ai/v3"

def request_json(method, url, token, payload=None):
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=body, method=method, headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Tripo HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:1000]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Tripo network error: {exc.reason}") from exc

def main():
    parser = argparse.ArgumentParser(description="Tripo API v3 官方调用适配器")
    parser.add_argument("--mode", choices=("text-to-model", "image-to-model"), required=True)
    parser.add_argument("--prompt")
    parser.add_argument("--input", help="Tripo file token 或已授权 URL，不是本地路径")
    parser.add_argument("--model", default="v3.1-20260211")
    parser.add_argument("--base-url", default=os.getenv("TRIPO_API_BASE", DEFAULT_BASE))
    parser.add_argument("--poll-seconds", type=int, default=10)
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    parser.add_argument("--output", type=Path, default=Path("tripo-chain.stage.json"))
    parser.add_argument("--execute", action="store_true", help="明确允许提交作业并产生额度消耗")
    args = parser.parse_args()
    if args.mode == "text-to-model":
        if not args.prompt: parser.error("text-to-model 需要 --prompt")
        endpoint, payload = "/generation/text-to-model", {"prompt": args.prompt, "model": args.model}
    else:
        if not args.input: parser.error("image-to-model 需要 --input")
        endpoint, payload = "/generation/image-to-model", {"input": args.input, "model": args.model}
    result = {"service":"Tripo API v3", "mode":args.mode, "model":args.model, "endpoint":endpoint, "payload":payload, "dry_run":not args.execute, "status":"external_required" if not args.execute else "pending"}
    if not args.execute:
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"status":result["status"],"report":str(args.output)})); return 3
    token = os.getenv("TRIPO_API_KEY")
    if not token:
        result.update(status="blocked", error="缺少 TRIPO_API_KEY，未提交外部请求")
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"status":"blocked","report":str(args.output)})); return 2
    try:
        created=request_json("POST", args.base_url.rstrip("/")+endpoint, token, payload); data=created.get("data",created); task_id=data.get("task_id")
        if not task_id: raise RuntimeError("Tripo 响应没有 task_id")
        result["task_id"]=task_id; deadline=time.monotonic()+args.timeout_seconds
        while True:
            data=request_json("GET", args.base_url.rstrip("/")+"/tasks/"+task_id, token).get("data",{})
            status=data.get("status","unknown"); result.update(last_status=status, progress=data.get("progress"))
            if status=="success": result.update(status="submitted_success", output=data.get("output",{})); break
            if status in {"failed","cancelled","banned","expired"}: result.update(status="blocked", error=data.get("error_message") or data.get("message") or status); break
            if time.monotonic()>=deadline: result["status"]="timeout"; break
            time.sleep(max(1,args.poll_seconds))
    except (RuntimeError, ValueError) as exc: result.update(status="blocked", error=str(exc))
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status":result["status"],"task_id":result.get("task_id"),"report":str(args.output)}))
    return 0 if result["status"]=="submitted_success" else 1

if __name__ == "__main__": raise SystemExit(main())
