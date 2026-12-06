"""Submit one frozen 32K cold request and retain only SSE timing and counts."""

import argparse
import json
from pathlib import Path
import time
import urllib.request


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,required=True)
    parser.add_argument("--summary",type=Path,required=True)
    args=parser.parse_args()
    with args.inputs.open() as rows:
        prompt=json.loads(next(rows))["question"]
    result={"diagnostic_only":True,"expected_input_tokens":32768,"requested_max_output_tokens":8,
            "headers_ms":None,"first_content_ms":None,"completion_tokens":None,"observed_input_tokens":None,
            "content_event_count":0,"completed":False}
    request=urllib.request.Request(
        "http://127.0.0.1:18518/v1/completions",
        data=json.dumps({"model":"Eco-Tech/DeepSeek-V4.1-Flash-1017-w8a8","prompt":prompt,
                         "temperature":0,"max_tokens":8,"min_tokens":8,"ignore_eos":True,
                         "stream":True,"stream_options":{"include_usage":True}}).encode(),
        headers={"Content-Type":"application/json","X-Request-Id":"task18-serialized-cold32k"},
    )
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    began=time.monotonic_ns()
    def ms():
        return (time.monotonic_ns()-began)/1e6

    try:
        with opener.open(request,timeout=480) as response:
            result["headers_ms"]=ms()
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                body=line[6:].strip()
                if body==b"[DONE]":
                    result["completed"]=True
                    break
                event=json.loads(body)
                for item in event.get("choices") or ():
                    if item.get("text") or (item.get("delta") or {}).get("content"):
                        result["content_event_count"]+=1
                        if result["first_content_ms"] is None:
                            result["first_content_ms"]=ms()
                usage=event.get("usage")
                if usage:
                    result["completion_tokens"]=usage.get("completion_tokens")
                    result["observed_input_tokens"]=usage.get("prompt_tokens")
    except (OSError, ValueError, TimeoutError) as error:
        result["error_type"]=type(error).__name__
    finally:
        result["elapsed_ms"]=ms()
        args.summary.write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result),flush=True)
    if not result["completed"] or result["first_content_ms"] is None:
        raise SystemExit(1)


if __name__=="__main__":
    main()
