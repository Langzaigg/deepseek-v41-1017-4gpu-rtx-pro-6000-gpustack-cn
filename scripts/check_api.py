"""用 Python 3.9+ 运行。仅发送合成的推理请求，不调用管理接口，不实际执行工具。
输入 GPUStack 的 OpenAI API 根地址（以 /v1 结尾），模型名，以及模型调用密钥。
可分别指定 1017 和 1214 的服务名运行。检查结果只代表本次样本。
"""
import getpass
import json
import secrets
import sys
import urllib.error
import urllib.parse
import urllib.request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def run(call):
    failures = 0
    def report(name, ok, detail):
        nonlocal failures
        failures += int(not ok)
        print(f"[{'通过' if ok else '请复核'}] {name}  {detail}")

    for size in (0, 150, 2000):
        target = secrets.token_hex(4).upper()
        pad = " ".join(str(i) for i in range(size))
        prompt = f"核验码为 {target}。{pad} 请只输出核验码原文。"
        msg, count = call([{"role": "user", "content": prompt}])
        output = (msg.get("content") or "").strip()
        enough = not size or (isinstance(count, int) and count > 64)
        report(f"核验码，输入 {count} tokens", output == target and enough,
               f"预期 {target}，收到 {output[:90]!r}")

    msg, _ = call([{"role": "system", "content": "You are a helpful assistant."},
                   {"role": "user", "content": 'Reply only with {"ok":true}'}])
    raw = msg.get("content") or ""
    try:
        obj = json.loads(raw)
        ok = isinstance(obj, dict) and list(obj) == ["ok"] and obj["ok"] is True
    except ValueError:
        ok = False
    report("短请求 JSON", ok, repr(raw[:100]))

    tool = {"type": "function", "function": {
        "name": "get_count", "description": "查询指定仓库的库存数量，每次只接受一个仓库。",
        "parameters": {"type": "object", "properties": {
            "warehouse": {"type": "string", "enum": ["A", "B"]}},
            "required": ["warehouse"]}}}
    history = [{"role": "user", "content": "请在同一轮并行调用两次 get_count，分别查 A、B 仓库存。拿到两个结果后，只回复总数的阿拉伯数字。"}]
    msg, _ = call(history, tools=[tool])
    calls = msg.get("tool_calls") or []
    try:
        names = [json.loads(t["function"]["arguments"])["warehouse"] for t in calls]
        ok = (sorted(names) == ["A", "B"] and len(set(t["id"] for t in calls)) == 2
              and all(t["id"] and t["function"]["name"] == "get_count" for t in calls))
    except (ValueError, TypeError, KeyError):
        ok = False
    report("并行工具调用", ok, f"收到 {len(calls)} 个调用")
    if ok:
        history.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
        for name, t in zip(names, calls):
            history.append({"role": "tool", "tool_call_id": t["id"],
                            "content": json.dumps({"count": 24 if name == "A" else 17})})
        msg, _ = call(history, tools=[tool])
        output = (msg.get("content") or "").strip()
        report("两条模拟结果回填", output == "41", f"预期 41，收到 {output[:90]!r}")
    return int(failures > 0)


def main():
    base = input("GPUStack API 地址（例如 https://域名/v1） ").strip().rstrip("/")
    url = urllib.parse.urlsplit(base)
    if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
            or url.query or url.fragment or not url.path.endswith("/v1")):
        raise SystemExit("请使用以 /v1 结尾的服务地址，地址中不含密钥或参数。")
    model = input("模型名（回车使用 deepseek-v4.1-flash-1214） ").strip() or "deepseek-v4.1-flash-1214"
    if url.scheme == "http":
        print("HTTP 为明文传输，请仅在可信内网使用。")
    key = getpass.getpass("模型调用 API Key（隐藏输入） ").strip()
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    def call(messages, **extra):
        data = dict(model=model, messages=messages, temperature=0, max_tokens=384,
                    stream=False, chat_template_kwargs={"thinking": False}, **extra)
        req = urllib.request.Request(base + "/chat/completions", data=json.dumps(data).encode(),
                                     headers={"Content-Type": "application/json"})
        if key:
            req.add_unredirected_header("Authorization", "Bearer " + key)
        with client.open(req, timeout=180) as response:
            body = json.load(response)
        return body["choices"][0]["message"], (body.get("usage") or {}).get("prompt_tokens")
    return run(call)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(__doc__)
        sys.exit(0)
    try:
        sys.exit(main())
    except urllib.error.HTTPError as error:
        sys.exit(f"HTTP {error.code}，请检查 /v1 地址、模型名、权限、实例状态和请求兼容性。")
    except (OSError, ValueError, TypeError, KeyError, IndexError, EOFError) as error:
        sys.exit(f"连接或响应解析异常（{type(error).__name__}），请核对服务日志。")
