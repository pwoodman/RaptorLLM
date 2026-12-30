"""Exercise an isolated native model server. Usage: python scripts/verify_chat_limits.py PORT MODEL_ID"""
import json
import sys
import urllib.error
import urllib.request


def verify(port, model):
    base = f"http://127.0.0.1:{int(port)}/v1/"

    def request(path, payload=None):
        data = json.dumps(payload).encode() if payload else None
        req = urllib.request.Request(base + path, data, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=240) as response:
            return json.load(response)

    initial = next(m for m in request("raptor/status")["models"] if m["id"] == model)
    if initial["engine"] != "native-vulkan":
        raise ValueError("This check needs a native model")
    try:
        request("raptor/context", {"model": model, "context": 4096})
        for effort in ("high", "off"):
            body = {
                "model": model,
                "messages": [{"role": "user","content": "What is 2 + 3? Reply with one digit."}],
                "max_tokens": 64, "temperature": 0, "protect_context": True,
                "reasoning_effort": effort,
                "chat_template_kwargs": {"enable_thinking": effort != "off"},
            }
            if effort != "off":
                body["reasoning_max_tokens"] = 8
            before = request("raptor/chat/estimate", body)
            print(model, effort, "estimated", before, flush=True)
            result = request("chat/completions", body)
            after = request("raptor/chat/estimate", body)
            usage = result["usage"]
            message = result["choices"][0]["message"]
            print(
                "loaded", after["context"], "usage", usage,
                "reasoning chars", len(message.get("reasoning_content") or ""),
                "answer chars", len(message.get("content") or ""), flush=True,
            )
            assert after["loaded"] and after["context"] <= 4096
            assert usage["prompt_tokens"] == before["tokens"] == after["tokens"]
            assert 0 < usage["completion_tokens"] <= 64
            assert message.get("content"), "Missing final answer"
            if effort == "off" and not after["always"]:
                assert not message.get("reasoning_content")
        body["messages"][0]["content"] = " hello" * 5000
        try:
            request("chat/completions", body)
            raise AssertionError("Oversized prompt was accepted")
        except urllib.error.HTTPError as error:
            assert error.code == 400 and "prompt uses" in json.load(error)["error"]["message"]
        changed = request("raptor/context", {"model": model,"context": 8192})
        assert changed["unloaded"]
        assert not request("raptor/status").get("active")
        print("Overflow rejected and active model unloaded on context change", flush=True)
    finally:
        request("raptor/context", {"model": model, "context": initial.get("context_override") or 0})


if __name__ == "__main__":
    verify(*sys.argv[1:])
