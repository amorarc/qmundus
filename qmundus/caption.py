"""Describe the surfaces (not the objects) of pictures with Qwen3.5-2B 4-bit in llama.cpp. Usage: python -m qmundus.caption OUTPUT.json PICTURE..."""
import base64, json, socket, subprocess, sys, time, urllib.request as u
from pathlib import Path

from qmundus.models import environment, model, program

ASK = ("Describe only the surfaces of this room, not the objects. Answer in exactly this form, with material and colour, 3 to 6 words each: "
       "Floor: ... Walls: ... Ceiling: ... Light: ...")
with socket.socket() as s:
    s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
start, texts = time.time(), []
server = subprocess.Popen([program("llama-server"), "-m", model("Qwen3.5-2B-UD-Q4_K_XL.gguf"), "--mmproj", model("mmproj-F16.gguf"),
                           "-ngl", "99", "-c", "4096", "-np", "1", "-fa", "on", "--host", "127.0.0.1", "--port", str(port)], env=environment())
try:
    while True:
        try:
            if u.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200: break
        except OSError:
            if server.poll() is not None or time.time() - start > 60: sys.exit("llama-server did not start")
            time.sleep(0.05)
    for f in sys.argv[2:]:
        picture = "data:image/png;base64," + base64.b64encode(Path(f).read_bytes()).decode()
        body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": picture}}, {"type": "text", "text": ASK}]}],
                "max_tokens": 80, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
        r = json.load(u.urlopen(u.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=60))["choices"][0]
        text = " ".join(r["message"]["content"].split())
        texts.append(text if r["finish_reason"] == "stop" and text.startswith("Floor:") else "")  # an answer that went astray is not used
        print(Path(f).name, text, flush=True)
finally:
    server.terminate(); server.wait(20)
Path(sys.argv[1]).write_text(json.dumps(texts))
