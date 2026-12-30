"""Step 1: rewrite a prompt with Qwen3 4-bit in llama.cpp, then wrap it exactly as iris-360 does. Usage: python -m qmundus.rewrite PROMPT SEED OUTDIR"""
import json, math, socket, subprocess, sys, time, urllib.request as u
from pathlib import Path

from qmundus.models import environment, model, program, tokenizer

prompt, seed, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
with socket.socket() as s:
    s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
start = time.time()
server = subprocess.Popen([program("llama-server"), "-m", model("Qwen3-8B-UD-Q4_K_XL.gguf"), "-ngl", "99",
                           "-c", "8192", "-np", "1", "-fa", "on", "--host", "127.0.0.1", "--port", str(port)],
                          stdout=open(out / "llama.log", "w"), stderr=subprocess.STDOUT, env=environment())
try:
    from iris360.recipe import NO_PEOPLE, REFERENCE_ONLY, TEMPLATE
    from iris360.text.enhancer import DEFAULT_ENHANCER as C, Enhancer
    from iris360.text.prompt import compose
    from transformers.models.qwen2.tokenization_qwen2 import Qwen2Tokenizer
    tok = Qwen2Tokenizer.from_pretrained(tokenizer())
    chat = lambda m: tok(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False))["input_ids"]
    while True:
        try:
            if u.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200: break
        except OSError:
            if server.poll() is not None or time.time() - start > 120: sys.exit("llama-server did not start: see llama.log")
            time.sleep(0.1)
    print(f"loaded in {time.time() - start:.1f} s", flush=True)
    ids = chat([{"role": "system", "content": C.system_prompt}, {"role": "user", "content": Enhancer.request(prompt, 0)}])
    body = {"prompt": ids, "seed": seed, "temperature": C.temperature, "top_p": C.top_p, "top_k": C.top_k, "min_p": 0,
            "n_predict": C.max_new_tokens, "samplers": ["temperature", "top_k", "top_p"]}
    t = time.time()
    answer = json.load(u.urlopen(u.Request(f"http://127.0.0.1:{port}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=300))
    print(f"wrote {answer['timings']['predicted_n']} tokens in {time.time() - t:.1f} s", flush=True)
finally:
    server.terminate(); server.wait(20)
text = answer["content"].strip() or prompt
final = compose(text, template=TEMPLATE, reference_only=REFERENCE_ONLY, references=False, raw=False, sentence=NO_PEOPLE,
                count=lambda x: len(chat([{"role": "user", "content": x}])), limit=512)
if final.trimmed: print(f"note: {final.trimmed} words dropped to fit the text encoder")
(out / "prompt_rewritten.txt").write_text(text)
(out / "prompt_sent.txt").write_text(final.text)
# noise levels iris-360 fast was distilled at: 8 nodes of a 50-step schedule, flow shift 3.0
m = math.exp(3.0)
(out / "sigmas.txt").write_text(",".join(f"{m / (m + 1 / (1 - i / 50) - 1):.6f}" for i in (0, 6, 12, 19, 28, 37, 44, 48)) + ",0")
