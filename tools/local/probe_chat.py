"""Local helper: one chat round-trip through Code-Amadeus's configured Main Chat provider."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from config import settings  # noqa: E402  (loads .env)
from llm import client as _c  # noqa: E402
from llm.client import remote_llm_messages_query  # noqa: E402
if len(sys.argv) > 1:
    _c.configure(llm_provider=sys.argv[1]); settings.LLM_PROVIDER = sys.argv[1]
print("provider:", settings.LLM_PROVIDER, "| local:", settings.LOCAL_LLM_TYPE, settings.LOCAL_LLM_MODEL,
      "| openai:", settings.OPENAI_BASE_URL, settings.OPENAI_MODEL_NAME)
msgs = [{"role": "system", "content": "You are Makise Kurisu. Reply in one or two short sentences."},
        {"role": "user", "content": "Hey Christina, what are you working on today?"}]
t = time.time(); first = []
out = remote_llm_messages_query(msgs, temperature=0.7, max_tokens=200, timeout=60, json_output=False,
                                on_text=lambda d: first or first.append(time.time() - t))
print(f"first text {first[0] if first else -1:.2f}s, total {time.time()-t:.2f}s")
sys.stdout.buffer.write(("reply: " + out + "\n").encode("utf-8"))
