import json
import sys
from anthropic import Anthropic
from google import genai
from google.genai import types
from openai import OpenAI

BASE = "http://" + sys.argv[1]
MODEL = "fixture-model"
KEY = "synthetic-test"
PROTOCOLS = ("chat_completions", "messages", "responses", "generate_content")


def run(client, upstream, stream):
    headers = {"X-Fixture-Upstream": upstream}
    params = {"model": MODEL, "stream": stream}
    text = ""
    city = None
    if client == "chat_completions":
        sdk = OpenAI(api_key=KEY, base_url=BASE + "/v1", default_headers=headers, max_retries=0)
        out = sdk.chat.completions.create(messages=[{"role": "user", "content": "Weather?"}], **params)
        if stream:
            args = ""
            for chunk in out:
                for choice in chunk.choices:
                    text += choice.delta.content or ""
                    for call in choice.delta.tool_calls or []:
                        args += call.function.arguments or ""
            city = json.loads(args)["city"]
        else:
            text = out.choices[0].message.content
            city = json.loads(out.choices[0].message.tool_calls[0].function.arguments)["city"]
    elif client == "messages":
        sdk = Anthropic(api_key=KEY, base_url=BASE, default_headers=headers, max_retries=0)
        request = dict(model=MODEL, max_tokens=64, messages=[{"role": "user", "content": "Weather?"}])
        if stream:
            with sdk.messages.stream(**request) as response:
                text = "".join(response.text_stream)
                out = response.get_final_message()
        else:
            out = sdk.messages.create(**request)
            text = "".join(block.text for block in out.content if block.type == "text")
        city = next(block.input["city"] for block in out.content if block.type == "tool_use")
    elif client == "responses":
        sdk = OpenAI(api_key=KEY, base_url=BASE + "/v1", default_headers=headers, max_retries=0)
        if stream:
            with sdk.responses.stream(model=MODEL, input="Weather?") as response:
                text = "".join(event.delta for event in response if event.type == "response.output_text.delta")
                out = response.get_final_response()
        else:
            out = sdk.responses.create(input="Weather?", **params)
            text = out.output_text
        call = next(item for item in out.output if item.type == "function_call")
        city = json.loads(call.arguments)["city"]
        if upstream == "generate_content":
            assert out.status == "completed"
            assert any(item.encrypted_content for item in out.output if item.type == "reasoning")
            history = [{"role": "user", "content": "Weather?"}]
            history.extend(item.model_dump(mode="json", exclude_none=True) for item in out.output)
            history.append({"type": "function_call_output", "call_id": call.call_id, "output": "Sunny"})
            replay = sdk.responses.create(
                model=MODEL, input=history, store=False, include=["reasoning.encrypted_content"]
            )
            assert replay.status == "completed"
    else:
        sdk = genai.Client(api_key=KEY, http_options=types.HttpOptions(base_url=BASE, api_version="v1beta", headers=headers))
        if stream:
            out = sdk.models.generate_content_stream(model=MODEL, contents="Weather?")
        else:
            out = [sdk.models.generate_content(model=MODEL, contents="Weather?")]
        for response in out:
            for choice in response.candidates or []:
                for part in (choice.content.parts if choice.content else []) or []:
                    text += part.text or ""
                    if part.function_call:
                        city = part.function_call.args["city"]
        sdk.close()
    assert text == "Checking.", (client, upstream, stream, text)
    assert city == "Paris", (client, upstream, stream, city)


failures = []
for client in PROTOCOLS:
    for upstream in PROTOCOLS:
        if client != upstream:
            for stream in (False, True):
                try:
                    run(client, upstream, stream)
                    print("PASS", client, upstream, "sse" if stream else "json", flush=True)
                except Exception as ex:
                    failures.append((client, upstream, stream, repr(ex)))
for failure in failures:
    print("FAIL", *failure, flush=True)
if failures:
    sys.exit(1)
