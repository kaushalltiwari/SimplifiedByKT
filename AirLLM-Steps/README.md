# Run a model on your laptop with AirLLM

AirLLM is free and open source. Official link: **https://github.com/lyogavin/airllm**

📄 Prefer a PDF? [Open the steps as a PDF](AirLLM-Setup-Steps.pdf)

## Before you start

- A Windows or Linux computer with an **NVIDIA graphics card**. 4 GB of graphics memory is enough for this model, by the developer's figures.
- **35 GB of free space**. An SSD makes it faster.
- Good internet: the first model is a **15 GB download**.

> [!NOTE]
> **It is slow.** Even a short answer can take minutes. AirLLM's official guide doesn't cover Windows, so you may hit errors there.

## Steps

### 1. Install Python

Download it from [python.org/downloads](https://www.python.org/downloads/). Pick a version from 3.11 to 3.14. On Windows, if the installer shows "Add python.exe to PATH", tick it.

### 2. Open the terminal

On Windows, press the Windows key, type `cmd` and press Enter. Paste the commands below there, one at a time. On Linux, type `python3` where you see `python`.

### 3. Install PyTorch for your graphics card

Open [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/). Choose **Stable**, your system, **Pip**, **Python** and a **CUDA** version (not CPU). Copy the command it shows and run it.

Then check that it can see your card:

```
python -c "import torch; print(torch.cuda.is_available())"
```

It should print `True`. If it prints `False`, see [If something goes wrong](#if-something-goes-wrong).

### 4. Install AirLLM

```
pip install airllm
```

### 5. Make the file test.py

Open Notepad, paste this code and save it in your Downloads folder as `test.py`. In the Save window, set "Save as type" to **All files**.

```python
from airllm import AutoModel
from transformers import TextStreamer

model = AutoModel.from_pretrained("Qwen/Qwen2.5-7B-Instruct")

question = "What is the capital of India?"

messages = [{"role": "user", "content": question}]

inputs = model.tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True,
    return_tensors="pt", return_dict=True).to(model.device)

streamer = TextStreamer(
    model.tokenizer, skip_prompt=True, skip_special_tokens=True)

model.generate(
    **inputs, max_new_tokens=64, use_cache=True, streamer=streamer)
```

This code is based on [AirLLM's official guide](https://github.com/lyogavin/airllm#chat-models-and-streaming-output).

### 6. Run it

```
cd Downloads
python test.py
```

The first run takes long: it downloads the model, then cuts it into parts. After that, the answer appears a little at a time.

### 7. Ask your own question

Change the text inside the quotes after `question =`, save the file and run it again. For longer answers, raise `max_new_tokens`. It will take longer too.

## Want to try Llama 70B, the model in the video?

Get the small model working first. Then:

1. Free up about **300 GB**.
2. Make a free account on Hugging Face, ask for access on the [Llama 3.3 70B page](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct) and wait for approval.
3. Create a "Read" token in your [Hugging Face token settings](https://huggingface.co/settings/tokens). Keep it private, like a password.
4. In `test.py`, replace the `model =` line with this:

```python
model = AutoModel.from_pretrained(
    "meta-llama/Llama-3.3-70B-Instruct", hf_token="YOUR_TOKEN")
```

## If something goes wrong

| What you see | What to do |
|---|---|
| "python" or "pip" is not recognized | Close the terminal and open it again. If it still fails, reinstall Python with "Add python.exe to PATH" ticked. You can also use `python -m pip` in place of `pip`. |
| Step 3 prints `False` | Run `pip uninstall torch`, then repeat step 3 and choose CUDA, not CPU. Update your NVIDIA driver too. |
| "Not enough space" or "MetadataIncompleteBuffer" | The disk is probably full. Free up space, delete the half-finished model (see below) and run it again. |
| "401" or "gated" | That model needs approval and a token. The Qwen model in step 5 doesn't. |
| Any other error | Search for it on [AirLLM's issues page](https://github.com/lyogavin/airllm/issues). |

## Getting your space back

Models are saved in the `.cache\huggingface\hub` folder inside your user folder. To remove one, delete its folder, whose name starts with `models--`.

## Stay safe

AirLLM has no coin or token. Anyone selling one is not from AirLLM. It is free, so never pay for it.

---

Made by **@simplifiedbykt**. We are not connected with AirLLM.
