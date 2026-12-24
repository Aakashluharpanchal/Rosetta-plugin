# Rosetta plugin

**Can a small expert model be plugged into a bigger model the way a USB device
plugs into a computer, so that what the expert knows becomes available inside
the big model, without retraining either of them?**

Today, AI tools plug into a model through text: the model reads what a tool
returns, the way MCP works. This project tests a different kind of plug. A
small expert model talks to a large model's **insides** through a fixed
**socket**. Each expert is trained once to fit the socket. After that, anything
new the expert learns works in the big model as soon as it is plugged in.

The name comes from the Rosetta Stone. The socket is fitted on a shared text
that both models read (the "Rosetta text"), so it acts as a translator between
two models that have never seen each other.

**Interactive explainer:** [Following one fact through the plug](https://aakashluharpanchal.github.io/Rosetta-plugin/explainer/)
follows one invented fact from the expert, through the speaker and the
socket, until Qwen says the answer.

## The result in one table

The test is a strict plugin test, run on brand-new "worlds" of 100 invented
characters (400 questions each). The expert first learns those characters'
facts the ordinary way, with no Qwen and no socket. Then it is plugged in and
Qwen is asked straight away. Each final world is made fresh and scored once.

| Final world | Socket | Plain Qwen | **Qwen with the plug** | Said freely (no choices) |
|---|---|---|---|---|
| 100 | B | 4.7 % | **99.0 %** | 97.3 % |
| 101 | A | 5.5 % | **99.8 %** | 87.3 % |
| 102 | B | 5.2 % | **99.0 %** | 98.8 % |
| 103 | A | 4.5 % | **99.3 %** | 88.2 % |
| 104 | B (second seed) | 6.8 % | **99.8 %** | 99.5 % |
| 105 | A (second seed) | 4.7 % | **99.8 %** | 92.3 % |

Every control stayed low, at 10.8 % or less:
- the expert before it learned the facts;
- the expert hearing another character's name;
- scrambled sockets.

The target set at the start was 93 %. All numbers are in
[results/logs/night.log](results/logs/night.log) and
[results/json/](results/json/).

## How it works

```mermaid
flowchart LR
    E["Expert<br/>17M-parameter story model,<br/>trained from scratch"] --> S["Speaker<br/>one learned code<br/>per expert word"]
    S --> K["Socket<br/>fixed adapter, fitted once<br/>on the Rosetta text"]
    K --> Q["Qwen3.5-0.8B<br/>layer 23 of 24<br/>never changed"]
    Q --> A["Answer"]
```

- **The expert** is a small Llama-style model (about 17 M parameters) trained
  from random numbers on TinyStories, then taught made-up facts about invented
  characters, such as each one's pet, food, colour and home.
- **The main model** is Qwen3.5-0.8B. It is frozen for the whole project.
- **The socket** is an adapter fitted on the Rosetta text. Socket A was fitted
  on the text alone; socket B is a practised adapter. The socket is frozen too.
- **The speaker** is the piece that made it work: a table with one row per
  expert word, trained once on 120 practice characters (about 10 minutes). The
  socket reads the expert's state plus the speaker's code for the word the
  expert is about to say.

## The test rules

These rules were set before the runs:

1. Every test uses a brand-new world of characters with names never used
   before. Tuning worlds (seeds 50–99) may be used to choose settings; a final
   world (seed 100 and up) is scored once.
2. It must behave like a real plugin: one-time training fits the expert to the
   socket. After that, new knowledge is learned the ordinary way and must work
   as soon as it is plugged in.
3. Every result is compared with controls that should fail. A run passes only
   if the real plug beats each of them by a clear margin (95 % ranges are in
   the log).

## How it got there (13–18 December 2026)

| Step | Script | What happened |
|---|---|---|
| A story model from scratch | `prepare.py`, `train.py` | An 8,192-token tokenizer and a 17.3M-parameter model trained on 536 million tokens of TinyStories |
| Plug through translators | `plug.py` | First plug of a skill from the story model into Qwen, with controls |
| Rosetta adapter | `rosetta.py` | Unseen characters: 97.5 % with a practised adapter, 33.5 % fitted on Rosetta text alone, plain Qwen 5 %. A second expert through the same adapter: 93.1 % |
| Harder swap | `swap2.py` | An expert grown from a different random start fell to chance (6.2 %) through the unchanged adapter; a fresh Rosetta fit gave 35.0 %, a bridge 37.9 %. **One adapter does not fit every expert** |
| Fixed socket | `socket_fit.py` | The user's idea: keep the socket fixed and change the expert to fit it. Fitting on text alone gave only 10–16 %; with questions in the loop, 59.5 % and 63.0 % |
| The speaker | `socket_night.py` | A learned code per expert word. **Final worlds 100–105: 99.0–99.8 %** (table above) |
| Answer words never practised | `socket_night.py` | 2.6 % with a question-only speaker; 93.2 % once the speaker had also read stories (world 108) |

## What it cannot do yet

- **New kinds of question are harder.** With four question types never used in
  practice (toy, drink, job, instrument), the plug reached 52.5 % (final world
  109) against 8.7 % for plain Qwen. A "knowledge gap" speaker raised this to
  84.0 % on tuning world 62 (93.5 % with a stronger push) and kept 94.0 % on
  familiar kinds. It has not been scored on a fresh final world yet.
- **The plug costs some of Qwen's ordinary skill.** Qwen's error on ordinary
  text was 2.15 plain against 2.69 with socket B plugged in, 3.52 with the
  story-trained speaker and 5.54 with socket A.
- **Text is still a strong rival.** In a side check on 19 December (not in
  these logs), simply handing Qwen the expert's answer as one line of text
  scored 98.8 %. The speaker carries the word the expert is about to say, so
  today the plug carries nothing that text could not. Beating text is the next
  goal: carrying what is hard to say in words.
- **It needs the model's insides.** It works only with open models run
  locally, never with a cloud model behind an API.
- **Most results come from one seed;** two of the six final worlds used a second seed.

## Where it is going

The plan is to try it as one kind of offline model behind the **AI model
block** of [Robot Process Studio](https://github.com/Aakashluharpanchal/robot-process-studio).
There it would run beside a plain text hand-over, in shadow, for the assistant
that advises the operator, never to judge a part or steer a robot.

## Run it

You need Linux, Python 3.14 and an NVIDIA GPU (the results were measured on a
laptop RTX 3050). The data and Qwen take about 4 GB to download.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
./get_data.sh                 # TinyStories, Dolly 15k, Qwen3.5-0.8B
.venv/bin/python prepare.py   # tokenizer + data/train.bin
.venv/bin/python train.py --minutes 60   # the story model in out/tiny (run again with --resume)
./run_rosetta.sh teach fit practice test
./run_swap2.sh
./run_socket.sh targets fit test
./run_night.sh "teach3 B" "practise3 B" "newtest B seed=50"   # the plugin test; see socket_night.py
```

Each script explains its own commands at the top. Logs go to `out/*.log`.

| File | What it is |
|---|---|
| `prepare.py`, `train.py`, `sample.py` | Tokenizer, the story model, and letting it write |
| `plug.py` | First plug experiment; shared helpers and the path to Qwen (`QWEN_DIR`) |
| `rosetta.py` | Rosetta adapter: teach, fit, practise, test, swap |
| `swap2.py` | Expert from a different random start through the same adapter |
| `socket_fit.py` | Fixed socket: change the expert, never the adapter |
| `socket_night.py` | The plugin test: speakers, new worlds, diagnosis |
| `results/logs/`, `results/json/` | Every run's log and scores, as measured |
| `explainer/index.html` | The interactive explainer page |

## Credits and licence

Code: Apache 2.0 ([LICENSE](LICENSE)), by Aakash Luharpanchal.
Data and models are downloaded by `get_data.sh` and not stored here:
- [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (CDLA-Sharing-1.0)
- [databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (CC BY-SA 3.0)
- [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) (Apache 2.0)

---

<sub><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Aakashluharpanchal/Aakashluharpanchal/main/brand/mark-dark.png"><img src="https://raw.githubusercontent.com/Aakashluharpanchal/Aakashluharpanchal/main/brand/mark-light.png" width="14" alt=""></picture> <b>Aakash Luharpanchal</b> · robotics engineer · maker of <a href="https://github.com/Aakashluharpanchal/robot-process-studio">Robot Process Studio</a> · <a href="https://aakashluharpanchal.github.io">aakashluharpanchal.github.io</a></sub>
