<div align="center">

<img width="100%" alt="ATR: Agentic Tool Reasoning" src="https://capsule-render.vercel.app/api?type=waving&color=0:1b2a8f,100:ff8a3d&height=220&section=header&text=ATR%3A%20Agentic%20Tool%20Reasoning&fontSize=48&fontColor=ffffff&animation=fadeIn&fontAlignY=36&desc=Teaching%20a%201.7B%20model%20to%20search%20before%20it%20answers&descSize=17&descAlignY=58"/>

<img alt="Search one hop at a time / Qwen3-1.7B + LoRA / Scored by running the tool calls" src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=20&pause=900&color=ff8a3d&center=true&vCenter=true&width=700&lines=Search+one+hop+at+a+time;Qwen3-1.7B+%2B+LoRA;Scored+by+running+the+tool+calls"/>

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white) ![Qwen3](https://img.shields.io/badge/Qwen3-6236FF?style=for-the-badge&logo=alibabacloud&logoColor=white) ![LoRA SFT](https://img.shields.io/badge/LoRA%20SFT-0F766E?style=for-the-badge&logo=huggingface&logoColor=white)

### [🚀 Open the live demo](https://toolcall-showcase.vercel.app)

<a href="https://toolcall-showcase.vercel.app"><img width="92%" alt="Screenshot of the ATR: Agentic Tool Reasoning web demo" src="docs/showcase/hero.jpg"/></a>

</div>

---

## ✨ What it does

A pipeline that fine-tunes a small language model to answer multi-hop questions using a single BM25 search tool, with every answer checked by execution.

| | Feature | Detail |
|:-:|---|---|
| 🔗 | **Multi-hop** | Each search depends on what the last one found |
| 🙅 | **Knows when to stop** | Abstains when the passages do not hold the answer |
| 🧪 | **Executable scoring** | An oracle agent checks the harness itself |

## 🧭 How it works

```mermaid
flowchart LR
  Q[Question] --> M[Small model]
  M -->|search query| S[BM25 over passages]
  S -->|result| M
  M --> A[Answer or abstain]
  A --> V[Executable verifier]
```

## 📊 Fine-tuned model on 100 held-out synthetic tasks: 69% overall

| Task type | Tasks | Success |
|---|:-:|---|
| Unanswerable | 20 | `████████████████████` 100% |
| No search needed | 30 | `███████████████████░` 96.7% |
| 2-hop | 15 | `███████████████████░` 93.3% |
| 4-hop | 17 | `██████░░░░░░░░░░░░░░` 29.4% |
| 3-hop | 18 | `█░░░░░░░░░░░░░░░░░░░` 5.6% |

> Scope: these tasks follow the training distribution. On the organisers' 54 public examples, used only as a probe, this checkpoint scored 0%.

📄 [Full evaluation report](ATR_SFT_Evaluation_Report.pdf)

## ⚡ Run it

```bash
git clone https://github.com/rohithsuresh21/ToolCall.git
cd ToolCall
python -m atr.cli eval --dev --n-per-type 6 --backend oracle   # no GPU; should print 100%
```

## 🔍 Good to know

- The weak spot is chaining three or more searches.
- Training used 390 examples.

📚 The earlier, longer notes are in [docs/README_original.md](docs/README_original.md).

---

<div align="center">

Built by **Team Cynaptics_02**: [Rohith M S](https://github.com/rohithsuresh21) and [Santosh C](https://github.com/SantoshChez03) · IIT Indore

<img width="100%" alt="" src="https://capsule-render.vercel.app/api?type=waving&color=0:ff8a3d,100:1b2a8f&height=100&section=footer"/>

</div>
