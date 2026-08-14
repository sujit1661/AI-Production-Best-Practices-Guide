# AI Production Best Practices Guide
### From Development → Deployment → Monitoring (AI / GenAI / RAG / Agentic AI)

> A single reference file to go from "I built a model/app" to "I can run this in production like a professional."
> Written in simple language, with a Q&A section at the end for interview and self-check prep.

---

## How This File Is Organized

1. [Core AI/ML Engineering Basics](#1-core-aiml-engineering-basics)
2. [GenAI (LLM Applications) Best Practices](#2-genai-llm-applications-best-practices)
3. [RAG (Retrieval-Augmented Generation) Best Practices](#3-rag-retrieval-augmented-generation-best-practices)
4. [Agentic AI Best Practices](#4-agentic-ai-best-practices)
5. [Monitoring, Observability & Tracing (All Domains)](#5-monitoring-observability--tracing-all-domains)
6. [Deployment & MLOps/LLMOps Checklist](#6-deployment--mlopsllmops-checklist)
7. [Security & Cost Best Practices](#7-security--cost-best-practices)
8. [Q&A — Fresher Interview & Self-Check Prep](#8-qa--fresher-interview--self-check-prep)
9. [One-Page Cheat Sheet](#9-one-page-cheat-sheet)

---

## 1. Core AI/ML Engineering Basics

These apply to **any** AI system — classic ML, GenAI, RAG, or agents.

### 1.1 Development Stage

| Practice | Why it matters | Simple explanation |
|---|---|---|
| Version control everything (code, data, prompts, configs) | Reproducibility | Use Git for code. Use DVC or simple S3/versioned buckets for datasets and model weights. |
| Environment reproducibility | "Works on my machine" kills production | Use `requirements.txt` / `pyproject.toml` + Docker so the exact same environment runs everywhere. |
| Config-driven code, not hardcoded values | Flexibility across environments | Keep API keys, model names, thresholds in `.env` or config files, never hardcoded in scripts. |
| Modular code structure | Easier testing & debugging | Separate layers: data ingestion → processing → model/inference → API → UI. Don't put everything in one file. |
| Unit + integration tests | Prevent silent breakages | Test data pipelines, prompt outputs (structure, not just content), and API contracts. |
| Logging from day 1 | Debug faster later | Use structured logging (JSON logs) instead of plain `print()` statements. |

### 1.2 Data Practices
.
- **Data validation**: Check schema, types, missing values before training/inference (tools: Great Expectations, Pandera).
- **Data versioning**: Know exactly which data version produced which model/output.
- **PII handling**: Mask or remove personal data before storing logs or training data.
- **Train/test/validation split discipline**: Never let test data leak into training.

### 1.3 Model Development

- Start with a **baseline** (simple model or prompt) before jumping to complex solutions.
- Track experiments (tool: MLflow, Weights & Biases) — record hyperparameters, metrics, dataset version, and code commit hash together.
- Evaluate on **held-out data**, never on training data.
- Document known failure modes before deployment — no model is perfect; write down what it's bad at.

> 🔢 **Real-world example:** Let's say you build an AI tool that screens resumes for an HR team. This month it works great. Next month, HR gives you a "cleaned" version of the candidate data, and suddenly the tool starts rejecting good candidates. Without versioning, you have no way to know *why* — was it your code? A new model? Or just this new data? Now imagine you had saved a label like "this month's results = data-v3 + model-v2 + code-v1". You can instantly go back and check each piece separately, and if needed, just switch back to last month's working version in minutes instead of days of confused debugging.

---

## 2. GenAI (LLM Applications) Best Practices

GenAI = applications built using LLMs (chatbots, summarizers, content generators, code assistants, etc.)

### 2.1 Prompt Engineering (Development)

- **Be explicit**: Give the model role, task, format, and constraints clearly. Vague prompts = vague outputs.
- **Use structured output formats**: Ask for JSON/XML when the output feeds into code, and validate it with a schema (Pydantic).
- **Few-shot examples**: Show 2-3 examples of desired input/output format for consistency.
- **System prompt vs user prompt separation**: Keep instructions (system) separate from user data (user message) to reduce prompt injection risk.
- **Version your prompts**: Treat prompts like code — store them in files, track changes in Git, don't edit in production directly.
- **Temperature and top_p tuning**: Lower temperature (0–0.3) for factual/deterministic tasks, higher (0.7+) for creative tasks.

> 🔢 **Real-world example:** Say you have a customer-support chatbot with **10,000 people using it every day**, and each person sends around 3 messages. That's about 30,000 requests to the LLM per day. Now imagine your prompt isn't fully reliable — maybe just 5 times out of 100, the LLM replies in plain sentences instead of the neat JSON format your app expects. That sounds small, but 5% of 30,000 is **1,500 broken replies every single day**. Your app would keep crashing or showing errors for those users, and your error logs would be flooded, making it hard to spot real bugs. This is why simply testing your prompt "a few times and it looked fine" is not enough once real users are involved — you need to check the output format every single time, automatically, before it reaches the user.

### 2.2 Model Selection

| Consideration | Simple explanation |
|---|---|
| Latency need | Real-time chat needs smaller/faster models; batch reports can use bigger, slower models. |
| Cost | Bigger models cost more per token — don't use GPT-4-class models for tasks a smaller model handles fine. |
| Context window | Match model's context length to how much text/history you actually need to pass. |
| Fine-tune vs prompt vs RAG | Fine-tune only when prompting + RAG can't fix the behavior — fine-tuning is expensive and slow to iterate on. |

> 🔢 **Real-world example:** Big, powerful LLMs cost more per word (token) than smaller ones. Let's say a big model costs about $3 for every 1 million tokens, and a smaller, faster model costs only about $0.15 for the same 1 million tokens — that's 20 times cheaper. Now say your app with **10,000 users** handles 30,000 requests a day, and each request involves about 500 tokens of text. That adds up to roughly 15 million tokens a day. If you use the expensive big model for *every single request* — even simple ones like "what are your business hours?" — you'd spend around $45 a day, which is about ₹3,700. But if you send simple questions to the cheap small model, and only send genuinely complex questions to the big model, your daily cost could drop to $10-15. Over a month, that's a difference of roughly $900-1,000 (₹75,000+) — money saved just by picking the right-sized tool for each job.

### 2.3 Handling LLM Unpredictability

- **Output validation**: Always validate LLM output (JSON schema check, length check, banned word check) before using it downstream.
- **Retries with fallback**: If output fails validation, retry with a stricter prompt or fall back to a smaller deterministic rule.
- **Guardrails**: Use input/output moderation (toxicity, PII, prompt injection detection) before and after the LLM call.
- **Hallucination mitigation**: Ground answers in retrieved facts (RAG) or ask the model to say "I don't know" when unsure — instruct this explicitly in the prompt.

> 🔢 **Real-world example:** Imagine a tool that summarizes legal documents, used by 10,000 people. Even if it's really good and gets things right 99% of the time, that still leaves 1% wrong — which is **100 people every day** getting a summary that's incorrect or made-up (hallucinated). If you have no way to catch this, those 100 people just walk away with wrong information about a legal document, and some might even act on it, which could cause real problems for them. But if you build in a safety net — like telling the model "if you're not sure, just say you don't know" and automatically retrying when something looks off — you can catch most of those 100 bad answers before the user ever sees them, instead of silently letting mistakes slip through.

### 2.4 Deployment for GenAI Apps

- **Streaming responses**: For chat UIs, stream tokens instead of waiting for the full response — improves perceived speed.
- **Caching**: Cache repeated prompts/responses (semantic caching) to cut cost and latency.
- **Rate limiting & queueing**: Protect your backend and the LLM provider's API from overload.
- **Timeouts & circuit breakers**: LLM APIs can hang — always set request timeouts and fallback behavior.
- **Multi-provider fallback**: If using OpenAI/Anthropic/etc., have a backup provider or model in case of outage.

> 🔢 **Real-world example:** With **10,000 users** hitting your chatbot during peak hours (say, 500 concurrent requests at 6-9 PM), an LLM provider outage of even 10 minutes means potentially 500+ failed conversations if you have no fallback. A simple fallback (switch to a backup model/provider, or show "we're experiencing high load, please retry") turns a full outage into a minor degraded experience.

### 2.5 Evaluation for GenAI

- **Golden dataset**: Maintain a fixed set of test prompts with expected outputs/criteria — run this before every deployment.
- **LLM-as-judge**: Use another LLM call to score outputs (helpfulness, correctness, tone) at scale, but validate this against human judgment periodically.
- **Human-in-the-loop review**: For high-stakes use cases, sample outputs for human review regularly.

---

## 3. RAG (Retrieval-Augmented Generation) Best Practices

RAG = combining a retrieval system (search over your documents) with an LLM so answers are grounded in real data.

### 3.1 Data Ingestion & Chunking

- **Chunking strategy matters a lot**: Too small = loses context; too big = irrelevant noise in each chunk. Common starting point: 300–800 tokens per chunk with slight overlap (10-15%).
- **Preserve structure**: Keep headings, tables, and metadata (source, page number, date) attached to each chunk — needed for citations and filtering.
- **Clean the data**: Remove headers/footers, boilerplate, duplicate content before embedding.
- **Update strategy**: Decide how you'll re-index when source documents change (full re-index vs incremental updates).

> 🔢 **Real-world example:** Say your RAG system indexes a **500-page company policy handbook**. At ~500 tokens/chunk, that's roughly 400-600 chunks. If chunk size is too big (2,000 tokens), a query about "leave policy" might retrieve a chunk that also contains unrelated "expense policy" text, confusing the LLM. If it's too small (100 tokens), you might split a single policy rule across 3 chunks and retrieve only part of it — giving an incomplete or wrong answer to an employee asking about their leave balance.

### 3.2 Embeddings & Vector Store

| Practice | Explanation |
|---|---|
| Choose the right embedding model | Match embedding model to your domain (general text vs code vs legal/medical) and language. |
| Normalize and version embeddings | If you switch embedding models, you must re-embed everything — old and new embeddings aren't comparable. |
| Pick the right vector DB | pgvector, Pinecone, Qdrant, Weaviate, Milvus — choose based on scale, hosting preference, and metadata filtering needs. |
| Use metadata filters | Combine vector search with filters (date, department, doc type) to narrow results before/after similarity search. |

> 🔢 **Real-world example:** If your RAG app supports **10,000 users** across 5 departments (HR, Finance, Legal, Engineering, Sales) sharing one knowledge base, without metadata filters a Sales user's question could retrieve confidential Finance documents just because they're semantically similar. Adding a `department` metadata filter ensures a Sales query only searches Sales-tagged chunks — this is both a relevance fix and a security requirement.

### 3.3 Retrieval Quality

- **Hybrid search**: Combine keyword search (BM25) with vector search — pure vector search misses exact term matches (IDs, codes, names).
- **Reranking**: Use a reranker model (like Cohere rerank or a cross-encoder) after initial retrieval to reorder results by true relevance — big quality boost for low cost.
- **Top-k tuning**: Don't just retrieve top-1; retrieve top 5–10 candidates, rerank, then pass the best 3–5 to the LLM.
- **Query rewriting**: Rewrite vague user queries into better search queries before retrieval (especially for multi-turn chat).

> 🔢 **Real-world example:** Without reranking, a vector search over 50,000 support-ticket chunks might return the "correct" chunk at position #7 out of top-10 — meaning if you only pass the top-3 to the LLM, the actual answer never even reaches the model. Adding a reranker after retrieving top-10 and reordering by true relevance often pushes the correct chunk to position #1-2, directly improving answer accuracy without touching the LLM at all.

### 3.4 Generation with Retrieved Context

- **Cite sources**: Always instruct the LLM to reference which chunk/document it used — builds trust and helps debugging.
- **Context window budgeting**: Don't stuff too many chunks into the prompt — leaves less room for reasoning and increases cost/latency.
- **Handle "no relevant context found"**: Explicitly instruct the model to say it doesn't have enough information rather than guessing.

### 3.5 RAG Evaluation

- **Retrieval metrics**: Precision@k, Recall@k — are the right chunks even being retrieved?
- **Generation metrics**: Faithfulness (is the answer grounded in retrieved context?), answer relevance, context relevance.
- **Tools**: RAGAS, TruLens, or custom LLM-as-judge evaluation pipelines.
- **Test with real user queries**, not just synthetic ones — user phrasing is messier than you expect.

> 🔢 **Real-world example:** If your RAG chatbot serves **10,000 users/month** and you only spot-check 10 random answers before launch, you might miss that 1 in 20 answers (500 users' worth) contains a subtle factual error. Running a golden dataset of 100-200 real questions through faithfulness scoring before every deployment catches these systematically instead of relying on luck.

### 3.6 RAG Deployment & Monitoring

- **Index freshness monitoring**: Alert if the index hasn't been updated when it should have been.
- **Latency budget**: Track retrieval latency and generation latency separately — helps pinpoint bottlenecks.
- **Fallback for empty retrieval**: Have a clear behavior (say "not found" or broaden search) when nothing relevant is retrieved.

---

## 4. Agentic AI Best Practices

Agentic AI = systems where the LLM makes decisions, calls tools/APIs, and takes multi-step actions autonomously (or semi-autonomously).

### 4.1 Design Principles

- **Start with the smallest possible agent**: Don't build a complex multi-agent system if a single LLM call with tools solves it.
- **Clear tool definitions**: Each tool should have a clear name, description, and strict input schema — the LLM picks tools based on these descriptions, so vague descriptions cause wrong tool calls.
- **Bounded autonomy**: Define what the agent is allowed to do without human approval, and what needs confirmation (e.g., read actions = automatic, write/delete/send actions = confirm first).
- **Plan-then-execute vs ReAct**: Decide if the agent should plan all steps upfront (more predictable) or reason-act-observe in a loop (more flexible but less predictable). Simpler tasks → ReAct; complex multi-step tasks → planning first.

> 🔢 **Real-world example:** Picture a travel-booking agent used by **10,000 users/month**, each triggering an average of 4 tool calls (search flights → check price → check seat → book). That's ~40,000 tool calls/month. If each tool description is even slightly vague (e.g., "search_flights" without clear parameter docs), the LLM might call it with wrong date formats 2-3% of the time — that's 800-1,200 failed bookings a month, each needing manual investigation.

### 4.2 Tool Use & Function Calling

- **Validate tool inputs** before execution — the LLM can hallucinate wrong parameters.
- **Validate tool outputs** before feeding back to the LLM — malformed tool responses confuse the next reasoning step.
- **Idempotent tools where possible**: If an agent retries a failed action, make sure it doesn't duplicate side effects (e.g., double-sending an email).
- **Timeouts per tool call**: One slow/hanging tool shouldn't freeze the whole agent loop.

### 4.3 Memory & State

- **Short-term memory**: Conversation history within a session — manage context window size (summarize old turns if too long).
- **Long-term memory**: Persistent facts across sessions — store in a database, retrieve only what's relevant (don't dump everything into every prompt).
- **State management**: Track what step the agent is on, especially for long-running multi-step workflows — use a state machine or workflow engine (e.g., LangGraph) rather than ad-hoc loops.

### 4.4 Safety & Control

- **Max iteration limits**: Always cap how many loops/steps an agent can take — prevents infinite loops and runaway costs.
- **Human-in-the-loop checkpoints**: For high-risk actions (payments, deletions, external emails), require human approval.
- **Sandboxing**: If the agent executes code or shell commands, run it in an isolated sandbox, never directly on production systems.
- **Audit trail**: Log every decision, tool call, and output the agent makes — critical for debugging and accountability.

> 🔢 **Real-world example:** Without a max-iteration limit, imagine an agent stuck in a retry loop trying to parse a malformed API response. In a **10,000-user** system, if even 0.5% of sessions hit this bug, that's 50 sessions/day looping — potentially thousands of wasted LLM calls and a real cost spike (and a very unhappy set of users staring at a spinner). Capping loops at, say, 8 steps and failing gracefully after that turns a silent cost/availability problem into a visible, fixable error.

### 4.5 Multi-Agent Systems (if used)

- Only go multi-agent when a single agent genuinely can't handle the task complexity (e.g., needs specialized roles like "researcher" + "writer" + "reviewer").
- Define clear communication protocol between agents (structured messages, not free text where possible).
- Watch for **agent loops** where two agents keep talking without converging — set max turns.

### 4.6 Agentic Evaluation

- **Task success rate**: Did the agent actually complete the intended task end-to-end?
- **Step efficiency**: How many steps/tool calls did it take vs the minimum needed?
- **Cost per task**: Agentic workflows can call the LLM many times — track token cost per completed task, not just per call.

---

## 5. Monitoring, Observability & Tracing (All Domains)

This is what separates a "demo" from a "production system."

### 5.1 The Three Pillars

| Pillar | What it answers | Example tools |
|---|---|---|
| **Logging** | What happened? | Structured JSON logs, ELK stack, CloudWatch |
| **Metrics** | How is the system performing (numbers over time)? | Prometheus + Grafana, Datadog |
| **Tracing** | What was the exact path a single request took? | OpenTelemetry, LangSmith, Langfuse, Arize Phoenix |

### 5.2 What to Monitor in AI Systems Specifically

- **Latency**: End-to-end response time, plus breakdown per stage (retrieval time, LLM time, tool-call time).
- **Token usage & cost**: Per request and aggregated per day/user — LLM costs can spiral silently.
- **Error rates**: API failures, timeout rates, validation failures (malformed JSON output, etc.).
- **Model output quality drift**: Sample and score outputs over time — quality can degrade if upstream data or prompts change.
- **Retrieval quality (for RAG)**: Are retrieved chunks still relevant over time as the knowledge base grows/changes?
- **Tool call success rate (for agents)**: How often do tool calls fail or return unexpected results?
- **Data drift / input drift**: Are the kinds of user queries changing over time in ways your system wasn't built for?

> 🔢 **Real-world example:** For a **10k-user** app doing 30,000 requests/day, if average latency looks fine at 1.2 seconds but you're not tracking p95, you might not notice that 1,500 requests/day (5%) are taking 8+ seconds — those are the users most likely to churn or complain, and average latency alone hides them completely.

### 5.3 Tracing — Why It's Critical for LLM Apps

A single user request in a RAG or agentic system might involve: query rewrite → embedding → vector search → rerank → LLM call → tool call → LLM call again → response. If something goes wrong, you need to see **each step**, not just the final output.

- Use a tracing tool (**LangSmith**, **Langfuse**, **Arize Phoenix**, or OpenTelemetry-based custom tracing) to capture every step with inputs, outputs, latency, and token cost per step.
- Tag traces with metadata: user ID (anonymized), session ID, environment (dev/staging/prod), model version, prompt version.
- Keep traces for a sample of production traffic (not 100% if volume is huge — cost/storage) but always keep traces for **errors and flagged outputs**.

> 🔢 **Real-world example:** If a **10k-user** RAG app suddenly gets more complaints about wrong answers, tracing lets you check: was it the retrieval step (wrong chunks found) or the generation step (right chunks, but LLM ignored them)? Without step-by-step tracing, you're stuck guessing between a retrieval bug and a prompt bug — with tracing, you can see the exact retrieved chunks and exact LLM output for the failing request in minutes.

### 5.4 Alerting

- Set alerts on: error rate spikes, latency spikes (p95/p99, not just average), cost spikes, and quality score drops (if using automated eval scoring in production).
- Alert fatigue is real — only alert on things that need action, not every minor blip.

### 5.5 Feedback Loops

- Capture user feedback (thumbs up/down, corrections) and route it back to a dataset for future evaluation and fine-tuning.
- Regularly review flagged/low-scoring outputs — this is how you catch prompt regressions and data quality issues early.

---

## 6. Deployment & MLOps/LLMOps Checklist

### 6.1 Environments

- Maintain **dev → staging → production** environments, each with separate configs, API keys, and data.
- Never test new prompts or models directly in production.

### 6.2 CI/CD for AI Systems

- **CI (Continuous Integration)**: On every code/prompt change, run automated tests — unit tests, schema validation tests, and a small golden-dataset evaluation.
- **CD (Continuous Deployment)**: Use blue-green or canary deployments — roll out to a small % of traffic first, watch metrics, then expand.
- **Rollback plan**: Always be able to revert to the previous model/prompt version quickly if metrics degrade.

> 🔢 **Real-world example:** You update a prompt and push it straight to all **10,000 users**. If the new prompt has a subtle bug (say, it now occasionally leaks internal instructions), all 10,000 users are exposed immediately. With a canary rollout — send the new prompt to 5% of traffic (500 users) first, watch error/quality metrics for an hour, then expand — you'd catch the issue after affecting only ~500 users instead of all 10,000, and can roll back instantly.

### 6.3 Infrastructure Patterns

| Pattern | When to use |
|---|---|
| Synchronous API (request/response) | Simple chat, low-latency needs |
| Async + queue (e.g., Celery, SQS) | Long-running tasks, batch generation, agentic workflows |
| Serverless (Lambda, Cloud Functions) | Spiky, unpredictable traffic, cost-sensitive |
| Containerized (Docker + Kubernetes) | Consistent load, need for auto-scaling and control |

### 6.4 Scaling Considerations

- **Horizontal scaling** for API servers; the LLM provider handles model scaling if you're using an API (OpenAI/Anthropic), but self-hosted models need GPU autoscaling strategy.
- **Connection pooling** for vector DBs and traditional DBs to avoid bottlenecks under load.
- **Batching** requests where latency isn't critical (e.g., bulk embedding generation) to cut cost.

### 6.5 Pre-Deployment Checklist

- [ ] Golden dataset evaluation passed
- [ ] Guardrails (input/output moderation) tested
- [ ] Rate limiting and timeouts configured
- [ ] Logging and tracing enabled
- [ ] Rollback plan documented
- [ ] Cost estimate reviewed for expected traffic
- [ ] Secrets/API keys stored securely (not in code)
- [ ] Load testing done for expected peak traffic

---

## 7. Security & Cost Best Practices

### 7.1 Security

- **Prompt injection defense**: Never fully trust user input or retrieved documents — an attacker can hide instructions in them. Keep system instructions separate and use output validation.
- **Least privilege for tools/agents**: Agents should only have access to the specific APIs/data they need, not broad admin access.
- **PII scrubbing**: Mask sensitive data in logs and traces.
- **API key rotation**: Rotate keys regularly, store in a secrets manager (AWS Secrets Manager, HashiCorp Vault), never in `.env` files committed to Git.
- **Output filtering**: Filter harmful, biased, or off-brand content before it reaches the user.

### 7.2 Cost Management

- **Track cost per feature/user**, not just total spend — helps identify which features are expensive relative to their value.
- **Cache aggressively**: Semantic caching, embedding caching, and result caching all cut repeated costs.
- **Right-size the model**: Use the smallest/cheapest model that meets quality bar for each specific task — not every task needs the biggest model.
- **Set budget alerts** with your LLM provider to avoid surprise bills.

> 🔢 **Real-world example:** With semantic caching, if your **10k-user** FAQ chatbot gets many repeated/similar questions ("how do I reset my password?" asked 200 different ways but meaning the same thing), caching the answer for semantically similar queries can cut LLM calls by 30-40%. On 30,000 daily requests at even a modest $0.002/request, that's a savings of roughly $18-24/day — around $550-700/month — just from not re-generating answers to questions you've already answered well.

---

## 8. Q&A — Fresher Interview & Self-Check Prep

### General AI/ML

**Q: What's the difference between monitoring and observability?**
A: Monitoring tells you *that* something is wrong (via dashboards/alerts on known metrics). Observability lets you *investigate why* it's wrong by exploring logs, traces, and metrics together — even for issues you didn't predict in advance.

**Q: Why version prompts and data, not just code?**
A: Because in AI systems, the "logic" isn't only in code — it's also in prompts, model versions, and training data. If any of these change without tracking, you can't reproduce past results or debug regressions.

**Q: What is data drift and why does it matter in production?**
A: Data drift is when the real-world input data starts looking different from what the model/system was built and tested on (new topics, new phrasing, new user behavior). It matters because model/system performance can silently degrade even though nothing in the code changed.

### GenAI

**Q: What is temperature in LLMs and how do you choose it?**
A: Temperature controls randomness in output. Low temperature (0–0.3) gives more consistent, deterministic answers — good for factual/structured tasks. Higher temperature (0.7+) gives more varied/creative answers — good for brainstorming or creative writing.

**Q: How do you reduce hallucinations in an LLM app?**
A: Ground the model in real data (RAG), instruct it explicitly to say "I don't know" when unsure, validate outputs against source data, keep prompts specific and constrained, and use lower temperature for factual tasks.

**Q: What's the difference between fine-tuning and RAG, and when do you use each?**
A: Fine-tuning changes the model's internal weights to learn new behavior/style — good for teaching format, tone, or specialized reasoning patterns. RAG gives the model access to external, up-to-date facts at query time without retraining — good for knowledge-heavy tasks where facts change often. Most production systems try prompting first, then RAG, and only fine-tune if neither is enough.

**Q: Why should system prompts and user input be kept separate?**
A: To reduce prompt injection risk — if user input (or retrieved documents) is blended directly with instructions, a malicious input could override the system's intended behavior.

### RAG

**Q: What is chunking and why does chunk size matter?**
A: Chunking is splitting documents into smaller pieces before embedding them for retrieval. If chunks are too small, they lose surrounding context; if too large, they include irrelevant information and waste context window space, reducing retrieval and answer quality.

**Q: What is reranking and why add it after vector search?**
A: Vector search retrieves candidates based on approximate similarity, which isn't always precisely ranked by true relevance. A reranker (often a cross-encoder model) re-scores the top candidates more accurately, significantly improving the quality of what's passed to the LLM.

**Q: What is hybrid search?**
A: Combining keyword-based search (like BM25) with vector/semantic search. Keyword search is better at exact matches (IDs, names, codes); vector search is better at conceptual/semantic matches. Combining both covers more query types.

**Q: How do you evaluate a RAG system?**
A: Two levels — retrieval quality (are the right chunks being found? measured via precision/recall) and generation quality (is the final answer faithful to the retrieved context and actually relevant to the question? measured via faithfulness and relevance scores, often via an LLM-as-judge or tools like RAGAS).

### Agentic AI

**Q: What is the difference between a chatbot and an agent?**
A: A chatbot typically responds with text based on a prompt. An agent can take actions — call tools/APIs, make decisions about what to do next, and execute multi-step tasks autonomously (or semi-autonomously) to accomplish a goal.

**Q: Why do agentic systems need iteration limits?**
A: Because an agent that reasons in a loop (observe → decide → act) can get stuck reasoning in circles or repeatedly retrying failed actions. Without a max-step limit, this can run forever, waste money, or cause unintended repeated actions.

**Q: What does "human-in-the-loop" mean and when should you use it?**
A: It means requiring human approval before the agent performs high-risk or irreversible actions — like sending emails, making payments, or deleting data. It's used when the cost of a wrong autonomous action is high.

**Q: How do you keep track of what an agent is doing across multiple steps?**
A: Through explicit state management — tracking the current step, decisions made, and tool outputs, often using a workflow/state-machine framework (like LangGraph) instead of ad-hoc loops, plus full audit logging of every decision and action.

### Monitoring/Observability/Tracing

**Q: What should you trace in an LLM application, specifically?**
A: Every step in the request's path — query processing, retrieval, reranking, each LLM call, each tool call — along with inputs, outputs, latency, and token cost for each step, so you can pinpoint exactly where a failure or slowdown happened.

**Q: What's the difference between average latency and p95/p99 latency, and why does it matter?**
A: Average latency can hide bad outlier experiences. p95/p99 latency shows what the slowest 5%/1% of requests experience — which matters because those are the users having a bad experience, and averages can look fine while a meaningful chunk of users are not.

**Q: Why is cost monitoring especially important for GenAI/agentic systems compared to traditional software?**
A: Because every LLM call has a direct, variable cost tied to tokens used, and agentic systems can make many LLM calls per task. Costs can scale unpredictably with usage patterns in a way traditional compute-based systems don't, so it needs active tracking, not just infrastructure cost monitoring.

### Deployment

**Q: What is a canary deployment and why use it for AI systems?**
A: Rolling out a new model/prompt version to a small percentage of real traffic first, monitoring its metrics, and only expanding to 100% if it performs well. It's especially important for AI systems because quality issues (bad outputs, hallucinations) aren't always caught by traditional tests and need real traffic signals.

**Q: Why maintain a "golden dataset" for evaluation?**
A: It's a fixed, curated set of test inputs with known expected outputs/criteria that you run before every deployment to catch regressions — ensuring a new prompt/model version hasn't broken previously working behavior.

**Q: What's the risk of not having a rollback plan for AI deployments?**
A: If a new model/prompt version causes quality degradation, cost spikes, or safety issues in production, without a fast rollback path, the issue keeps affecting real users/costs until a fix is manually deployed — which can take much longer than an instant revert.

---

## 9. One-Page Cheat Sheet

**Dev stage:** Version code + prompts + data → modular code → tests → logging from day 1

**GenAI:** Clear prompts → structured output + validation → guardrails → golden dataset eval → caching + fallback

**RAG:** Smart chunking → hybrid search → rerank → cite sources → faithfulness eval → monitor index freshness

**Agentic:** Small scope first → clear tool schemas → iteration limits → human-in-loop for risky actions → audit logs

**Monitoring:** Logs + Metrics + Traces → track latency (p95/p99), cost, error rate, quality drift → alert only on actionable issues

**Deployment:** dev → staging → prod → canary rollout → rollback plan → pre-deployment checklist before every release

**Security/Cost:** Separate system/user input → least privilege for agents → PII scrubbing → cache aggressively → right-size models

---

*This guide is meant as a living reference — revisit and expand it as you work on real projects. Understanding the "why" behind each practice matters more than memorizing the list.*
