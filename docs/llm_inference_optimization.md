# LLM Inference Optimization & KV-Cache Quantization

- **Document ID:** DOC-002
- **Category:** Infrastructure & Performance
- **Last Updated:** 2026-10-28
- **Author:** Inference Platform Group

## 1. Memory Bottlenecks in Multi-Turn Agents

Stateful research agents build up long prompt prefixes across multi-turn sessions (`thread_id` checkpoints storing earlier questions, tool outputs, and answers). At 16k-64k context lengths, GPU memory (HBM) usage is dominated by the Key-Value (KV) cache rather than model weights.

Without KV-cache compression or prefix caching, concurrent multi-turn threads run out of GPU memory well before compute saturates.

## 2. PagedAttention & Prefix Caching Results

Enabling PagedAttention and automatic prefix caching on LangGraph multi-turn workloads improved both latency and throughput:

- **Time-to-First-Token (TTFT) on Turn 2+ Follow-Ups:** Dropped by **58%** (from 640 ms to 268 ms at 16k context) because shared conversation blocks stay cached across `planner` and `responder` calls.
- **Batch Throughput:** Grew **2.4x** at 32 concurrent sessions by cutting KV memory fragmentation from 38% down to under 3.5%.

## 3. KV-Cache Quantization Trade-Offs (FP16 vs. FP8 vs. INT4)

We measured how KV-cache quantization affects citation accuracy and tool-call JSON validity:

- **FP16 Baseline:** 100% baseline tool-call schema validity; 1.0x KV memory footprint.
- **FP8 E4M3 KV-Cache:** **49% HBM reduction**, **1.7x higher max concurrency**, and minimal quality change (-0.2% citation accuracy, 99.8% valid JSON tool arguments). Recommended default for research agents.
- **INT4 Group-Wise KV-Cache:** **73% HBM reduction**, but caused a **3.8% drop** in exact URL and document ID recall past 32k context unless outlier channels stayed in FP16.

## 4. Speculative Decoding in Agent Nodes

Speculative decoding with a small draft model sped up token generation by **1.9x** in the `responder` node (which writes 300-700 tokens of text and citations), with a smaller **1.2x** gain in `planner` where outputs are short tool-call payloads.
