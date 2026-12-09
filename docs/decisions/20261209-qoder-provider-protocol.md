---
status: pending
date: 2026-12-09
---

# Qoder 流式协议与容错

| # | 决策点 | 选项 | 默认 | 推翻成本 | 检查 |
| --- | --- | --- | --- | --- | --- |
| D1 | EOF 时如何判定回复完整 | 仅接受 DONE / 接受 DONE 或明确 finish | 接受 DONE 或明确 finish，EOF 时读取完整的尾行 | 中 | test:src/__tests__/stream.test.ts::flushes a fragmented EOF finish frame |
| D2 | 哪些响应允许 provider 本地重发 | 只重发明确拒绝 / 也重发读超时或断流 | 只重发无模型输出的临时 429、5xx 和已有 Qoder 可恢复拒绝 | 高 | test:src/__tests__/model-busy-retry.test.ts::does not locally replay a transient SSE rejection |
| D3 | 长时间流式请求如何限时 | 整个请求绝对截止 / 响应头及读取空闲超时 | 保留持续有数据的长生成，分别限制等响应头和等下一块数据 | 中 | test:src/__tests__/stream.test.ts::cancels an idle reader and removes abort listeners |
| D4 | 错误事件保留哪些上游信息 | 保留过滤后的原文 / 输出固定诊断和结构化值 | 输出 HTTP 状态、已知错误语义及重试等待时间 | 中 | test:src/__tests__/stream.test.ts::keeps raw upstream diagnostics out of HTTP errors and SSE debug logs |
