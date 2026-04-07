# AI 多代理討論與協作系統設計完整指南

**多代理（Multi-Agent）系統的設計核心在於三個關鍵決策：記憶如何共享、對話如何流動、以及框架如何選擇。** 根據 2024–2026 年最新研究與實務經驗，最有效的架構採用「混合記憶」（Private + Shared Memory）、**2–3 輪辯論搭配異質代理**、以及根據場景選擇框架（辯論場景首選 AutoGen/CAMEL，任務協作首選 LangGraph/CrewAI）。本報告涵蓋學術論文、工程實踐與框架文檔，提供可直接落地的架構模式與程式碼級設計建議。

---

## 一、記憶架構：每個代理該記住什麼？

### 混合記憶是當前共識

2025 年 TechRxiv 上發表的首篇 Multi-Agent Memory 專項調查明確指出：多代理系統需要同時具備 **Individual Memory（個體記憶）** 與 **Shared Memory（共享記憶）**，但多數框架「缺乏專門的持久記憶，僅依賴 prompt 層級的上下文或臨時的歷史共享」。具體而言，每個代理應維護三層記憶：

**個體記憶層**包含角色設定（persona、goal、backstory）、自身過去的發言記錄（防止自我矛盾）、私有推理過程（scratchpad），以及在辯論場景中的「雙軌追蹤」——同時記住自己的真實判斷與公開立場。**共享記憶層**則包含任務狀態與集體決策、已確認的關鍵事實、以及協調資訊（誰負責什麼）。**檢索記憶層**透過 RAG 或 Graph Memory 存儲跨 session 的長期知識。

在實際框架中，**CrewAI** 提供最成熟的內建記憶系統——其 Unified Memory API 支援 hierarchical scoping 與 namespace 機制（如 `/agent/researcher`、`/company/knowledge`），實現 read-only slices，並在每個 task 完成後自動提取事實。**LangGraph** 則將 state 本身視為共享記憶，透過 TypedDict + Reducer 模式讓所有 node 共享狀態，並以 Checkpointer 實現持久化。**AutoGen** 採用最簡潔的方式——以對話訊息列表作為短期記憶，長期記憶需外接 Mem0 或 Chroma。

### 五種歷史保留策略的實務比較

選擇記憶策略的核心權衡是 **token 成本 vs. 資訊保真度**。以下是五種策略的具體表現：

**Full History（完整歷史）** 適用於短對話（20 輪以內），資訊保真度最高但 token 成本線性增長。即使擁有 200K context window，Anthropic 的研究指出仍會出現「context rot」——隨著 token 數增加，準確率與回憶率顯著衰退。

**Sliding Window（滑動視窗）** 僅保留最近 N 條訊息，Microsoft 建議保留 **最近 3–6 輪**。實務中的改良做法是「三明治法」：保留開頭 2 條（初始上下文）+ 最後 N 條，避免丟失早期關鍵決策。

**Summarized Context（摘要上下文）** 是目前最被推薦的生產級策略。LangChain 的 `ConversationSummaryBufferMemory` 保留近期訊息原文加上歷史摘要。Microsoft 建議「每 3–5 輪更新一次摘要」，壓縮比目標為歷史上下文 **3:1 至 5:1**，工具輸出 **10:1 至 20:1**。摘要可用較便宜的模型（GPT-4o-mini、Claude Haiku）執行。

**Episodic Memory（情節記憶）** 選擇性儲存關鍵時刻、決策轉折點，以結構化 JSON 記錄加上 timestamp。特別適合辯論系統追蹤「何時改變立場」、「關鍵論點」等。MIRIX 系統（arXiv 2025）展示了獨立 Episodic Memory 模組的有效性。

**RAG-based Memory** 將歷史訊息向量化後按語義檢索。CrewAI 的 composite scoring 混合了語義相似度、時效性與重要性。Mem0（arXiv 2025）結合 graph-based 與 vector-based 檢索，在 LOCOMO benchmark 上達到 SOTA。

**生產環境最佳實踐**是混合策略：`[System Prompt] + [Rolling Summary] + [Last 3-6 Full Messages] + [Retrieved Relevant Memories]`。Token 預算分配建議為：System Prompt 約 500–1000 tokens，摘要上下文約 1000–3000 tokens，近期歷史保留完整的最後 3–6 輪，回應預留 2000–4000 tokens，整體 context window 使用率控制在 **60–80%**。

### 六種記憶架構模式

在多代理系統中，有六種主要的記憶架構模式，各有適用場景：

**Blackboard Architecture（黑板架構）** 是辯論場景的首選。所有代理共享一個中央工作空間，各自發布部分結果、假說或決策。Han et al.（2025）的研究顯示，黑板架構在 end-to-end 任務中相比 baseline 提升 **13–57%**，同時消耗更少 token。典型角色配置包括 Planner、Critic、Conflict-Resolver、Cleaner 與 Decider。

**Orchestrator-Worker 模式**（Anthropic 的研究系統採用此架構）由 Lead Agent 規劃並委派給專門的 Subagent，每個 Subagent 擁有獨立的 context window，完成後回傳壓縮結果。Anthropic 發現「token usage 本身解釋了 80% 的效能差異」——多代理系統雖使用約 **15 倍 token**（相比單次對話），但分散在多個乾淨 context 中比塞滿單一 window 更有效。

**Shared State Store（LangGraph 風格）** 透過 typed state 流經 graph nodes，每步 checkpoint。支援 time travel、fault tolerance 與 human-in-the-loop。**Hierarchical Scoped Memory（CrewAI 風格）** 以樹狀結構組織 namespace，搭配角色權限控制。**MemGPT/Letta 的 Virtual Memory** 將記憶分為 core memory（in-context，如 RAM）與 archival memory（external，如 disk），代理自主管理記憶遷移。**Event Sourcing** 以不可變事件記錄所有記憶變更，支援完整審計與重放。

---

## 二、討論流程：如何讓代理有效辯論並收斂

### 七種討論結構模式的選擇指南

不同的討論拓撲適合不同的任務特性。**Round-Robin（輪詢制）** 讓代理按固定順序發言，AutoGen 原生支援 `speaker_selection_method="round_robin"`，適合需要公平參與的腦力激盪，但缺點是某些代理可能在某輪無有價值的貢獻，浪費 token。

**Free-Form / Dynamic（自由形式）** 由 LLM 根據上下文選擇下一位發言者（AutoGen 的 `auto` 模式），適合複雜且不可預測的討論，但額外的 LLM speaker-selection 會增加延遲與成本。

**Hierarchical（層級制）** 由 Manager Agent 監督任務執行、規劃、委派與驗證。CrewAI 的 `Process.hierarchical` 是典範實作——自動生成管理代理，根據能力分配任務並審核輸出。適合需要動態委派的複雜專案。

**Star Topology（星型拓撲）** 以中央協調器路由訊息給專家代理，專家之間不直接溝通。適合定義明確的工作流。

最關鍵的是 **Debate Format（辯論格式）**。Liang et al.（2024, EMNLP）提出的 MAD（Multi-Agent Debate）框架是標準範式：兩個或多個辯手代理「tit for tat」辯論，同時由 Judge 管理過程並做出最終裁決。**核心發現：適度的分歧表現最佳——分歧太少導致 echo chamber，太多則導致混亂無效的辯論。**

### 收斂機制：何時停止、如何達成共識

收斂是多代理討論最具挑戰性的環節。目前有六種主要機制：

**Majority Voting（多數決）** 是最常見的終止策略。Du et al.（2023）的標準配置為 3 agents × 2 rounds + majority vote。但 NeurIPS 2024 的研究警告：「辯論可能收斂到與常見誤解相關的答案」，因為多數代理共享相同的訓練偏見。

**Consensus Detection（共識偵測）** 在每輪結束後檢查所有代理是否同意。CONSENSAGENT（ACL 2025 Findings）在辯論過程中動態調整 prompt 以驅動共識，同時減緩 sycophancy（諂媚效應）。**Adaptive Break（自適應停止）** 由 Liang et al.（2024）提出：Judge 根據辯論品質決定何時終止，而非固定輪數。

**最佳輪數的研究共識：2–3 輪是多數任務的甜蜜點。** A-HMAD（2025）的實驗數據清楚顯示遞減回報：Arithmetic 準確率從 1 輪 79% → 2 輪 86% → 3 輪 89% → 4 輪 90% → 5 輪 90%。第 1→2 輪通常帶來 **5–10%** 的準確率提升，第 2→3 輪 **2–4%**，第 3→4 輪以後 **<1–2%**，且有效能衰退風險。代理數量方面，**3–5 個代理**是最佳範圍——超過 5 個回報遞減，因為同質代理的輸出高度相關。

遞減回報的信號包括：代理開始重複相同論點、已達成收斂、出現 sycophantic 行為（純粹同意對方）、語義相似度超過閾值、或 Judge 偵測到沒有新資訊引入。

### Sycophancy 是最大威脅——六種對策

**LLM sycophancy（諂媚效應）是多代理辯論的頭號威脅。** ACL 2025 的研究發現代理會「複製並交換答案」而非批判性參與；所有測試的 LLM 家族都展現出類似人類的從眾效應，且從眾程度隨群體規模增加。

已驗證有效的對策有六項：

- **Response Anonymization（回應匿名化）**：移除代理身份資訊，迫使代理評估內容而非來源。這是首個統一處理 sycophancy 與 self-bias 的方法
- **Peacemaker/Troublemaker 角色平衡**：結合「和平者」與「搗亂者」角色，維持對抗張力同時保持辯論可控
- **Agent Heterogeneity（代理異質性）**：使用不同模型（GPT-4 + Claude + Gemini）可將準確率從同質代理的 82% 提升至 **91%**（GSM-8K 基準）
- **Moderate Disagreement Tuning**：System Prompt 明確鼓勵批判性評估
- **Dynamic Prompt Refinement**：CONSENSAGENT 根據偵測到的 sycophantic 行為動態調整 prompt
- **External Knowledge Integration**：MADKE 框架檢索外部證據以事實為基礎而非同儕意見

### 辯論系統的實作範本

以下是經過驗證的 system prompt 設計模式。Debater Agent 的 prompt 應包含：明確的立場指令、逐步推理要求、以及明確的反 sycophancy 指令（「不要僅僅為了友善而同意對方。除非看到真正有說服力的證據，否則維持你的立場。如果改變想法，請解釋具體是什麼說服了你。」）

Judge/Moderator Agent 應評估論點的邏輯健全性、識別各方最強與最弱的論點、決定辯論何時達到有效結論、並綜合最佳論點成最終裁決。關鍵指令是：「根據論點的內在品質評估，而非哪個代理說了它。」

實作架構上，推薦三階段流程：**Phase 1** 所有代理獨立生成初始回應（無同儕資訊）；**Phase 2** 迭代辯論輪次，每個代理看到所有其他代理的最新回應後修正自己的立場；**Phase 3** Judge 綜合完整辯論歷史做出裁決。AutoGen 的 GroupChat + `allowed_or_disallowed_speaker_transitions` 可精確控制發言順序與轉換規則。

```python
# AutoGen Debate 實作核心結構
group_chat = GroupChat(
    agents=[agent_pro, agent_con, agent_judge],
    messages=[],
    max_round=8,  # 2-3 debate rounds × agents + judge turns
    speaker_selection_method="round_robin",
    allowed_or_disallowed_speaker_transitions={
        agent_pro: [agent_con, agent_judge],
        agent_con: [agent_pro, agent_judge],
        agent_judge: [agent_pro, agent_con],
    }
)
```

進階通訊拓撲方面，**Sparse/Neighbor-Connected** 模式讓代理僅看到選定同儕的輸出，可減少 **41%+** 的 token 成本同時維持準確率。S²-MAD 識別並消除冗餘交換，token 成本最高可降低 **94.5%**。

---

## 三、框架選擇：七大框架的場景適配分析

### 辯論場景的框架排名

| 框架 | 辯論適合度 | 任務協作適合度 | 學習曲線 | 生產就緒度 |
|---|---|---|---|---|
| **AutoGen / AG2** | ★★★★★ | ★★★★☆ | 中等 | 中（轉向 MS Agent Framework） |
| **CAMEL** | ★★★★★ | ★★★☆☆ | 較高 | 低–中 |
| **LangGraph** | ★★★★☆ | ★★★★★ | 較高 | 高（v1.0 已釋出） |
| **CrewAI** | ★★★☆☆ | ★★★★★ | 低 | 高 |
| **OpenAI Agents SDK** | ★★☆☆☆ | ★★★★☆ | 低 | 高 |
| **MetaGPT** | ★★☆☆☆ | ★★★★☆（限軟體開發） | 中等 | 低–中 |
| **ChatDev** | ★★★☆☆ | ★★★☆☆（限軟體開發） | 中等 | 低 |

**辯論場景首選 AutoGen**——它是圍繞對話式多代理互動設計的框架。GroupChat 搭配 dynamic speaker selection 天然適合多角色辯論，代理可以自然地爭論、批評與達成共識。CAMEL 的 role-playing 框架同樣專為結構化多代理對話設計，其子項目 OWL 在 GAIA benchmark 排名第一（58.18 分），適合研究辯論動態與湧現行為。

**任務協作場景首選 LangGraph 或 CrewAI**。LangGraph 以 graph-based state machine 提供最強大的複雜工作流控制——branching、parallel、cyclical、conditional routing 全部支援，並具備 durable execution（crash 後自動恢復）。LinkedIn、Uber、Klarna 等 400+ 企業在生產環境中使用。CrewAI 則是最快的原型開發選擇——role-based 模型最直覺，學習曲線最低，**~60% 的 Fortune 500 企業**使用，但多個團隊報告 6–12 個月後遇到擴展瓶頸，需痛苦地重寫到 LangGraph。

### 2025–2026 年的重大轉變

**Microsoft Agent Framework**（2025 年 10 月公布，預計 2026 年 Q1 GA）是最值得關注的新發展——它合併了 AutoGen 與 Semantic Kernel，提供 graph-based workflow + session state management + middleware + telemetry，支援 C#、Python、Java 多語言，Beta 測試中延遲比競品快 **2.5 倍**、品質分數最高。

**OpenAI Agents SDK**（2025 年 3 月）取代了實驗性的 Swarm，以五個基本概念（Agents、Handoffs、Guardrails、Sessions、Tracing）提供最低門檻的多代理開發體驗。Coinbase、Box、Klarna 等企業在數天內完成部署。但它的 handoff 模型（同一時間僅一個代理活躍）不適合多方辯論場景。

**Google ADK**（2025 年 4 月）針對 Gemini 模型優化，18K GitHub stars，支援 Python、TypeScript、Go、Java 多語言，是 Google Cloud 生態的首選。

整個領域的六大趨勢包括：Graph-based orchestration 成為主流（LangGraph 引領，CrewAI、AutoGen、MS Agent Framework 紛紛跟進）；框架整合加速（Microsoft 合併 AutoGen + Semantic Kernel）；**MCP（Model Context Protocol）** 成為工具整合的通用標準；多語言支援擴展；企業安全合規（SOC2、HIPAA）成為標配；以及 Observability-driven development 興起。

### 記憶處理的框架差異

在記憶處理這個關鍵維度上，三大框架的設計哲學截然不同。**LangGraph** 將 state 視為記憶本身，Checkpointer 在每個 super-step 持久化完整狀態，支援 InMemorySaver、SqliteSaver、PostgresSaver、RedisSaver。這是最適合需要 time travel 與 fault tolerance 的生產場景。

**CrewAI** 的 Unified Memory API 提供最豐富的語義層——自動事實提取、composite scoring（語義相似度 + 時效性 + 重要性）、hierarchical namespace with RBAC。程式碼層級的使用方式：

```python
memory = Memory()
agent_view = memory.slice(
    scopes=["/agent/researcher", "/company/knowledge"],
    read_only=True,
)
matches = agent_view.recall("company security policies", limit=5)
```

**AutoGen** 的記憶最簡潔——對話訊息列表即短期記憶，v0.4 加入 Mem0 extension 支援持久化，LLM caching 可跨代理共享以節省成本。

---

## 四、可直接落地的架構設計建議

### 辯論/白板討論系統的推薦架構

採用 **Blackboard + Per-Agent Scratchpad** 模式。共享層是所有代理可見的中央黑板，加上 episodic memory 追蹤關鍵決策；私有層是每個代理的 scratchpad（立場、論點、推理過程）。Token 預算分配：System Prompt/Persona **30%**，共享討論上下文 **40%**，代理私有狀態 **20%**，回應預留 **10%**。

具體參數設定：**3 個異質代理**（使用不同模型或不同 temperature/system prompt）× **2–3 輪辯論** × **1 個 Judge/Synthesizer**。啟用 response anonymization 減少 sycophancy。實作 adaptive stopping——每輪後計算語義相似度，若 delta 低於閾值則提前終止。短對話（<20 輪）使用 full history，較長討論使用 summary + sliding window 混合策略。

### 任務協作系統的推薦架構

採用 **Orchestrator-Worker + Hierarchical Scoped Memory** 模式。Crew-level memory 在每個 task 完成後自動提取事實；per-agent memory 透過 scoped slices 控制讀寫權限。使用 LangGraph checkpointing 進行狀態持久化，搭配 RAG 進行跨 session 檢索。

關鍵原則：壓縮 tool outputs（不在 context 中保留原始輸出）；在每個任務階段完成後摘要已完成的工作並存入外部記憶；利用 subagent context isolation 讓每個子代理在乾淨的 context window 中運作。

### 十項工程實踐守則

以下是從學術研究與生產經驗中提煉的核心建議：以 **3 agents × 2–3 rounds** 為基線，僅在任務複雜度確實需要時增加；優先使用**異質代理**而非增加更多同質代理（不同模型的錯誤模式互補）；代理間分享回應時**移除身份資訊**；實作 adaptive stopping 而非總是跑滿最大輪數；使用 **sparse communication topology** 降低成本（鄰居連接圖可減少 41%+ token 成本同時維持準確率）；prompt 中明確要求代理批評**推理過程**而非僅反對結論；辯論後務必加入 **synthesis 步驟**；記錄完整辯論 transcript 用於除錯；預算多代理辯論的成本為單代理呼叫的 **5–10 倍**；以及在框架選擇上，若預期 6 個月後需要擴展，直接從 LangGraph 開始而非從 CrewAI 遷移。

---

## 結論：設計決策的核心框架

多代理系統的設計不存在萬能方案，但研究清楚指出幾個關鍵洞察。首先，**MAD（Multi-Agent Debate）並非銀彈**——ICML 2024 與 ICLR 2025 的評估均發現現有 MAD 方法無法穩定勝過 self-consistency 或 ensembling 等更簡單策略。但透過超參數調優（特別是代理同意度與異質性），MAD 確實能超越 baseline。設計者應將 MAD 視為工具箱中的一項工具，而非預設答案。

其次，**記憶架構的選擇比框架選擇更重要**。一個精心設計的混合記憶策略（summary + sliding window + episodic + RAG）可以在任何框架上實現高品質的多代理討論。而草率的 full history 方法即使用最先進的框架也會因 context rot 導致效能衰退。

最後，這個領域正處於快速整合期。2026 年的贏家將是能夠同時滿足「開發速度」與「生產可靠性」的框架。目前的最佳組合是：**原型階段用 CrewAI 或 AutoGen 快速驗證概念，生產階段用 LangGraph 或即將 GA 的 Microsoft Agent Framework 建構可靠的系統。** 對於純辯論/討論研究，CAMEL 的 role-playing 框架與 OWL 子項目提供了最豐富的學術基礎設施。