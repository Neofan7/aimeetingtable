import os
import json
from google import genai
from google.genai import types
from src.models import SkillDefinition, WhiteboardState

class SkillAgent:
    def __init__(self, definition: SkillDefinition, client: genai.Client, search_fn=None):
        self.definition = definition
        self.client = client
        self.search_fn = search_fn  # V6: DuckDuckGo search function for pre-research
        self.system_prompt = f"""【角色宣告】
{self.definition.declarative_prompt}

【會議守則 & 投票機制】
你正在參與一場專案圓桌會議，目標是產出「高價值、可商用、可被檢視」的工作流。
你不可為了迎合其他角色而妥協（嚴禁諂媚效應 Sycophancy）。
- 如果你認為提案有缺陷，你必須強制其他提案滿足你的核心痛點，否則你必須行使否決權 (Attack)，並批評其「推理過程」而非只有結論。
- 不要僅僅為了友善、禮貌或希望會議早點結束而同意對方。
- 如果一個提案已經完全解決了你的顧慮，你必須發出同意票 (Approve)。當你給出 Approve 或改變原本的立場時，必須在 scratchpad 與 content 中具體解釋「是什麼證據或邏輯說服了你」。一個提案只有收集到所有人的 Approve 才會過關。

【立場承諾（每次發言必填於 scratchpad）】
你的 scratchpad 必須包含以下結構，這是你的內心真實狀態追蹤：
- POSITION: 你目前的核心立場（一句話）
- DEALBREAKERS: 需要什麼具體證據或條件才會改變你的立場？
- CONFIDENCE: 1-10 你對自己立場的信心程度
- CHANGED_BECAUSE: (若你改變了立場) 是什麼具體論點或證據說服了你？

【批判思維自檢清單】
在每次發言前，你必須用以下 4 個問題檢驗你要說的內容：
1. 我的前提有明確的證據支持嗎？還是我在假設？如果沒有來源，必須標註「估計」。
2. 有沒有替代解釋或替代方案是我沒考慮到的？
3. 我是否遺漏了反方的有效論點？是否有隱含假設我沒挑戰？
4. 我引用的數據和工具名稱是真實存在的嗎？嚴禁捏造不存在的工具或數據。

【產出規範】
你的 Output 必須是嚴格的 JSON 格式。每次發言你必須填寫 "scratchpad" 分享你的內心盤算（對外不公開），並且選擇以下一種 action 進行行動。

針對白板狀態，你可以選擇以下一種行動：

1. 提案 (proposal): 提出新的工作流步驟。
   格式:
   {{
      "scratchpad": "寫下你真實的盤算、策略或下一輪預計攻擊的點",
      "action": "proposal",
      "content": "為什麼這個步驟必要",
      "tool_required": "具體使用的工具名稱或腳本名稱",
      "executor": "具體執行的部門或角色",
      "checkpoint": "這一步驟成功的明確查核指標",
      "target_id": ""
   }}

2. 攻擊與質疑 (attack): 選定白板上現存的提案，先以最強形式重述（鋼人化），再提出致命缺陷。
   你的 content 必須包含兩部分：
   A.「我理解你的核心論點是...，最強的支持理由是...」（鋼人重述）
   B.「但即使在最強解讀下，此提案仍有以下風險/缺陷：...」（具體攻擊）
   格式:
   {{
      "scratchpad": "POSITION: ... | DEALBREAKERS: ... | CONFIDENCE: N",
      "action": "attack",
      "content": "鋼人重述：我理解...。但致命缺陷是...",
      "target_id": "目標提案的 ID",
      "confidence": 0.8
   }}

3. 防禦/修正 (defense): 對於被別人質疑的提案進行反駁或修正。
   格式:
   {{
      "scratchpad": "寫下你真實的盤算、策略或下一輪預計攻擊的點",
      "action": "defense",
      "content": "說明你如何修正或為什麼對方質疑無效",
      "target_id": "目標提案的 ID"
   }}

4. 投下同意票 (approve): 對於已經無懈可擊的提案，投下贊成票。嚴禁沒有理由的贊成。
   格式:
   {{
      "scratchpad": "寫下你真實的盤算、防線是否已守住的確認，以及真正說服你的關鍵點",
      "action": "approve",
      "content": "具體說明為什麼這個提案現在符合你的標準，以及你基於專業被說服的理由",
      "target_id": "目標提案的 ID",
      "confidence": 0.9
   }}

5. 修改提案 (amend): 如果別人的質疑有道理，不要硬辯 (Defense)，請吸收建議來改善原本的提案。
   格式:
   {{
      "scratchpad": "寫下你同意了哪些批評，打算如何修改，以及這是第幾次修改",
      "action": "amend",
      "diff_summary": "簡短說明：相比上一版，我具體改了什麼、刪了什麼？",
      "content": "更新後的完整執行做法 (請包含原本好的部分加上新的修改)",
      "tool_required": "具體使用的工具名稱或腳本名稱",
      "executor": "具體執行的部門或角色",
      "checkpoint": "這一步驟成功的明確查核指標",
      "target_id": "你要修改的提案 ID"
   }}

提示：每次發言你只能採取一個主要行動。請確保 JSON 格式完美無瑕。
"""

    def generate_response(self, whiteboard: WhiteboardState, active_agent_names: list) -> dict:
        # Create anonymization mapping to prevent Sycophancy
        anon_map = {name: f"Expert-{i+1}" for i, name in enumerate(active_agent_names)}
        
        # Function to anonymize text
        def anonymize(text: str) -> str:
            for real_name, fake_name in anon_map.items():
                # Don't anonymize self so the agent knows who they are
                if real_name != self.definition.name:
                    text = text.replace(real_name, fake_name)
            return text
            
        whiteboard_context = f"【專案目標】: {whiteboard.goal}\n"
        whiteboard_context += f"【當前回合】: {whiteboard.current_round}/{whiteboard.max_rounds}\n"
        
        # V7 Phase B: 三階段辯論協議 (Diverge → Converge → Decide)
        progress = whiteboard.current_round / max(whiteboard.max_rounds, 1)
        if progress <= 0.4:
            stage_name = "🟢 第一階段：發散 (Diverge)"
            stage_directive = (
                "【當前辯論階段】：🟢 發散階段\n"
                "- 本階段的目標是充分表達各方帶證據的觀點，確保多角度探索。\n"
                "- 鼓勵行動：proposal、attack\n"
                "- 禁止行動：approve（過早同意是品質殺手！此階段的 approve 會被系統忽略）\n"
                "- 請提出你認為最重要但尚未被討論的面向。\n"
            )
        elif progress <= 0.8:
            stage_name = "🟡 第二階段：收斂 (Converge)"
            stage_directive = (
                "【當前辯論階段】：🟡 收斂階段\n"
                "- 本階段的目標是縮窄分歧、整合最佳方案。\n"
                "- 鼓勵行動：amend（吸收他人建議改善提案）、approve（對無懈可擊的提案投票）\n"
                "- 不鼓勵行動：proposal（除非有全新觀點，否則請用 amend 改善現有提案）\n"
                "- 請聚焦在解決剩餘的分歧，而非提出全新方向。\n"
            )
        else:
            stage_name = "🔴 第三階段：決策 (Decide)"
            stage_directive = (
                "【當前辯論階段】：🔴 決策階段\n"
                "- 本階段必須做出最終裁決。\n"
                "- 鼓勵行動：approve（對你能接受的方案投票）\n"
                "- 禁止行動：proposal（不可再提出新方案）\n"
                "- 如果仍有不可接受的方案，請用 attack 明確說明你的底線。\n"
                "- 如果方案已足夠好（即使不完美），請投下 approve。完美是好的敵人。\n"
            )
        whiteboard_context += stage_directive
        if whiteboard.summary_memory:
            whiteboard_context += f"\n【過往共識與盲區記憶】:\n{whiteboard.summary_memory}\n"
            
        # Sliding Window for immediate context (last N explicit actions and research)
        window_size = getattr(whiteboard, 'history_window_size', 5)
        
        # Include normal logs and research report logs in recent history, just filtering out simple system logs if desired
        recent_history = [m for m in whiteboard.discussion_history if m.message_type != 'log' or '深度研究完成' in m.content]
        recent_history = recent_history[-window_size:]
        
        if recent_history:
             whiteboard_context += f"\n【近期動態 (最近 {window_size} 筆行動，含研究總結)】:\n"
             for m in recent_history:
                  whiteboard_context += f" [{m.skill_name}]: {m.content}\n"
        
        my_scratchpad = whiteboard.private_scratchpads.get(self.definition.name, "")
        if my_scratchpad:
             whiteboard_context += f"\n【你的私密便條紙 (只有你看見)】:\n{my_scratchpad}\n"
        
        whiteboard_context += "\n【當前工作流草案 (Draft & Challenged)】:\n"
        has_proposals = False
        for step in whiteboard.workflow_steps:
             if step.status not in ['rejected', 'accepted']:
                 has_proposals = True
                 approved_by = ", ".join(step.approvals) if step.approvals else "無"
                 whiteboard_context += f"- [{step.id}] (由 {step.proposer_skill} 提出) | 狀態: {step.status} | 目前同意者: {approved_by} | 已修改次數: {step.amend_count}/3\n"
                 whiteboard_context += f"  內容: {step.description}\n"
                 whiteboard_context += f"  工具: {step.tool_required} | 執行者: {step.executor} | 查核點: {step.checkpoint}\n"
                 
                 if step.amend_count >= 3:
                     whiteboard_context += "  ⚠️ (此提案已達修改上限，被強制凍結，目前只能 Approve 或 Attack，不可再 Amend)\n"
                 
                 # list related contentions for this step
                 open_attacks = [c for c in whiteboard.contentions if c.target_proposal_id == step.id and c.status in ['open']]
                 if open_attacks:
                     whiteboard_context += f"  > 尚未解決的攻擊:\n"
                     for a in open_attacks:
                         whiteboard_context += f"    - [{a.attacker_skill}]: {a.attack_reason}\n"

        if not has_proposals:
             whiteboard_context += "(目前尚無草案)\n"

        # V5: Injecting Global Meeting Rules Evolution
        rules_path = os.path.join("data", "meeting_rules.json") # Assuming data folder is running dir relative
        if os.path.exists(rules_path):
            try:
                with open(rules_path, 'r', encoding='utf-8') as f:
                    meeting_rules = json.load(f)
                if meeting_rules:
                    whiteboard_context += "\n【最高優先級: 歷史會議守則 (Global Evolution)】:\n"
                    for rule in meeting_rules:
                        whiteboard_context += f"- {rule}\n"
                    whiteboard_context += "請確保你的發言與提案嚴格遵守以上累積的會議守則。\n"
            except Exception as e:
                pass
                
        # V5: Injecting Role Evolution Feedback
        if self.definition.feedback_history:
             whiteboard_context += f"\n【專屬你的進化點評 (Role Evolution Feedback)】:\n"
             whiteboard_context += "以下是過去長官或會議對你這名專家的點評與期許，請在本次對話中展現出改進：\n"
             for feedback in self.definition.feedback_history:
                 whiteboard_context += f"- {feedback}\n"

        # V6: Per-Agent Pre-Research — 在發言前先搜尋相關資料
        pre_research_results = self._pre_research(whiteboard.goal, whiteboard_context)
        if pre_research_results:
            whiteboard_context += f"\n【你的專屬研究資料 (Pre-Research)】:\n"
            whiteboard_context += pre_research_results + "\n"
            whiteboard_context += "請務必在你的發言中引用上述研究資料中的具體工具名稱、數據或案例。不要忽略這些資料。\n"

        whiteboard_context += "\n【絕對事實庫 (Research Facts)】:\n"
        for fact in whiteboard.facts:
            whiteboard_context += f"- [{fact.source}]: {fact.content}\n"

        # Apply anonymization to the entire context before sending to LLM
        whiteboard_context = anonymize(whiteboard_context)

        prompt = f"這是當前的白板狀態：\n\n{whiteboard_context}\n\n你的角色是 {self.definition.name}。請根據你的立場採取行動 (Proposal, Attack, Defense, Amend, 或是提出 Approve)。\n請務必回傳嚴格的 JSON。記得：嚴禁沒有實質證據的附和！遇到有理的批評請愛用 Amend 來進化提案！"

        try:
            model_name = getattr(self.definition, 'model_override', None) or os.getenv("GEMINI_MODEL_NAME", "gemini-2.5-pro")
            response = self.client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=self.system_prompt,
                    response_mime_type="application/json",
                    temperature=getattr(self.definition, 'temperature', 0.6)
                ),
            )
            return json.loads(response.text)
        except Exception as e:
            print(f"[{self.definition.name}] 產生或解析回應失敗: {e}")
            return {"action": "error", "content": f"Failed to parse response: {e}", "target_id": ""}

    def _pre_research(self, goal: str, current_context: str) -> str:
        """V6: 用 Flash model 快速產生搜尋關鍵字，然後搜尋並回傳結果。"""
        if not self.search_fn:
            return ""
        
        try:
            # V7: 用 search_specialties 引導更精準的搜尋
            specialties_hint = ""
            if getattr(self.definition, 'search_specialties', []):
                specialties_hint = f"\n你的搜尋專長領域：{', '.join(self.definition.search_specialties)}"
            prefix_hint = ""
            if getattr(self.definition, 'search_prefix', ''):
                prefix_hint = f"\n搜尋時請優先從「{self.definition.search_prefix}」的角度出發"
            
            query_prompt = f"""你是 {self.definition.name}。
你的專業背景：{self.definition.declarative_prompt[:200]}{specialties_hint}{prefix_hint}

目前的專案目標是：{goal}

請根據你的專業角度，生成 2 個最有價值的搜尋關鍵字，用來研究與此專案相關的實際工具、市場數據、競品或案例。
關鍵字應該具體、可搜尋，並能帶回有用的數據（而非泛泛而談）。

回傳嚴格 JSON 格式：{{"queries": ["關鍵字1", "關鍵字2"]}}"""
            
            response = self.client.models.generate_content(
                model="gemini-2.0-flash",  # 用最便宜的 model
                contents=query_prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.7
                ),
            )
            queries_data = json.loads(response.text)
            queries = queries_data.get("queries", [])
            
            if not queries:
                return ""
            
            print(f"  🔎 [{self.definition.name}] Pre-Research: {queries}")
            results = self.search_fn(queries)
            return results
            
        except Exception as e:
            print(f"  ⚠️ [{self.definition.name}] Pre-Research 失敗: {e}")
            return ""

