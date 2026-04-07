import os
import json
from duckduckgo_search import DDGS
from google import genai
from google.genai import types
from src.models import Contention, Fact, WhiteboardState

class RealityChecker:
    def __init__(self):
        self.api_key = os.getenv("GEMINI_API_KEY")
        self.client = genai.Client(api_key=self.api_key) if self.api_key else None
        self.ddgs = DDGS()
        self.max_research_depth = 2  # 遞迴深度限制

    def deep_research_step(self, contention_reason: str, previous_findings: str, current_depth: int) -> dict:
        """
        模擬 open_deep_research 的遞迴單步迴圈。
        LLM 決定：1. 足夠了，產出最終報告。 2. 還不夠，生成新的 Search Queries。
        """
        prompt = f"""你是一個「自主深度研究員」。你的任務是驗證以下爭點：
「{contention_reason}」

目前的已知研究進度與線索：
{previous_findings if previous_findings else "(尚無資料)"}

現在是第 {current_depth}/{self.max_research_depth} 輪研究。
請分析目前資訊，如果：
A. 資訊已經充足能給出明確的「研究總結報告」，請設定 status 為 "complete"，並在 report 欄位寫下完整客觀報告。
B. 資訊不足、有衝突或發現新盲點，需要進一步搜尋，請設定 status 為 "search"，並在 queries 欄位提供 2 個新的、更具體的搜尋關鍵字。

注意：如果你達到最後一輪 (current_depth == {self.max_research_depth})，你必須強制選擇 "complete" 並給出現有資料能做出的最好總結。

請務必回傳嚴格的 JSON 格式：
{{
    "status": "complete" | "search",
    "report": "如果是 complete，這裡填寫最終研究報告，必須包含具體數據或案例支援。如果是 search，留空。",
    "queries": ["關鍵字1", "關鍵字2"] // 如果是 search，填寫關鍵字陣列。如果是 complete，留空陣列。
}}
"""
        try:
            model_name = os.getenv("GEMINI_MODEL_NAME", "gemini-2.5-pro")
            response = self.client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.5
                ),
            )
            return json.loads(response.text)
        except Exception as e:
            print(f"    [Deep Research] LLM 遞迴決策失敗: {e}")
            return {"status": "complete", "report": f"研究過程發生例外錯誤: {e}", "queries": []}

    def execute_search(self, queries: list) -> str:
        new_text = ""
        for q in queries:
            print(f"    -> 執行實體搜尋: {q}")
            try:
                results = list(self.ddgs.text(q, max_results=2))
                for res in results:
                    new_text += f"[{q} 搜尋結果]: {res['title']} - {res['body']}\n"
            except Exception as e:
                print(f"    -> 搜尋失敗 ({q}): {e}")
        return new_text

    def validate_contention(self, contention: Contention, whiteboard: WhiteboardState) -> Fact:
        whiteboard.add_log("Reality Checker", f"啟動遞迴式深度研究 (Recursive Deep Research): {contention.id}")
        print(f"\n[Reality Checker 🔬] 啟動遞迴深度研究: {contention.id}")
        
        if not self.client:
            return Fact(source="System Mock", content="缺少 API_KEY", related_contention_id=contention.id)

        cumulative_findings = ""
        final_report = ""
        
        # 遞迴研究迴圈 (Recursive Loop)
        for depth in range(1, self.max_research_depth + 1):
            print(f"  [深度 {depth}/{self.max_research_depth}] 分析與決策中...")
            decision = self.deep_research_step(contention.attack_reason, cumulative_findings, depth)
            
            if decision.get("status") == "complete":
                final_report = decision.get("report", "No report generated.")
                print(f"  ✅ 研究員判定資訊已充足，結束遞迴。")
                break
            elif decision.get("status") == "search":
                queries = decision.get("queries", [])
                if not queries:
                    break # 安全防護
                print(f"  🔎 發現盲點，展開新搜尋: {queries}")
                search_results = self.execute_search(queries)
                cumulative_findings += f"\n--- 第 {depth} 輪蒐集資料 ---\n{search_results}"
            else:
                 break
                 
        if not final_report:
             final_report = "經過多次搜尋，依然無法得出明確結論。請交由人類仲裁判斷。"

        contention.research_report = final_report
        
        # 評估報告是否真的能夠解決問題，或是只是把問題丟回給人類
        if "無法得出" in final_report or "交由人類" in final_report or "資訊不足" in final_report:
            print(f"  ⚠️ 深度研究發現該議題具有高度爭議，呼叫 User 仲裁。")
            whiteboard.add_log("Reality Checker", f"深度研究無法強制收斂，暫停等待 User。")
            contention.status = 'arbitration_needed'
            
            whiteboard.status = 'arbitrating'
            whiteboard.pending_arbitration = {
                "contention_id": contention.id,
                "target_proposal_id": contention.target_proposal_id,
                "attacker": contention.attacker_skill,
                "reason": contention.attack_reason,
                "research_report": contention.research_report
            }
            return None
        else:
            source = f"Recursive Deep Research Engine"
            fact = Fact(source=source, content=final_report, related_contention_id=contention.id)
            print(f"  📚 深度研究成功！已將長篇報告匯入白板 (長度: {len(final_report)}字)。\n")
            whiteboard.add_log("Reality Checker", f"深度研究完成: 產生了 {len(final_report)} 字的決策報告。")
            return fact
