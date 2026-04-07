import os
from google import genai
from src.models import WhiteboardState

class MemoryManager:
    """處理專案對話歷史的壓縮，避免 Token 上限問題"""
    def __init__(self):
        self.api_key = os.getenv("GEMINI_API_KEY")
        self.client = genai.Client(api_key=self.api_key) if self.api_key else None

    def compress_history(self, whiteboard: WhiteboardState, retain_last_n_messages: int = 200):
        """如果歷史訊息過長，將前半段壓縮成 summary_memory"""
        history_len = len(whiteboard.discussion_history)
        if history_len <= retain_last_n_messages:
            return  # 不需要壓縮

        if not self.client:
            print("[System] 缺少 GEMINI_API_KEY，略過記憶壓縮。")
            return

        print(f"\n[Memory Manager 🧠] 正在壓縮歷史對話... (當前長度: {history_len})")
        
        messages_to_compress = whiteboard.discussion_history[:-retain_last_n_messages]
        
        text_to_compress = ""
        for m in messages_to_compress:
            text_to_compress += f"{m.skill_name} ({m.message_type}): {m.content}\n"

        prompt = f"""這是一場專案圓桌會議的前半段歷史紀錄。
這張桌子上目前已經有的「過往記憶」是：{whiteboard.summary_memory}

現在請將以下新增加的舊紀錄消化，並輸出一段精簡的「最新專案進度與共識盲區備忘錄」。
重點保留：
1. 已經達成的共識方向與結論。 
2. 為什麼達成這個結論（具體的推理過程或證據）。
3. 曾經被強烈否決或修改的想法，以及「被否決的具體原因」（避免未來又有人走回頭路）。

請用條列式，字數控制在 300~500 字以內。

待壓縮紀錄：
{text_to_compress}
"""
        try:
            flash_model_name = os.getenv("GEMINI_FLASH_MODEL_NAME", "gemini-2.5-flash")
            response = self.client.models.generate_content(
                model=flash_model_name,
                contents=prompt,
            )
            whiteboard.summary_memory = response.text.strip()
            print(f"  -> 記憶壓縮完成。新記憶快照已建立。")
            whiteboard.add_log("System", "歷史紀錄已由 Memory Manager 壓縮整理。")
            
            # 刪除已壓縮的訊息，只保留最後 n 筆
            whiteboard.discussion_history = whiteboard.discussion_history[-retain_last_n_messages:]
            
        except Exception as e:
            print(f"  記憶壓縮失敗: {e}")
