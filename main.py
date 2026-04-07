import os
import json
import uuid
from dotenv import load_dotenv
from google import genai

from src.models import SkillDefinition, WhiteboardState
from src.skills.agent import SkillAgent
from src.orchestrator import Orchestrator

# 載入環境變數
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

DATA_DIR = "data"
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

from src.skills.skill_loader import get_skill_roster

def print_banner():
    print("==================================================")
    print("      🏰 圓桌會議 V2: Deep Research & Persistence ")
    print("==================================================")

def load_or_create_project() -> WhiteboardState:
    print("\n【專案管理】")
    print("1. 建立新專案桌")
    print("2. 載入既有專案桌")
    choice = input("> ")
    
    if choice == '2':
        files = [f for f in os.listdir(DATA_DIR) if f.endswith('.json')]
        if not files:
            print("目前沒有已儲存的專案。自動建立新專案。")
        else:
            print("\n請選擇要載入的專案檔:")
            for i, f in enumerate(files):
                print(f"{i+1}. {f}")
            file_idx = input("> ")
            try:
                filename = files[int(file_idx)-1]
                state = WhiteboardState.load_from_disk(os.path.join(DATA_DIR, filename))
                print(f"\n✅ 成功載入專案: {state.project_name}")
                return state
            except Exception as e:
                 print(f"載入失敗: {e}。建立新專案。")

    project_name = input("請輸入新專案名稱: ") or "Untitled Table"
    goal = input("請輸入本專案欲解決之具體目標: ") or "建立高品質產品開發流程"
    state = WhiteboardState(
        project_id=str(uuid.uuid4()),
        project_name=project_name,
        goal=goal
    )
    return state

def setup_roundtable(whiteboard: WhiteboardState, roster: dict, client: genai.Client):
     print(f"\n【會議設定】")
     max_rounds = input(f"請設定本次最大討論輪數 (預設 {whiteboard.max_rounds} 輪): ")
     if max_rounds.isdigit(): whiteboard.max_rounds = int(max_rounds)
     
     max_time = input(f"請設定本次最大討論時間(分鐘) (預設 {whiteboard.max_time_minutes} 分鐘): ")
     if max_time.isdigit(): whiteboard.max_time_minutes = int(max_time)
     
     print("\n【參與名單 (清單選擇)】")
     for key, skill in roster.items():
          print(f" - {key}: {skill.name}")
     roles_input = input("請輸入要參與的代號 (以逗號分隔，留空全選): ")
     
     selected_keys = [k.strip() for k in roles_input.split(',')] if roles_input.strip() else roster.keys()
     agents = [SkillAgent(roster[k], client) for k in selected_keys if k in roster]
     
     return Orchestrator(whiteboard=whiteboard, skill_agents=agents)

def main():
    if not api_key or api_key == "your_gemini_api_key_here":
        print("請在 .env 中輸入真實的 GEMINI_API_KEY")
        return

    client = genai.Client(api_key=api_key)
    roster = get_skill_roster()
    print_banner()

    # 階段1: 專案載入或建立
    whiteboard = load_or_create_project()
    original_save_path = os.path.join(DATA_DIR, f"{whiteboard.project_name}_{whiteboard.project_id[:8]}.json")

    # 階段2: 參數設定
    orchestrator = setup_roundtable(whiteboard, roster, client)
    
    # 階段3: 主系統迴圈
    while True:
        orchestrator.run_roundtable()
        state = orchestrator.whiteboard
        
        # 存檔 (每次暫停或收斂都儲存)
        state.save_to_disk(original_save_path)
        
        # 處理仲裁
        if state.status == 'arbitrating':
            pending = state.pending_arbitration
            print("\n" + "="*50)
            print("  🚨【Deep Research 無法解決，請求人類仲裁】🚨  ")
            print("="*50)
            print(f"- 攻擊方: {pending['attacker']}")
            print(f"- 爭點理由: {pending['reason']}")
            print(f"- Deep Research 報告摘要: \n{pending['research_report']}")
            print("-" * 50)
            print("請輸入您的裁決 (您的發言將成為絕對事實，逼迫雙方收斂):")
            user_decision = input("> ")
            orchestrator.apply_user_arbitration(user_decision)
            
        elif state.status == 'reviewing_final' or state.status == 'converged':
            print("\n\n" + "="*50)
            print("      🏆 圓桌會議結果檢視     ")
            print("="*50)
            print(f"最終狀態: {state.status}")
            print("\n【最終產出工作流】:")
            for step in state.workflow_steps:
                 if step.status in ['accepted']:
                      print(f"✅ [{step.id}] (由 {step.proposer_skill} 提):")
                      print(f"   內容: {step.description}")
                      print(f"   🔧 工具: {step.tool_required} | 👨‍💻 執行: {step.executor} | 🎯 查核: {step.checkpoint}")
                      print(f"   👍 獲批准: {', '.join(step.approvals)}")
                 elif step.status in ['draft', 'challenged', 'validated']:
                      print(f"⚠️ [{step.id}] 待議/遭質疑 (尚未一致通過): {step.description[:30]}...")
                 else:
                      print(f"❌ [{step.id}] 已捨棄: {step.description[:30]}...")

            print("\n【選項】")
            print("1. 儲存並退出 (維持現狀)")
            print("2. 退回重審，以同一專案繼續討論 (Reject & Continue)")
            post_choice = input("> ")
            if post_choice == '2':
                reason = input("請輸入您的指導意見或退回理由: ")
                orchestrator.user_reject_and_continue(reason)
            else:
                print(f"專案已儲存至: {original_save_path}")
                break

if __name__ == "__main__":
    main()
