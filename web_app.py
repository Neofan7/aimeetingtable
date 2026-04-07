import streamlit as st
import os
import time
import uuid
from dotenv import load_dotenv
from google import genai

from src.models import WhiteboardState
from src.skills.agent import SkillAgent
from src.orchestrator import Orchestrator
from src.skills.skill_loader import get_skill_roster
from main import DATA_DIR

# Load env
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

st.set_page_config(page_title="圓桌會議 V3", page_icon="🏰", layout="wide")

# Ensure Data Dir
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

# Init Session State
if "state" not in st.session_state:
    st.session_state.state = None
if "orchestrator" not in st.session_state:
    st.session_state.orchestrator = None
if "client" not in st.session_state:
    st.session_state.client = genai.Client(api_key=api_key) if api_key else None

def get_saved_projects():
    return [str(f) for f in os.listdir(DATA_DIR) if f.endswith('.json')]

# ==========================================
# Sidebar: Project Management & Settings
# ==========================================
with st.sidebar:
    st.title("🏰 圓桌會議 - 控制台")
    
    if not api_key:
        st.error("⚠️ 未偵測到 GEMINI_API_KEY。請確認 .env 檔案。")
        st.stop()
        
    st.header("1. 專案管理")
    manage_mode = st.radio("選擇模式", ["新建專案", "載入專案"])
    
    selected_project = None
    if manage_mode == "新建專案":
        new_name = st.text_input("專案名稱", "Untitled Table")
        new_goal = st.text_area("核心目標", "建立一個高品質的...")
        if st.button("創建新專案桌"):
            st.session_state.state = WhiteboardState(
                project_id=str(uuid.uuid4()),
                project_name=new_name,
                goal=new_goal,
                status="ongoing"
            )
            st.success(f"已建立: {new_name}")
            
    else:
        files = get_saved_projects()
        if files:
            selected_file = st.selectbox("選擇存檔", files)
            if st.button("載入專案桌"):
                filepath = os.path.join(DATA_DIR, selected_file)
                st.session_state.state = WhiteboardState.load_from_disk(filepath)
                st.success(f"已載入: {st.session_state.state.project_name}")
        else:
            st.warning("尚無存檔。")

    st.divider()

    if st.session_state.state:
        st.header("2. 會議配置")
        roster = get_skill_roster()
        
        st.write("參與角色 (Skill Roster):")
        selected_skills = []
        for code, skill in roster.items():
            # Checkbox for each role
            col_check, col_slider = st.columns([1, 1.5])
            with col_check:
                is_active = st.checkbox(skill.name, value=True)
            with col_slider:
                # Store the updated temperature back into the skill definition
                skill.temperature = st.slider("性格波動度", 0.0, 1.0, skill.temperature, 0.1, key=f"temp_{code}", disabled=not is_active, label_visibility="collapsed")
                
            if is_active:
                selected_skills.append(code)
                
        slider_max_rounds = max(50, st.session_state.state.max_rounds + 10)
        max_rounds = st.slider("最大討論輪數", 1, slider_max_rounds, st.session_state.state.max_rounds)
        
        slider_max_time = max(120, st.session_state.state.max_time_minutes + 30)
        max_time = st.slider("最大時間限制 (分鐘)", 1, slider_max_time, st.session_state.state.max_time_minutes)
        
        # Determine current window size, defaulting to 5 if not in state
        current_window = getattr(st.session_state.state, 'history_window_size', 5)
        history_window = st.slider("Agent 短期記憶筆數 (包含研究報告)", 1, 20, current_window)

        if st.button("啟動 / 繼續會議 🚀", type="primary"):
            # Update state with UI settings
            st.session_state.state.max_rounds = max_rounds
            st.session_state.state.max_time_minutes = max_time
            
            # V6: 如果專案已結束，重置狀態以允許重新啟動
            if st.session_state.state.status in ['converged', 'reviewing_final']:
                st.session_state.state.status = 'ongoing'
                st.session_state.state.synthesis_report = None
                # 確保輪數上限高於當前輪數，否則會立刻再次收斂
                if st.session_state.state.current_round >= st.session_state.state.max_rounds:
                    st.session_state.state.max_rounds = st.session_state.state.current_round + 5
                # 重置時間
                st.session_state.state.start_time = None
            
            try:
                st.session_state.state.history_window_size = history_window
            except ValueError:
                # 處理 Streamlit 熱重載舊 state 實例的問題：如果舊實例無法設定新欄位，則重新實例化
                state_dict = st.session_state.state.model_dump()
                state_dict["history_window_size"] = history_window
                st.session_state.state = WhiteboardState(**state_dict)
            
            agents = [SkillAgent(roster[k], st.session_state.client) for k in selected_skills]
            st.session_state.orchestrator = Orchestrator(
                whiteboard=st.session_state.state, 
                skill_agents=agents,
                data_dir=DATA_DIR
            )
            
            with st.spinner("AI 正在召開會議，請稍候... (請查看右側看板)"):
                st.session_state.orchestrator.run_roundtable()
                # Save after run
                save_path = os.path.join(DATA_DIR, f"{st.session_state.state.project_name}_{st.session_state.state.project_id[:8]}.json")
                st.session_state.state.save_to_disk(save_path)
            st.rerun()

# ==========================================
# Main Content: Whiteboard & Live Status
# ==========================================
if not st.session_state.state:
    st.info("👈 請從左側面板建立或載入一個專案桌開始。")
    st.stop()

state: WhiteboardState = st.session_state.state

st.markdown(f"## 🎯 專案: {state.project_name}")
st.markdown(f"**核心目標:** {state.goal}")
st.markdown(f"**會議狀態:** `{state.status}` | **當前輪數:** `{state.current_round}/{state.max_rounds}`")

# 顯示記憶壓縮
if state.summary_memory:
     with st.expander("📚 過去歷史共識與盲區 (Memory)"):
         st.write(state.summary_memory)

col1, col2 = st.columns([1.5, 1])

with col1:
    st.subheader("📋 收斂工作流 (Whiteboard)")
    if not state.workflow_steps:
        st.write("尚無提案。")
    else:
        for step in state.workflow_steps:
            if step.status == 'accepted':
                st.success(f"**[✅ 通過]** {step.proposer_skill}: {step.description}")
                st.caption(f"🔧 工具: {step.tool_required} | 👨‍💻 執行: {step.executor} | 🎯 查核點: {step.checkpoint}")
                st.caption(f"👍 同意者: {', '.join(step.approvals)}")
            elif step.status == 'rejected':
                 pass # Hide rejected fully
            elif step.status == 'amended':
                st.info(f"**[🔄 已修改進化]** {step.proposer_skill}: {step.description}")
                st.caption(f"🔧 工具: {step.tool_required} | 👨‍💻 執行: {step.executor} | 🎯 查核點: {step.checkpoint}")
                st.caption(f"👍 同意者: {', '.join(step.approvals) if step.approvals else '無'}")
            elif step.status == 'frozen':
                st.error(f"**[❄️ 無法再改 (Frozen)]** {step.proposer_skill}: {step.description}")
                st.caption(f"🔧 工具: {step.tool_required} | 👨‍💻 執行: {step.executor} | 🎯 查核點: {step.checkpoint}")
                st.caption(f"👍 同意者: {', '.join(step.approvals) if step.approvals else '無'} | 已達修改上限 (3/3)")
            else:
                st.warning(f"**[⚠️ 待議]** {step.proposer_skill}: {step.description}")
                st.caption(f"🔧 工具: {step.tool_required} | 👨‍💻 執行: {step.executor} | 🎯 查核點: {step.checkpoint}")
                st.caption(f"👍 同意者: {', '.join(step.approvals) if step.approvals else '無'}")
                
    # 人類仲裁區
    if state.status == 'arbitrating' and state.pending_arbitration:
        st.error("🚨 需要最高仲裁 (Deep Research 無法收斂) 🚨")
        pending = state.pending_arbitration
        st.write(f"**攻擊方:** {pending['attacker']}")
        st.write(f"**爭點理由:** {pending['reason']}")
        with st.expander("📖 查看 Deep Research 報告摘要", expanded=True):
             st.write(pending['research_report'])
        
        arb_input = st.text_area("請輸入您的絕對裁決：", key="arbitration_input")
        if st.button("送出裁決並讓會議繼續"):
            st.session_state.orchestrator.apply_user_arbitration(arb_input)
            st.session_state.orchestrator.run_roundtable()
            # Save
            save_path = os.path.join(DATA_DIR, f"{state.project_name}_{state.project_id[:8]}.json")
            state.save_to_disk(save_path)
            st.rerun()
            
    # 結案檢視與退回重審
    if state.status in ['reviewing_final', 'converged']:
         # V6: 獨立渲染最終報告
         if state.synthesis_report:
             st.markdown("---")
             st.header("📋 最終會議結論與行動方案")
             st.markdown(state.synthesis_report)
             st.markdown("---")
         else:
             st.success("🎉 會議已強制收束/達成共識。請檢閱上方 [✅ 通過] 的工作流。")
         reject_reason = st.text_input("如果有退回重審的建議，請填寫於此：")
         if st.button("退回重審 (Reject & Continue)"):
             # 自動增加輪數與時間，避免重啟後立刻再次遇到上限而中斷
             if state.current_round >= state.max_rounds:
                 state.max_rounds += 5
             if state.start_time:
                 elapsed_minutes = (time.time() - state.start_time) / 60.0
                 if elapsed_minutes >= state.max_time_minutes:
                     state.max_time_minutes = int(elapsed_minutes) + 30
                     
             st.session_state.orchestrator.user_reject_and_continue(reject_reason)
             st.rerun()
             
         st.divider()
         st.subheader("🧑‍🏫 角色能力點評 (Role Evolution)")
         st.write("寫下對特定專家的指導或期許，這將永久寫入他們的大腦，讓他們在未來的專案中持續進化。")
         
         if not st.session_state.get('orchestrator'):
             st.info("請先啟動一次會議，才能對角色進行點評。")
         else:
          # 建立一個字典來收集使用者的輸入
          feedback_inputs = {}
          for agent_name in st.session_state.orchestrator.active_agent_names:
             feedback_inputs[agent_name] = st.text_area(f"對 {agent_name} 的點評:", key=f"eval_{agent_name}")
             
         if st.button("儲存角色進化點評"):
             for agent in st.session_state.orchestrator.skill_agents:
                 agent_name = agent.definition.name
                 new_feedback = feedback_inputs.get(agent_name, "").strip()
                 if new_feedback:
                     agent.definition.feedback_history.append(new_feedback)
                     # 寫回 JSON 檔案
                     # Assuming the skill files are basically json representation of definition
                     file_path = os.path.join("skills_roster", f"{agent_name}.json")
                     # We need to find the filename. Let's try matching names or default to lowercasing.
                     # Actually we load from listdir, let's find the original file or just sanitize name
                     safe_name = agent_name.replace(" ", "_").lower()
                     possible_path = os.path.join("skills_roster", f"{safe_name}.json")
                     
                     # Find exact file if possible, otherwise create new
                     target_file = None
                     for f in os.listdir("skills_roster"):
                         if f.endswith('.json'):
                             try:
                                 with open(os.path.join("skills_roster", f), 'r', encoding='utf-8') as jf:
                                     data = json.load(jf)
                                     if data.get("name") == agent_name:
                                         target_file = os.path.join("skills_roster", f)
                                         break
                             except: pass
                     
                     if not target_file:
                         target_file = possible_path
                         
                     with open(target_file, 'w', encoding='utf-8') as f:
                         # Exclude feedback_history if we didn't want it, but we do
                         json.dump(agent.definition.dict(), f, ensure_ascii=False, indent=2)
                     st.toast(f"✅ {agent_name} 的進化點評已永久儲存！")
             st.success("所有角色的進化點評已更新。")

with col2:
    st.subheader("🔬 絕對事實庫 (Reality Check)")
    if not state.facts:
         st.write("尚無事實。")
    for fact in reversed(state.facts): # 最新在前
         with st.expander(f"📍 {fact.source}", expanded=False):
              st.write(fact.content)
              
    st.subheader("💬 即時實況轉播 (Log)")
    log_container = st.container(height=400)
    # 取最後的歷史記錄顯示
    recent_logs = state.discussion_history[-20:]
    for log in recent_logs:
         if log.message_type == 'log':
             log_container.caption(f"{log.skill_name} {log.content}")
         else:
             log_container.write(f"**{log.skill_name}**: {log.content}")
             
    with st.expander("📜 查看完整會議歷史紀錄", expanded=False):
         for log in state.discussion_history:
             if log.message_type == 'log':
                 st.caption(f"{log.skill_name} {log.content}")
             else:
                 st.write(f"**{log.skill_name}**: {log.content}")
