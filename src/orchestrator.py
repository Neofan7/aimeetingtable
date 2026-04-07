import time
import json
import os
from typing import List
from google.genai import types
from src.models import WhiteboardState, WorkflowStep, Contention, Fact
from src.skills.agent import SkillAgent
from src.reality_checker.checker import RealityChecker
from src.memory_manager import MemoryManager

class Orchestrator:
    def __init__(self, whiteboard: WhiteboardState, skill_agents: List[SkillAgent], data_dir: str):
        self.whiteboard = whiteboard
        self.skill_agents = skill_agents
        self.reality_checker = RealityChecker()
        self.memory_manager = MemoryManager()
        self.active_agent_names = [a.definition.name for a in self.skill_agents]
        self.data_dir = data_dir
        
        # V6: 將搜尋功能注入每位 Agent，讓他們能做 Pre-Research
        for agent in self.skill_agents:
            agent.search_fn = self.reality_checker.execute_search

    def run_roundtable(self):
        if not self.whiteboard.start_time:
            self.whiteboard.start_time = time.time()
            
        print(f"=== 啟動專案桌 [{self.whiteboard.project_name}] ===")
        print(f"目標: {self.whiteboard.goal}")
        print(f"參與 Skill: {self.active_agent_names}")
        self.whiteboard.add_log("System", f"會議(重新)啟動。參與角色: {self.active_agent_names}")
        
        # Phase 0: Independent Generation
        if self.whiteboard.current_round == 0:
            self._run_phase_0()
        
        while self.whiteboard.status == 'ongoing':
            # 1. 記憶體壓縮檢查
            self.memory_manager.compress_history(self.whiteboard)

            # 2. 時間與輪數限制檢查
            elapsed_minutes = (time.time() - self.whiteboard.start_time) / 60.0
            if elapsed_minutes > self.whiteboard.max_time_minutes:
                print(f"\n⚠️ 達到時間上限 ({self.whiteboard.max_time_minutes} 分鐘)")
                self.whiteboard.add_log("System", "達到時間上限，暫停並等待總結。")
                self.check_approvals_and_convergence(force_soft_converge=True)
                self._generate_synthesis_report()  # V6: 確保所有出口都產生報告
                self.whiteboard.status = 'reviewing_final'
                break
                
            if self.whiteboard.current_round >= self.whiteboard.max_rounds:
                print(f"\n⚠️ 達到輪數上限 ({self.whiteboard.max_rounds} 輪)")
                
                # Check for adaptive stopping / soft convergence
                if self.check_approvals_and_convergence(force_soft_converge=True):
                     self.whiteboard.add_log("System", "達到輪數限定，執行強制軟收斂 (Soft Convergence)，接受多數決方案。")
                     self.whiteboard.status = 'converged'
                else:
                     self.whiteboard.add_log("System", "達到輪數上限，爭議過大無法軟收斂，暫停並進入最終檢閱期 (Reviewing Final)。")
                     self._generate_synthesis_report()  # V6: 確保即使無法收斂也要產生報告
                     self.whiteboard.status = 'reviewing_final'
                break

            self.whiteboard.current_round += 1
            print(f"\n--- 第 {self.whiteboard.current_round} 輪開始 (已用時間: {elapsed_minutes:.1f} 分鐘) ---")
            self.whiteboard.add_log("System", f"第 {self.whiteboard.current_round} 輪開始")
            
            if self.whiteboard.current_round == 1:
                # 重新排序確保點子大師第一，系統整合商第二
                def sort_key(agent):
                    if agent.definition.name == "點子大師 (Idea Master)": return 0
                    if agent.definition.name == "一人系統整合商 (Solo Integrator)": return 1
                    return 2
                self.skill_agents.sort(key=sort_key)
                
                has_idea = "點子大師 (Idea Master)" in self.active_agent_names
                has_integrator = "一人系統整合商 (Solo Integrator)" in self.active_agent_names
                if has_idea and has_integrator:
                    special_directive = "【⚠️第一輪特權指派⚠️】：本輪必須由『點子大師』主導核心提案發想 (Action: proposal)；而『一人系統整合商』必須緊接著研究並搜查 GitHub 上的開源工具，以驗證或滿足該核心提案的技術目標 (Action: amend 或 attack)。其他專家本輪請擔任防守與點評角色。"
                    self.whiteboard.add_log("System", special_directive)
                    print(f"  -> 注入特殊工作流: 點子大師 -> 整合商")
            
            # 3. Agents 表述 (Sequential Round-Robin)
            for agent in self.skill_agents:
                print(f"[{agent.definition.name}] 正在思考...")
                
                # Each agent generates a response based on the *latest* whiteboard state
                action = agent.generate_response(self.whiteboard, self.active_agent_names)
                
                # Immediately process this action so the next agent sees it
                self.process_action(agent.definition.name, action)
                
                # Automatically save after each agent's turn to prevent loss mid-round
                self._auto_save()

            # 4.5 V7 Phase D: 主持人回合結束摘要 (Moderator)
            self._run_moderator_summary()

            # 5. 處理爭點 (Deep Research)
            self.resolve_contentions()
            
            if self.whiteboard.status == 'arbitrating':
                print("\n等待 User 仲裁...")
                return self.whiteboard
            
            # 6. 檢查是否所有人皆 Approve
            if self.check_approvals_and_convergence():
                self._auto_save()
                break
                
            # 7. Adaptive Stopping Check
            repetitiveness = self._calculate_round_repetitiveness(self.whiteboard.current_round)
            if repetitiveness > 0.85 and self.whiteboard.current_round >= 3:
                print(f"\n⚠️ 偵測到高度重複對話 (相似度 {repetitiveness:.2f})，觸發提早軟收斂 (Adaptive Stopping)。")
                self.whiteboard.add_log("System", f"智能偵測發現連續兩輪發言高度重複 (相似度 {repetitiveness:.2f})，為節省資源，強制進入軟收斂階段。")
                if self.check_approvals_and_convergence(force_soft_converge=True):
                     self.whiteboard.status = 'converged'
                else:
                     self._generate_synthesis_report()  # V6: 確保即使無法收斂也要產生報告
                     self.whiteboard.status = 'reviewing_final'
                self._auto_save()
                break

            self._auto_save()

        return self.whiteboard

    def _run_phase_0(self):
        """Phase 0: All agents generate their initial proposals independently before seeing others."""
        print("\n--- 啟動 Phase 0: 獨立提案階段 ---")
        self.whiteboard.add_log("System", "Phase 0 啟動：所有專家正在進行獨立思考，提出初始草案...")
        
        phase_0_actions = []
        # Generate in parallel (simulated by not writing to whiteboard until everyone finishes)
        for agent in self.skill_agents:
            print(f"[{agent.definition.name}] 正在構思獨立提案...")
            # Agents only see the empty starting whiteboard
            action = agent.generate_response(self.whiteboard, self.active_agent_names)
            phase_0_actions.append((agent.definition.name, action))
            
        print("\n--- Phase 0 結束，匯總提案 ---")
        # Process all accumulated Phase 0 actions
        for skill_name, action in phase_0_actions:
            self.process_action(skill_name, action)
            
        self._auto_save()

    def _auto_save(self):
        if self.data_dir:
            save_path = os.path.join(self.data_dir, f"{self.whiteboard.project_name}_{self.whiteboard.project_id[:8]}.json")
            self.whiteboard.save_to_disk(save_path)

    def _run_moderator_summary(self):
        """V7 Phase D: 主持人在每輪結束後產出結構化摘要。"""
        print(f"\n[主持人 (Moderator)] 正在分析本輪討論...")
        
        client = self.skill_agents[0].client
        
        # 收集本輪的討論內容
        num_agents = len(self.active_agent_names)
        recent_actions = self.whiteboard.discussion_history[-num_agents:]
        round_summary = "\n".join([f"[{m.skill_name}]: {m.content[:300]}" for m in recent_actions])
        
        # 收集當前提案狀態
        proposals_status = ""
        for step in self.whiteboard.workflow_steps:
            if step.status not in ['rejected']:
                approved_by = ", ".join(step.approvals) if step.approvals else "無"
                proposals_status += f"- [{step.id}] 狀態:{step.status} | 同意:{approved_by} | 內容:{step.description[:100]}\n"
        
        # 計算當前辯論階段
        progress = self.whiteboard.current_round / max(self.whiteboard.max_rounds, 1)
        if progress <= 0.4:
            stage = "發散階段"
        elif progress <= 0.8:
            stage = "收斂階段"
        else:
            stage = "決策階段"
        
        prompt = f"""你是圓桌會議的中立主持人。請分析以下本輪討論內容並產出結構化摘要。

專案目標：{self.whiteboard.goal}
當前回合：{self.whiteboard.current_round}/{self.whiteboard.max_rounds} ({stage})

【本輪各方發言摘要】
{round_summary}

【當前提案狀態】
{proposals_status}

請用嚴格 JSON 格式回傳：
{{
  "areas_of_agreement": ["已達共識的具體事項（列出 1-3 項）"],
  "areas_of_disagreement": ["仍有分歧的具體事項（列出 1-3 項）"],
  "convergence_score": 0.0-1.0,
  "probing_questions": ["1-2 個能引導討論深入的探針問題"],
  "moderator_note": "一句話總結本輪進展"
}}"""
        
        try:
            response = client.models.generate_content(
                model="gemini-2.0-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.3
                ),
            )
            summary = json.loads(response.text)
            
            # 格式化摘要並注入白板
            mod_text = f"📋 【主持人第 {self.whiteboard.current_round} 輪摘要】\n"
            mod_text += f"收斂度：{summary.get('convergence_score', 'N/A')}\n"
            mod_text += f"✅ 共識：{', '.join(summary.get('areas_of_agreement', []))}\n"
            mod_text += f"❌ 分歧：{', '.join(summary.get('areas_of_disagreement', []))}\n"
            
            probing = summary.get('probing_questions', [])
            if probing:
                mod_text += f"❓ 探針問題：{' / '.join(probing)}\n"
            
            note = summary.get('moderator_note', '')
            if note:
                mod_text += f"📝 {note}"
            
            self.whiteboard.add_log("Moderator", mod_text)
            print(f"  -> 收斂度: {summary.get('convergence_score', 'N/A')} | {summary.get('moderator_note', '')}")
            
        except Exception as e:
            print(f"  -> 主持人摘要失敗: {e}")

    def apply_user_arbitration(self, arbitration_result: str):
        if self.whiteboard.status != 'arbitrating' or not self.whiteboard.pending_arbitration:
            return
            
        pending = self.whiteboard.pending_arbitration
        contention_id = pending["contention_id"]
        
        fact = Fact(
            source="User Arbitration",
            content=f"最高裁決: {arbitration_result}",
            related_contention_id=contention_id
        )
        self.whiteboard.facts.append(fact)
        self.whiteboard.add_log("User", f"提交仲裁裁決: {arbitration_result}")
        
        for c in self.whiteboard.contentions:
            if c.id == contention_id:
                c.status = 'resolved'
                c.resolution = f"User Arbitrated: {arbitration_result}"
                
        self.whiteboard.status = 'ongoing'
        self.whiteboard.pending_arbitration = None
        print(f"\n[系統] 已接受 User 仲裁。會議繼續進行。")
        self._auto_save()
        
    def _calculate_round_repetitiveness(self, current_round: int) -> float:
        """Calculate Jaccard similarity between the actions of the current round and the previous round."""
        if current_round < 2:
            return 0.0
            
        # Extract contents from history
        curr_logs = [m.content for m in self.whiteboard.discussion_history if f"第 {current_round} 輪開始" in m.content]
        # Since logs are sequential, we find the markers. A simpler heuristic is just getting the last N items
        # based on active_agent_names length.
        num_agents = len(self.active_agent_names)
        
        # Get actual agent actions (ignoring system logs)
        agent_actions = [m.content for m in self.whiteboard.discussion_history if m.message_type != 'log']
        
        if len(agent_actions) < num_agents * 2:
            return 0.0
            
        curr_round_texts = " ".join(agent_actions[-num_agents:])
        prev_round_texts = " ".join(agent_actions[-num_agents*2:-num_agents])
        
        # Simple Jaccard Similarity on characters/words
        set1 = set(curr_round_texts)
        set2 = set(prev_round_texts)
        
        if not set1 or not set2:
            return 0.0
            
        intersection = set1.intersection(set2)
        union = set1.union(set2)
        similarity = len(intersection) / len(union)
        
        return similarity
    
    def _jaccard_similarity(self, text_a: str, text_b: str) -> float:
        """Calculate Jaccard similarity between two texts using word-level tokenization."""
        set_a = set(text_a.lower().split())
        set_b = set(text_b.lower().split())
        if not set_a or not set_b:
            return 0.0
        intersection = set_a.intersection(set_b)
        union = set_a.union(set_b)
        return len(intersection) / len(union) if union else 0.0
        
    def user_reject_and_continue(self, feedback: str):
        """User 在最終檢視時打回票，專案繼續，並寫入全局 Rule"""
        self.whiteboard.status = 'ongoing'
        self.whiteboard.add_log("User", f"最終產出被退回重審，指導意見: {feedback}")
        
        # 將 User 的指導意見直接變成一個絕對事實 (Fact)，這樣 Agents 在後續回合才會被強制約束
        if feedback.strip():
            fact = Fact(
                source="User Reject Feedback",
                content=f"專案已被退回，必須強制遵循此指導意見: {feedback}"
            )
            self.whiteboard.facts.append(fact)
            
            # V5: 將退回意見寫入全局會議守則 (meeting_rules.json) 讓未來所有專案都能繼承
            rules_path = os.path.join(self.data_dir, "meeting_rules.json")
            if os.path.exists(rules_path):
                with open(rules_path, 'r', encoding='utf-8') as f:
                    rules_data = json.load(f)
            else:
                rules_data = []
                
            rules_data.append(feedback)
            with open(rules_path, 'w', encoding='utf-8') as f:
                json.dump(rules_data, f, ensure_ascii=False, indent=2)
            print("[System] 已將使用者退回意見寫入全局會議守則 (meeting_rules.json)")
            
        # 重設所有 draft/validated 的狀態為 challenged，逼迫重啟討論
        for step in self.whiteboard.workflow_steps:
             if step.status != 'rejected':
                  step.status = 'challenged'
                  step.approvals = []
        print(f"\n[系統] 專案已重啟，繼續討論。")

    def process_action(self, skill_name: str, action):
        if isinstance(action, list):
            for item in action:
                self.process_action(skill_name, item)
            return

        if not isinstance(action, dict):
            print(f"  -> 警告: {skill_name} 傳回非預期格式: {action}")
            return

        act_type = action.get("action")
        content = action.get("content", "")
        target_id = action.get("target_id")
        scratchpad = action.get("scratchpad", "")

        if scratchpad:
            self.whiteboard.private_scratchpads[skill_name] = scratchpad

        # V7 Phase B: 三階段行動限制
        progress = self.whiteboard.current_round / max(self.whiteboard.max_rounds, 1)
        if act_type == "approve" and progress <= 0.4 and self.whiteboard.current_round >= 1:
            print(f"  -> ⚠️ {skill_name} 試圖在發散階段 approve，已被系統攔截。請先充分辯論。")
            self.whiteboard.add_log("System", f"⚠️ {skill_name} 在發散階段嘗試 approve，被系統攔截。發散階段禁止過早投票。")
            return
        if act_type == "proposal" and progress > 0.8:
            print(f"  -> ⚠️ {skill_name} 試圖在決策階段提出新 proposal，已被系統攔截。請投票。")
            self.whiteboard.add_log("System", f"⚠️ {skill_name} 在決策階段嘗試提出新提案，被系統攔截。決策階段只允許 approve/attack。")
            return

        if act_type == "proposal":
            # V6 Fix 3: 提案去重 — 檢查是否與現有提案高度雷同
            existing_similar = None
            for step in self.whiteboard.workflow_steps:
                if step.status not in ['rejected']:
                    sim = self._jaccard_similarity(content, step.description)
                    if sim > 0.60:
                        existing_similar = step
                        break
            
            if existing_similar:
                # 自動轉換為 amend
                print(f"  -> ❗ {skill_name} 的提案與現有提案 [{existing_similar.id}] 相似度過高，自動轉換為 amend。")
                self.whiteboard.add_log("System", f"{skill_name} 的新提案與 [{existing_similar.id}] 多達 {sim:.0%} 相似，已自動轉換為 amend 以避免重複。")
                # Simulate amend on the existing step
                action['action'] = 'amend'
                action['target_id'] = existing_similar.id
                self.process_action(skill_name, action)
                return
            
            step_id = f"s_{int(time.time()*1000)}"[-6:]
            step = WorkflowStep(
                id=step_id, 
                proposer_skill=skill_name, 
                description=content, 
                tool_required=action.get("tool_required", "N/A"),
                executor=action.get("executor", "N/A"),
                checkpoint=action.get("checkpoint", "N/A"),
                status="draft"
            )
            # Proposal itself implies approval from proposer
            step.approvals.append(skill_name)
            self.whiteboard.workflow_steps.append(step)
            print(f"  -> 提案 [{step.id}] (工具: {step.tool_required}): {step.description[:30]}...")
            self.whiteboard.add_log(skill_name, f"提出新工作流步驟 [{step.id}]: {content}")
            
        elif act_type == "attack" and target_id:
            confidence = action.get("confidence", 0.8)
            
            # V6 Fix 4: 重複攻擊偵測 — 檢查是否已有相同爭點被解決過
            for existing_c in self.whiteboard.contentions:
                if existing_c.status == 'resolved' and existing_c.target_proposal_id == target_id:
                    sim = self._jaccard_similarity(content, existing_c.attack_reason)
                    if sim > 0.50:
                        print(f"  -> ❗ {skill_name} 的攻擊與已解決爭點 [{existing_c.id}] 相似度 {sim:.0%}，直接引用舊報告。")
                        self.whiteboard.add_log("System", f"❗ {skill_name} 試圖重複攻擊已解決的爭點 (相似度 {sim:.0%})。系統已自動引用先前的深度研究報告，而非重新觸發 Deep Research。")
                        if existing_c.research_report:
                            self.whiteboard.add_log("System", f"【引用先前的研究結論】: {existing_c.research_report[:200]}...")
                        return  # 不重複建立爭點
            
            cont_id = f"c_{int(time.time()*1000)}"[-6:]
            contention = Contention(id=cont_id, target_proposal_id=target_id, attacker_skill=skill_name, attack_reason=content, attack_confidence=confidence, status="open")
            self.whiteboard.contentions.append(contention)
            print(f"  -> 攻擊 [{target_id}] (信心 {confidence}): {content[:30]}...")
            self.whiteboard.add_log(skill_name, f"攻擊提案 [{target_id}] (信心指數: {confidence}): {content}")
            for step in self.whiteboard.workflow_steps:
                if step.id == target_id:
                    step.status = "challenged"
                    if skill_name in step.approvals:
                         step.approvals.remove(skill_name)
                    
        elif act_type == "defense" and target_id:
            print(f"  -> 防禦 [{target_id}]: {content[:30]}...")
            self.whiteboard.add_log(skill_name, f"防禦 [{target_id}]: {content}")
            
        elif act_type == "amend" and target_id:
             for step in self.whiteboard.workflow_steps:
                 if step.id == target_id:
                     if step.amend_count >= 3:
                         print(f"  -> 警告: {skill_name} 試圖修改已達修改上限 (Frozen) 的提案 [{target_id}]，此動作被忽略。")
                         self.whiteboard.add_log("System", f"提案 [{target_id}] 已達修改上限，無法再被修改。")
                         continue
                         
                     # Update the proposal with new content
                     step.description = content
                     if action.get("tool_required"):
                         step.tool_required = action.get("tool_required")
                     if action.get("executor"):
                         step.executor = action.get("executor")
                     if action.get("checkpoint"):
                         step.checkpoint = action.get("checkpoint")
                         
                     # Reset approvals to just the amender
                     step.approvals = [skill_name]
                     step.amend_count += 1
                     
                     if step.amend_count >= 3:
                         step.status = "frozen"
                     else:
                         step.status = "amended"
                     
                     diff_summary = action.get("diff_summary", "無提供差異說明")
                     print(f"  -> 修改 [{target_id}] (第 {step.amend_count} 次): {diff_summary}")
                     self.whiteboard.add_log(skill_name, f"修改了提案 [{target_id}] (第 {step.amend_count}/3 次)。\n【變更說明】: {diff_summary}\n【新內容】:\n{content}")
            
        elif act_type == "approve" and target_id:
             confidence = action.get("confidence", 0.9) # Default to 0.9 if missing
             for step in self.whiteboard.workflow_steps:
                 if step.id == target_id:
                     if skill_name not in step.approvals:
                         step.approvals.append(skill_name)
                         step.approvals_confidence[skill_name] = confidence
                         print(f"  -> 贊成 [{target_id}] (信心 {confidence}): {content[:30]}...")
                         self.whiteboard.add_log(skill_name, f"投下贊成票給 [{target_id}] (信心指數: {confidence}): {content}")
                     else:
                         # Update confidence even if already approved
                         step.approvals_confidence[skill_name] = confidence

    def resolve_contentions(self):
        for contention in self.whiteboard.contentions:
            if contention.status == 'open':
                fact = self.reality_checker.validate_contention(contention, self.whiteboard)
                if fact:
                    self.whiteboard.facts.append(fact)
                    contention.status = 'resolved'
                    contention.resolution = f"Resolved via {fact.source}"

    def check_approvals_and_convergence(self, force_soft_converge=False):
        if self.whiteboard.status == 'arbitrating':
            return False
            
        required_approvals = set(self.active_agent_names)
        all_drafts_approved = True
        has_active_steps = False
        
        for step in self.whiteboard.workflow_steps:
             if step.status != 'rejected':
                 has_active_steps = True
                 # If forced soft converge, we can accept majority vote (e.g. > 50% approval)
                 approval_ratio = len(set(step.approvals)) / len(required_approvals) if required_approvals else 0
                 
                 if set(step.approvals) >= required_approvals:
                      step.status = 'accepted'
                 elif force_soft_converge:
                      # Calculate weighted approval
                      total_possible_confidence = len(required_approvals) * 1.0
                      actual_confidence_sum = sum(step.approvals_confidence.get(skill, 0.0) for skill in step.approvals)
                      
                      # Discount sycophantic weak approvals (e.g. < 0.5)
                      valid_approvers = [skill for skill in step.approvals if step.approvals_confidence.get(skill, 0.0) >= 0.5]
                      
                      weighted_ratio = actual_confidence_sum / total_possible_confidence if total_possible_confidence > 0 else 0
                      
                      if weighted_ratio > 0.4 and len(valid_approvers) > len(required_approvals) / 2:
                           step.status = 'accepted'
                           self.whiteboard.add_log("System", f"強制軟收斂: 提案 [{step.id}] 獲得加權多數決過關 (加權比率: {weighted_ratio:.2f} | 堅定支持者: {len(valid_approvers)})")
                      else:
                           all_drafts_approved = False
                           step.status = 'rejected' # Auto-reject anything without strong majority at the end
                           self.whiteboard.add_log("System", f"強制軟收斂: 提案 [{step.id}] 缺乏強烈共識 (加權比率: {weighted_ratio:.2f})，已被強制拋棄。")
                 else:
                      all_drafts_approved = False
                      
        has_open_contentions = any(c.status in ['open', 'arbitration_needed'] for c in self.whiteboard.contentions)
        
        # 只有在有至少一個有效步驟，且所有有效步驟都被全員 (或多數) Approve，且沒有未解決爭議時才算真正收斂
        # 如果強迫收斂，則忽略剩下的 open contentions 視同未能解決而被捨棄。
        if has_active_steps and all_drafts_approved and (not has_open_contentions or force_soft_converge) and self.whiteboard.current_round >= 2:
            if not force_soft_converge:
                 self.whiteboard.status = 'converged'
                 self.whiteboard.add_log("System", "所有步驟皆獲得全票 Approve，工作流完美收斂。")
                 print("\n✨ 達成全員共識！專案收斂。")
            self._generate_synthesis_report()
            return True
            
        return False
        
    def _generate_synthesis_report(self):
        if not self.skill_agents:
            return
            
        print("\n[System] 正在生成最終收斂總結報告...")
        client = self.skill_agents[0].client
        model_name = os.getenv("GEMINI_MODEL_NAME", "gemini-2.5-pro")
        
        # 整理通過的提案（去重後）
        accepted_steps = []
        for step in self.whiteboard.workflow_steps:
            if step.status == 'accepted':
                accepted_steps.append(f"- 行動:{step.description}\n  工具:{step.tool_required} | 執行者:{step.executor} | 成功指標:{step.checkpoint}")
        
        # 整理被否決的提案（理解討論脈絡）
        rejected_steps = []
        for step in self.whiteboard.workflow_steps:
            if step.status == 'rejected':
                rejected_steps.append(f"- {step.description[:100]}")
        
        # 整理關鍵爭點及其結論
        resolved_contentions = []
        for c in self.whiteboard.contentions:
            if c.status == 'resolved' and c.research_report:
                resolved_contentions.append(f"- 爭點：{c.attack_reason[:100]}\n  結論：{c.research_report[:200]}")
        
        accepted_text = "\n".join(accepted_steps) if accepted_steps else "(無通過的提案)"
        rejected_text = "\n".join(rejected_steps[:5]) if rejected_steps else "(無)"
        contention_text = "\n".join(resolved_contentions[:5]) if resolved_contentions else "(無重大爭點)"
        
        prompt = f"""你是一位專業的會議記錄秘書。請根據以下圓桌會議的結果，撰寫一份讓「沒有參加會議的老闆」也能在 3 分鐘內看懂的會議結論報告。

⚠️ 寫作要求：
- 使用白話文，不要使用英文術語或行話
- 假設讀者完全不知道會議討論了什麼
- 每個結論都要有「為什麼」
- 行動方案必須具體到「誰做什麼、用什麼工具、多久做完、怎麼知道做對了」

===== 會議原始資料 =====

專案目標：{self.whiteboard.goal}

【通過的提案】
{accepted_text}

【被否決的方向（曾經考慮但放棄）】
{rejected_text}

【重要爭議及研究結論】
{contention_text}

===== 請輸出以下格式的報告 =====

# 📋 會議結論報告

## 一句話結論
用一句話說明：這場會議決定要做什麼事？（例如：「決定開發一個 XXX 工具，用 YYY 方式來賺錢」）

## 我們討論了什麼？
用 3-5 句話說明：
- 我們想解決什麼問題？
- 我們考慮了哪些方向？
- 為什麼最後選了這個方向，放棄了其他方向？

## 具體行動方案
整理成一個清晰的步驟表：

| 順序 | 做什麼 | 誰來做 | 用什麼工具 | 怎麼算成功 |
|------|--------|--------|------------|------------|
| 1    | ...    | ...    | ...        | ...        |

（將相似的提案合併，不要重複）

## 注意事項和風險
列出 2-3 個最重要的：如果忽略這些，可能會出什麼問題？"""

        try:
             response = client.models.generate_content(
                 model=model_name,
                 contents=prompt
             )
             report = response.text
             self.whiteboard.add_log("System (Synthesis)", f"\n【最終會議收斂盤點報告】\n{report}")
             
             # Phase 8: Structured Dissent Check (V7)
             print("\n[System] 正在進行結構化異議收集 (Structured Dissent Check)...")
             dissents = []
             
             for agent in self.skill_agents:
                 check_prompt = f"""這是一份剛出爐的會議總結報告：
                 
{report}

你是 {agent.definition.name}。請用嚴格 JSON 回答以下問題：
1. 這份報告是否準確反映了你的最終立場？
2. 如果不公允，具體哪裡被扭曲了？
3. 如果決策方案忽略了你的觀點，未來會有什麼風險？

回傳格式：
{{
  "status": "accept" | "dissent",
  "my_final_position": "你的最終核心立場（一句話）",
  "disagreement": "如果 dissent，具體說明哪裡不公允或被忽略",
  "risk_if_ignored": "如果忽略你的異議，最可能發生的風險是什麼"
}}
"""
                 try:
                     obj_res = client.models.generate_content(
                         model="gemini-2.0-flash",
                         contents=check_prompt,
                         config=types.GenerateContentConfig(response_mime_type="application/json")
                     )
                     obj_json = json.loads(obj_res.text)
                     if obj_json.get("status") == "dissent":
                          print(f"⚠️ [{agent.definition.name}] 提出異議: {obj_json.get('disagreement')}")
                          dissents.append(obj_json | {"agent_name": agent.definition.name})
                 except Exception as err:
                     print(f"  -> {agent.definition.name} check failed: {err}")
                     
             final_fact_content = f"會議達成共識之原因總結：\n{report}"
             if dissents:
                 final_fact_content += "\n\n## ⚠️ 少數異議報告 (Structured Dissent)\n"
                 final_fact_content += "| 角色 | 最終立場 | 異議內容 | 忽略風險 |\n"
                 final_fact_content += "|------|----------|----------|----------|\n"
                 for d in dissents:
                     final_fact_content += f"| {d['agent_name']} | {d.get('my_final_position', 'N/A')} | {d.get('disagreement', 'N/A')} | {d.get('risk_if_ignored', 'N/A')} |\n"
             
             # V6: 儲存至獨立欄位，UI 能直接渲染
             self.whiteboard.synthesis_report = final_fact_content
             
             # 仍然寫入事實庫作為備份
             fact = Fact(
                 source="Final Synthesis Report", 
                 content=final_fact_content
             )
             self.whiteboard.facts.append(fact)
             print("\n✨ 收斂總結(含異議覆核)已生成並記錄至事實庫。")
        except Exception as e:
             print(f"[System] 生成收斂報告失敗: {e}")
