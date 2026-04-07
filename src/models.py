import os
import json
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class SkillDefinition(BaseModel):
    name: str = Field(description="角色名稱")
    declarative_prompt: str = Field(description="宣告式強硬立場的 prompt 背景設定")
    temperature: float = Field(default=0.6, description="V4: AI 角色的性格波動度/創造力")
    feedback_history: List[str] = Field(default=[], description="V5: 歷史 User 角色點評，用於角色自主進化")
    search_specialties: List[str] = Field(default=[], description="V7: 角色專屬搜尋專長關鍵字")
    search_prefix: str = Field(default="", description="V7: 搜尋時的前綴詞，如 '中小企業 行政'")
    model_override: Optional[str] = Field(default=None, description="V7: 角色專屬模型，留空則用預設")

class Message(BaseModel):
    skill_name: str
    content: str
    message_type: str = Field(description="'proposal', 'attack', 'defense', 'amend', 'validation_request', 'log', 'approve'")

class Contention(BaseModel):
    id: str
    target_proposal_id: str
    attacker_skill: str
    attack_reason: str
    attack_confidence: float = 1.0 # V4: Tracking confidence
    status: str = Field(description="'open', 'resolved', 'validating', 'arbitration_needed', 'deep_research'")
    resolution: Optional[str] = None
    research_report: Optional[str] = None # V2 Deep Research report

class WorkflowStep(BaseModel):
    id: str
    proposer_skill: str
    tool_required: str = Field(description="執行此步驟需要的具體工具 (V2)")
    executor: str = Field(description="執行此步驟的具體角色/人員 (V2)")
    checkpoint: str = Field(description="驗證此步驟成功的關鍵查核點 (V2)")
    description: str
    status: str = Field(description="'draft', 'challenged', 'amended', 'validated', 'accepted', 'rejected', 'frozen'")
    approvals: List[str] = [] # V2: List of skill names that approved this step
    approvals_confidence: Dict[str, float] = {} # V4: skill_name -> confidence score
    amend_count: int = 0      # V4: Limit amends to prevent infinite looping

class Fact(BaseModel):
    source: str = Field(description="來源，例如 'Web Search', 'User Arbitrated', 'Deep Research'")
    content: str
    related_contention_id: Optional[str] = None

class WhiteboardState(BaseModel):
    project_id: str = Field(description="V2: 專案唯一識別碼", default="")
    project_name: str = Field(description="V2: 專案名稱", default="Untitled Table")
    goal: str
    workflow_steps: List[WorkflowStep] = []
    contentions: List[Contention] = []
    facts: List[Fact] = []
    discussion_history: List[Message] = []
    private_scratchpads: Dict[str, str] = Field(description="V3: 每個角色的私有思維便條紙", default_factory=dict)
    summary_memory: str = Field(description="V2: 被壓縮的過往歷史共識與盲區", default="")
    current_round: int = 0
    max_rounds: int = 5
    max_time_minutes: int = 60
    history_window_size: int = Field(description="近期動態要顯示幾筆", default=5)
    start_time: Optional[float] = None
    status: str = Field(description="'ongoing', 'converged', 'failed', 'arbitrating', 'reviewing_final'")
    pending_arbitration: Optional[Dict[str, Any]] = None
    synthesis_report: Optional[str] = None  # V6: 獨立儲存最終收斂報告
    
    def add_log(self, source: str, message: str):
        self.discussion_history.append(Message(skill_name=f"[{source}]", content=message, message_type="log"))

    def save_to_disk(self, filepath: str):
         with open(filepath, 'w', encoding='utf-8') as f:
             # Exclude start_time which is runtime specific
             json.dump(self.model_dump(exclude={'start_time'}), f, ensure_ascii=False, indent=2)

    @classmethod
    def load_from_disk(cls, filepath: str) -> "WhiteboardState":
        with open(filepath, 'r', encoding='utf-8') as f:
             data = json.load(f)
             return cls(**data)
