import os
import json
from src.models import SkillDefinition

SKILLS_DIR = "skills_roster"

def get_skill_roster():
    """動態掃描 skills_roster 資料夾中的所有 .json 檔案，並建立 SkillDefinition 字典"""
    roster = {}
    if not os.path.exists(SKILLS_DIR):
        print(f"找不到目錄 {SKILLS_DIR}，無法載入角色。")
        return roster
        
    for filename in os.listdir(SKILLS_DIR):
        if filename.endswith(".json"):
            filepath = os.path.join(SKILLS_DIR, filename)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    
                    code = data.get("code")
                    name = data.get("name")
                    declarative_prompt = data.get("declarative_prompt")
                    
                    if code and name and declarative_prompt:
                        roster[code] = SkillDefinition(
                            name=name,
                            declarative_prompt=declarative_prompt
                        )
                    else:
                        print(f"⚠️ 角色設定檔 {filename} 格式錯誤或缺少必要欄位 (code, name, declarative_prompt)。")
            except Exception as e:
                print(f"載入角色設定檔 {filename} 失敗: {e}")
                
    return roster
