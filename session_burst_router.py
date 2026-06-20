"""
Session Burst Router - 手机端多话题会话隔离

基于时间窗口和词重叠的智能路由，解决微信/飞书等单会话平台的上下文污染问题。

核心思路：
- 用时间窗口替代话题检测（零 LLM 调用）
- 用 jieba 分词 + 词重叠替代语义匹配（毫秒级）
- 利用 Hermes 已有的 session 管理能力

作者：方捷 / Remy科技
日期：2026-06-20
"""

import json
import time
import os
from pathlib import Path
from typing import Optional, Dict, List, Set, Tuple
from dataclasses import dataclass, asdict
import jieba


# ============================================================
# 配置
# ============================================================

DEFAULT_CONFIG = {
    "burst_merge_window": 3,      # 短消息聚合窗口（秒）
    "soft_gap_min": 120,          # 软间隔最小值（秒）= 2分钟
    "soft_gap_max": 600,          # 软间隔最大值（秒）= 10分钟
    "hard_gap": 600,              # 硬间隔（秒）= 10分钟
    "overlap_threshold": 0.20,    # 词重叠阈值（中文场景）
    "max_sessions_per_user": 12,  # 每用户最大 session 数
    "enable_jieba": True,         # 启用 jieba 中文分词
    "custom_lexicon": [           # 品牌部自定义词典
        "海报设计", "公众号排版", "品牌部", "中都医院",
        "朋友圈文案", "运营日报", "短视频脚本", "患者教育"
    ],
    "stop_words": {               # 口语停用词（语音消息常见）
        "嗯", "啊", "那个", "就是", "然后", "所以", "这个", "那个",
        "什么", "怎么", "为什么", "哪里", "哪个", "多少", "几"
    },
    "synonym_map": {              # 同义词映射
        "海报": {"海报", "宣传单", "设计稿", "物料"},
        "文案": {"文案", "文章", "推文", "文字", "稿件", "内容"},
        "代码": {"代码", "程序", "脚本", "bug", "报错"},
        "公众号": {"公众号", "推文", "排版"},
    }
}


# ============================================================
# 数据模型
# ============================================================

@dataclass
class SessionInfo:
    """单个 session 的元数据"""
    session_id: str
    title: str                    # 自动生成的标题
    keywords: Set[str]            # 关键词集合
    sample_messages: List[str]    # 样本消息（前3条）
    last_active: float            # 最后活跃时间戳
    message_count: int            # 消息计数
    weight: int = 1               # 权重（用于 LRU）
    
    def to_dict(self):
        d = asdict(self)
        d['keywords'] = list(self.keywords)  # Set -> List for JSON
        return d
    
    @classmethod
    def from_dict(cls, d):
        d['keywords'] = set(d['keywords'])
        return cls(**d)


@dataclass
class UserState:
    """每个用户的路由状态"""
    user_key: str                           # platform:user_id:chat_id
    current_session_id: str                 # 当前活跃的 session_id
    last_message_at: float                  # 上一条消息时间戳
    burst_count: int = 0                    # burst 计数
    sessions: List[SessionInfo] = None      # session 列表
    message_buffer: List[Tuple[str, float]] = None  # 消息缓冲区（用于聚合）
    
    def __post_init__(self):
        if self.sessions is None:
            self.sessions = []
        if self.message_buffer is None:
            self.message_buffer = []
    
    def to_dict(self):
        return {
            'user_key': self.user_key,
            'current_session_id': self.current_session_id,
            'last_message_at': self.last_message_at,
            'burst_count': self.burst_count,
            'sessions': [s.to_dict() for s in self.sessions],
            'message_buffer': self.message_buffer,
        }
    
    @classmethod
    def from_dict(cls, d):
        d['sessions'] = [SessionInfo.from_dict(s) for s in d.get('sessions', [])]
        return cls(**d)


# ============================================================
# 核心路由逻辑
# ============================================================

class SessionBurstRouter:
    """
    基于时间窗口和词重叠的会话路由器
    
    挂载在 Hermes gateway 的 pre_gateway_dispatch hook 上。
    对每一个 inbound message 做 burst 分析并路由到合适的 session。
    """
    
    def __init__(self, config: Dict = None, store_path: str = None):
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        self.store_path = store_path or os.path.expanduser(
            "~/.hermes/session_bursts.json"
        )
        self.user_states: Dict[str, UserState] = {}
        self._load_state()
        
        # 初始化 jieba
        if self.config['enable_jieba']:
            self._init_jieba()
    
    def _init_jieba(self):
        """初始化 jieba 分词器"""
        # 添加自定义词典
        for word in self.config['custom_lexicon']:
            jieba.add_word(word)
    
    def _load_state(self):
        """从 JSON 文件加载状态"""
        if os.path.exists(self.store_path):
            try:
                with open(self.store_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.user_states = {
                        k: UserState.from_dict(v) 
                        for k, v in data.items()
                    }
            except Exception as e:
                print(f"[SessionBurstRouter] Failed to load state: {e}")
                self.user_states = {}
    
    def _save_state(self):
        """保存状态到 JSON 文件"""
        try:
            data = {k: v.to_dict() for k, v in self.user_states.items()}
            with open(self.store_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[SessionBurstRouter] Failed to save state: {e}")
    
    def tokenize(self, text: str) -> Set[str]:
        """
        对文本进行分词
        
        使用 jieba 分词，过滤停用词和单字
        """
        if not self.config['enable_jieba']:
            # 降级为简单 split
            return set(text.lower().split())
        
        # jieba 分词
        words = jieba.lcut(text)
        
        # 过滤：长度 >= 2，中文字符，非停用词
        stop_words = self.config['stop_words']
        words = [
            w.lower() for w in words 
            if len(w) >= 2 
            and '\u4e00' <= w[0] <= '\u9fff'
            and w not in stop_words
        ]
        
        return set(words)
    
    def compute_overlap(
        self, 
        msg_words: Set[str], 
        session_keywords: Set[str]
    ) -> float:
        """
        计算词重叠率（Jaccard 系数）
        
        支持同义词扩展
        """
        if not msg_words or not session_keywords:
            return 0.0
        
        # 同义词扩展
        expanded_keywords = set(session_keywords)
        for word in session_keywords:
            if word in self.config['synonym_map']:
                expanded_keywords |= self.config['synonym_map'][word]
        
        # Jaccard 系数
        intersection = len(msg_words & expanded_keywords)
        union = len(msg_words | expanded_keywords)
        
        return intersection / max(union, 1)
    
    def get_user_state(self, user_key: str) -> UserState:
        """获取或创建用户状态"""
        if user_key not in self.user_states:
            self.user_states[user_key] = UserState(
                user_key=user_key,
                current_session_id="",
                last_message_at=0.0,
            )
        return self.user_states[user_key]
    
    def find_best_match(
        self, 
        message: str, 
        sessions: List[SessionInfo]
    ) -> Optional[Tuple[SessionInfo, float]]:
        """
        找到最匹配的 session
        
        返回 (session, overlap_score) 或 None
        """
        msg_words = self.tokenize(message)
        if not msg_words:
            return None
        
        best_match = None
        best_overlap = 0.0
        
        for session in sessions:
            # 关键词重叠
            kw_overlap = self.compute_overlap(msg_words, session.keywords)
            
            # 样本消息重叠
            sample_overlap = 0.0
            for sample in session.sample_messages[:3]:  # 只看前3条
                sample_words = self.tokenize(sample)
                overlap = self.compute_overlap(msg_words, sample_words)
                sample_overlap = max(sample_overlap, overlap)
            
            # 取最大值
            overlap = max(kw_overlap, sample_overlap)
            
            # 考虑权重
            weighted_overlap = overlap * (session.weight / 10.0)
            
            if weighted_overlap > best_overlap:
                best_match = session
                best_overlap = weighted_overlap
        
        if best_match and best_overlap >= self.config['overlap_threshold']:
            return (best_match, best_overlap)
        
        return None
    
    def start_new_session(
        self, 
        user_state: UserState, 
        first_message: str
    ) -> SessionInfo:
        """
        开始一个新的 burst session
        """
        # 生成 session_id（简化版，实际应该从 gateway 获取）
        session_id = f"burst_{int(time.time())}_{user_state.burst_count}"
        user_state.burst_count += 1
        
        # 提取关键词
        keywords = self.tokenize(first_message)
        
        # 创建 session 信息
        session = SessionInfo(
            session_id=session_id,
            title=first_message[:20] + ("..." if len(first_message) > 20 else ""),
            keywords=keywords,
            sample_messages=[first_message],
            last_active=time.time(),
            message_count=1,
        )
        
        # 插入到列表头部
        user_state.sessions.insert(0, session)
        
        # LRU 清理
        max_sessions = self.config['max_sessions_per_user']
        if len(user_state.sessions) > max_sessions:
            # 按权重和最后活跃时间排序，保留前 N 个
            user_state.sessions.sort(
                key=lambda s: (s.weight, s.last_active), 
                reverse=True
            )
            user_state.sessions = user_state.sessions[:max_sessions]
        
        # 更新当前 session
        user_state.current_session_id = session_id
        
        return session
    
    def route_message(
        self, 
        user_key: str, 
        message: str, 
        current_session_id: str = None
    ) -> Dict:
        """
        路由消息到合适的 session
        
        返回:
        {
            "action": "continue" | "new_session" | "resume_session",
            "session_id": str,
            "reason": str,
            "notification": str  # 可选的通知消息
        }
        """
        user_state = self.get_user_state(user_key)
        now = time.time()
        
        # 首次消息
        if user_state.last_message_at == 0:
            session = self.start_new_session(user_state, message)
            user_state.last_message_at = now
            self._save_state()
            return {
                "action": "new_session",
                "session_id": session.session_id,
                "reason": "first_message",
                "notification": f"📝 新话题：{session.title}"
            }
        
        # 计算时间间隔
        gap = now - user_state.last_message_at
        user_state.last_message_at = now
        
        # ---- 短间隔（< 2分钟）：同 burst ----
        if gap < self.config['soft_gap_min']:
            # 继续当前 session
            if current_session_id:
                # 更新 session 信息
                for session in user_state.sessions:
                    if session.session_id == current_session_id:
                        session.last_active = now
                        session.message_count += 1
                        if len(session.sample_messages) < 3:
                            session.sample_messages.append(message)
                        # 更新关键词
                        session.keywords |= self.tokenize(message)
                        break
                
                self._save_state()
                return {
                    "action": "continue",
                    "session_id": current_session_id,
                    "reason": "same_burst",
                }
        
        # ---- 软间隔（2-10分钟）：尝试匹配 ----
        if self.config['soft_gap_min'] <= gap < self.config['soft_gap_max']:
            match = self.find_best_match(message, user_state.sessions)
            
            if match:
                session, overlap = match
                # 切换到匹配的 session
                user_state.current_session_id = session.session_id
                session.last_active = now
                session.message_count += 1
                session.weight += 1  # 增加权重
                
                self._save_state()
                return {
                    "action": "resume_session",
                    "session_id": session.session_id,
                    "reason": f"overlap_match_{overlap:.2f}",
                    "notification": f"📋 回到：{session.title}"
                }
            
            # 没有匹配，开始新 session
            session = self.start_new_session(user_state, message)
            self._save_state()
            return {
                "action": "new_session",
                "session_id": session.session_id,
                "reason": "no_match",
                "notification": f"📝 新话题：{session.title}"
            }
        
        # ---- 硬间隔（> 10分钟）：新 session + FTS5 检索 ----
        # TODO: 集成 Hermes 的 session_search 做 FTS5 检索
        
        session = self.start_new_session(user_state, message)
        self._save_state()
        return {
            "action": "new_session",
            "session_id": session.session_id,
            "reason": "hard_gap",
            "notification": f"📝 新话题：{session.title}"
        }


# ============================================================
# Hermes Plugin Hook
# ============================================================

# 全局路由器实例
_router: Optional[SessionBurstRouter] = None

def get_router() -> SessionBurstRouter:
    """获取或创建路由器实例"""
    global _router
    if _router is None:
        _router = SessionBurstRouter()
    return _router


def handler(event, gateway):
    """
    Hermes gateway pre_gateway_dispatch hook
    
    拦截所有 inbound 消息，进行 burst 路由
    """
    # 提取用户信息
    source = event.source
    platform = source.platform.value if hasattr(source.platform, 'value') else str(source.platform)
    user_key = f"{platform}:{source.user_id}:{source.chat_id}"
    
    # 提取消息文本
    message = event.text or ""
    if not message.strip():
        return None  # 空消息，跳过
    
    # 获取当前 session_id
    current_session_id = None
    if hasattr(gateway, 'session_store') and hasattr(gateway.session_store, 'get_session'):
        try:
            session_entry = gateway.session_store.get_session(source)
            if session_entry:
                current_session_id = session_entry.session_id
        except Exception:
            pass
    
    # 路由消息
    router = get_router()
    result = router.route_message(user_key, message, current_session_id)
    
    # 如果有通知，发送给用户
    if result.get('notification') and hasattr(gateway, 'send_message'):
        try:
            gateway.send_message(
                platform=platform,
                chat_id=source.chat_id,
                text=result['notification']
            )
        except Exception as e:
            print(f"[SessionBurstRouter] Failed to send notification: {e}")
    
    # 如果需要切换 session
    if result['action'] == 'resume_session' and current_session_id != result['session_id']:
        # TODO: 调用 gateway.session_store.switch_session()
        # 这需要 Hermes 提供相应的 API
        pass
    
    return {"action": "allow"}  # 继续正常 dispatch


# ============================================================
# 测试
# ============================================================

if __name__ == "__main__":
    # 简单测试
    router = SessionBurstRouter()
    
    # 测试分词
    text = "帮我设计一张海报，蓝色背景的"
    words = router.tokenize(text)
    print(f"分词结果: {words}")
    
    # 测试路由
    user_key = "weixin:test_user:chat_1"
    
    result1 = router.route_message(user_key, "帮我设计海报")
    print(f"路由1: {result1}")
    
    time.sleep(1)
    result2 = router.route_message(user_key, "蓝色背景")
    print(f"路由2: {result2}")
    
    time.sleep(3)  # 模拟间隔
    result3 = router.route_message(user_key, "帮我写文案")
    print(f"路由3: {result3}")
