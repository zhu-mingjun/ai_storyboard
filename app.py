"""
AI 分镜生成器：硅基流动 DeepSeek 拆解镜头 + Pollinations 免费出图。
"""

from __future__ import annotations

import io
import json
import re
import time
import urllib.parse
from typing import Any

import requests
import streamlit as st
from openai import OpenAI

SILICONFLOW_BASE = "https://api.siliconflow.cn/v1"
CHAT_MODEL = "deepseek-ai/DeepSeek-V3"

PREMIUM_ANIME_KEY = "高级日漫风 (Premium Anime)"
PREMIUM_ANIME_SUFFIX = (
    "Premium Anime style, 90s cel-shading, high-end cinematic lighting."
)

ART_DIRECTOR_SYSTEM = (
    """You are a world-class film art director, fashion editor, and colorist — think top-tier festival cinema and luxury editorials.

Your task: read the user's screenplay fragment and decompose it into **exactly 3 sequential shots** that advance the narrative.

For **each** shot you must satisfy all of the following in the Chinese field `lens_breakdown`:
1) **电影级构图** — 明确景别、机位高度与角度、镜头焦距气质、景深与主体位置关系、空间层次与视线引导。
2) **杂志级穿搭逻辑** — 若有角色入画，写清面料（光泽/粗砺/垂坠）、剪裁结构（肩线/腰线/廓形）、配饰与细节工艺；若无人物则写环境与「潜在人物」的服装逻辑留白。
3) **色彩拟人化** — 用具有情绪与文学感的高级色名组织画面（如莫兰迪灰粉雾、清冷钢灰、暮色玫瑰灰、雨雾青瓷），说明它们如何「像某种情绪或人格」在画面中彼此对话。

Also output an English diffusion-ready field `image_prompt` for each shot: dense, comma-separated visual keywords; no markdown; no quotes inside; suitable for text-to-image models.

Output **only** valid JSON with this shape (no other text):
{"shots":[{"lens_breakdown":"...","image_prompt":"..."},{"lens_breakdown":"...","image_prompt":"..."},{"lens_breakdown":"...","image_prompt":"..."}]}

If the user-selected art style is Premium Anime (高级日漫风 / Premium Anime), every `image_prompt` MUST contain verbatim, in English, the following exact phrase (no paraphrase): """
    + PREMIUM_ANIME_SUFFIX
)

POLLINATIONS_MAX_PROMPT_CHARS = 1800


def _strip_json_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
        t = re.sub(r"\s*```$", "", t)
    return t.strip()


def get_advanced_prompts(
    client: OpenAI,
    screenplay: str,
    art_style: str,
    chat_model: str = CHAT_MODEL,
) -> list[dict[str, str]]:
    """艺术总监：DeepSeek 产出 3 镜中文拆解 + 英文生图提示。"""
    user_block = (
        f"【选定画风标签】{art_style}\n\n"
        f"【用户剧本】\n{screenplay.strip()}\n\n"
        "请严格输出 JSON（shots 数组长度必须为 3）。"
    )
    completion = client.chat.completions.create(
        model=chat_model,
        messages=[
            {"role": "system", "content": ART_DIRECTOR_SYSTEM},
            {"role": "user", "content": user_block},
        ],
        temperature=0.7,
    )
    raw = completion.choices[0].message.content or ""
    data: dict[str, Any] = json.loads(_strip_json_fence(raw))
    shots = data.get("shots")
    if not isinstance(shots, list) or len(shots) != 3:
        raise ValueError("LLM 返回格式错误：需要恰好 3 个镜头的 JSON。")

    out: list[dict[str, str]] = []
    for i, item in enumerate(shots):
        if not isinstance(item, dict):
            raise ValueError(f"镜头 {i + 1} 不是对象。")
        lb = str(item.get("lens_breakdown", "")).strip()
        ip = str(item.get("image_prompt", "")).strip()
        if not lb or not ip:
            raise ValueError(f"镜头 {i + 1} 缺少 lens_breakdown 或 image_prompt。")
        if art_style == PREMIUM_ANIME_KEY and PREMIUM_ANIME_SUFFIX.lower() not in ip.lower():
            ip = f"{ip.rstrip(', ')}, {PREMIUM_ANIME_SUFFIX}"
        out.append({"lens_breakdown": lb, "image_prompt": ip})
    return out


def pollinations_image_url(prompt: str, width: int = 1024, height: int = 576) -> str:
    """Pollinations：路径内放 URL 编码后的 prompt。"""
    p = prompt.strip()
    if len(p) > POLLINATIONS_MAX_PROMPT_CHARS:
        p = p[:POLLINATIONS_MAX_PROMPT_CHARS].rstrip()
    encoded = urllib.parse.quote(p, safe="")
    return (
        f"https://image.pollinations.ai/prompt/{encoded}"
        f"?width={width}&height={height}&nologo=true"
    )


def render_shot_image(image_url: str) -> None:
    """后台拉取 Pollinations 图片字节再渲染；带间隔与最多 3 次重试。"""
    st.code(image_url, language="text")
    last_issue: str | None = None
    for attempt in range(3):
        time.sleep(3)
        try:
            with st.spinner("正在绘制画面中，请稍候..."):
                resp = requests.get(image_url, timeout=60)
            if resp.status_code == 200:
                st.image(io.BytesIO(resp.content), use_container_width=True)
                return
            snippet = (resp.text or "")[:2000]
            last_issue = (
                f"图片下载失败：HTTP {resp.status_code}\n\n响应片段：\n{snippet}"
            )
        except requests.RequestException as e:
            last_issue = f"图片请求异常：{type(e).__name__}: {e}"
        if attempt < 2:
            time.sleep(2)
    st.error(last_issue or "图片下载失败：已重试 3 次仍无法获取。")


# --- Streamlit ---
st.set_page_config(
    page_title="AI 分镜生成器",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

try:
    api_key = str(st.secrets["SILICONFLOW_API_KEY"]).strip()
except Exception:
    st.error(
        "未读取到 `SILICONFLOW_API_KEY`。请在项目目录 `.streamlit/secrets.toml` 中配置该键，"
        "并确认从项目根目录运行 `streamlit run app.py`。"
    )
    st.stop()

if not api_key or api_key == "这里填入我的硅基流动API Key":
    st.error(
        "请编辑 `.streamlit/secrets.toml`，将 `SILICONFLOW_API_KEY` 替换为你的真实硅基流动 API Key，"
        "然后重新运行应用。"
    )
    st.stop()

if "shots" not in st.session_state:
    st.session_state.shots = []

st.sidebar.markdown("## 🎨 画面设定")
art_style = st.sidebar.selectbox(
    "选择画风",
    (PREMIUM_ANIME_KEY, "复古胶片风", "新中式水墨"),
    label_visibility="collapsed",
)

st.title("🎬 AI 分镜生成器")
story_text = st.text_area(
    "故事剧本",
    height=240,
    placeholder="请输入你的故事剧本…",
    label_visibility="collapsed",
)

if st.button("生成分镜", type="primary"):
    st.session_state.shots = []
    if not (story_text or "").strip():
        st.warning("请先输入剧本。")
    else:
        client = OpenAI(api_key=api_key, base_url=SILICONFLOW_BASE)
        try:
            with st.spinner("正在拆解镜头…"):
                plans = get_advanced_prompts(client, story_text, art_style)
            rows: list[dict[str, str]] = []
            for plan in plans:
                url = pollinations_image_url(plan["image_prompt"])
                rows.append({"breakdown": plan["lens_breakdown"], "url": url})
            st.session_state.shots = rows
            st.success("分镜已生成（配图由 Pollinations 提供）。")
        except json.JSONDecodeError as e:
            st.error(f"模型返回不是合法 JSON：{e}")
        except Exception as e:
            st.error(f"{type(e).__name__}: {e}")

if st.session_state.shots:
    st.divider()
    st.subheader("分镜预览")
    for row in st.session_state.shots:
        c1, c2 = st.columns([1, 1], gap="medium")
        with c1:
            st.markdown(row["breakdown"])
        with c2:
            render_shot_image(row["url"])
        st.markdown("")
